"""The three nodes, written as pure functions.

A node receives the state plus an :class:`AgentDeps` bundle and returns only the
fields it changed. No node reads the environment, opens a connection or writes a
file, so each one can be tested on its own: pass a stub model and a client
pointed at the fake platform and nothing else is involved.

The graph has exactly three nodes by design. Escalation is a branch inside
``write_summary``, not a fourth node, because the spec caps the graph at three.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from sensor_triage import tools
from sensor_triage.agent.llm import LLM
from sensor_triage.agent.state import AgentState, Classification
from sensor_triage.errors import LLMError
from sensor_triage.platform_client import SensorPlatformClient

MAX_ATTEMPTS = 2  # the first call, plus one retry

MODEL_FAILED_MESSAGE = (
    "The model call failed, so I could not work out what to ask the platform. "
    "Cause: {code} ({message}). Nothing was retrieved and nothing is estimated."
)

CLARIFY_MESSAGE = (
    "I can't answer that from this platform. I can report flagged anomalies, "
    "a job's data-quality score, or one device's statistics. For a device "
    "question, include the device id, for example DEV-001."
)


@dataclass(frozen=True)
class AgentDeps:
    """Everything a node needs from outside itself."""

    llm: LLM
    client: SensorPlatformClient
    max_attempts: int = MAX_ATTEMPTS


def tool_call_for(classification: Classification) -> tuple[str | None, dict[str, Any]]:
    """Map a classification onto a tool name and arguments. Pure, no I/O.

    Returns ``(None, {})`` when the question cannot be answered by a tool, or
    when it needs a detail the user did not give (a device id).
    """
    if classification.intent == "anomalies":
        args = {
            "device_id": classification.device_id,
            "metric": classification.metric,
            "from_ts": classification.from_ts,
            "to_ts": classification.to_ts,
        }
        return "list_anomalies", {k: v for k, v in args.items() if v is not None}
    if classification.intent == "quality_score":
        args = {"job_id": classification.job_id}
        return "get_quality_score", {k: v for k, v in args.items() if v is not None}
    if classification.intent == "device_stats":
        if not classification.device_id:
            return None, {}
        args = {
            "device_id": classification.device_id,
            "from_ts": classification.from_ts,
            "to_ts": classification.to_ts,
        }
        return "get_device_stats", {k: v for k, v in args.items() if v is not None}
    return None, {}


def escalation_message(error: dict[str, Any], attempts: int) -> str:
    """The sentence the user gets when the data never arrived."""
    code = error.get("code", "unknown_error")
    detail = error.get("message", "no detail from the platform")
    return (
        f"I could not retrieve data from the sensor platform after {attempts} "
        f"attempt(s), so I have no numbers to report. Cause: {code} ({detail}). "
        "Nothing here is estimated or filled in."
    )


async def classify_question(state: AgentState, deps: AgentDeps) -> dict[str, Any]:
    """Ask the model what the question wants, then decide the tool call."""
    try:
        classification = await deps.llm.classify(state.question)
    except LLMError as exc:
        return {
            "status": "model_failed",
            "tool_name": None,
            "tool_args": {},
            "tool_result": {"ok": False, "error": exc.to_dict()},
            "trace": [f"classify_question: model failed ({exc.code})"],
        }

    tool_name, tool_args = tool_call_for(classification)
    if tool_name is None:
        return {
            "status": "unclear",
            "tool_name": None,
            "tool_args": {},
            "trace": [
                f"classify_question: intent={classification.intent} -> no tool, ask for detail"
            ],
        }
    return {
        "status": "new",
        "tool_name": tool_name,
        "tool_args": tool_args,
        "trace": [f"classify_question: intent={classification.intent} -> {tool_name}"],
    }


async def call_tool(state: AgentState, deps: AgentDeps) -> dict[str, Any]:
    """Run the tool the classifier picked, and count the attempt."""
    attempts = state.attempts + 1
    name = state.tool_name or ""
    args = state.tool_args

    if name == "list_anomalies":
        result = await tools.list_anomalies(deps.client, **args)
    elif name == "get_quality_score":
        result = await tools.get_quality_score(deps.client, **args)
    elif name == "get_device_stats":
        result = await tools.get_device_stats(deps.client, **args)
    else:
        return {
            "status": "escalated",
            "attempts": attempts,
            "answer": CLARIFY_MESSAGE,
            "trace": [f"call_tool: no such tool {name!r}"],
        }

    succeeded = bool(result.get("ok"))
    outcome = "ok" if succeeded else str((result.get("error") or {}).get("code"))
    return {
        "attempts": attempts,
        "tool_result": result,
        "status": "tool_ok" if succeeded else "tool_failed",
        "trace": [f"call_tool: {name} attempt {attempts} -> {outcome}"],
    }


async def write_summary(state: AgentState, deps: AgentDeps) -> dict[str, Any]:
    """Write the answer, or escalate honestly. The only node that talks to the model twice."""
    if state.status == "model_failed":
        error = (state.tool_result or {}).get("error", {}) or {}
        return {
            "status": "escalated",
            "answer": MODEL_FAILED_MESSAGE.format(
                code=error.get("code", "llm_error"),
                message=error.get("message", "no detail"),
            ),
            "trace": ["write_summary: escalated, the model never classified the question"],
        }

    if state.status == "tool_ok":
        data = (state.tool_result or {}).get("data", {})
        try:
            answer = await deps.llm.summarise(
                state.question, state.tool_name or "", data
            )
        except LLMError as exc:
            raw = json.dumps(data, default=str)
            if len(raw) > 800:
                raw = raw[:800] + "... (truncated)"
            return {
                "status": "escalated",
                "answer": (
                    "I retrieved the data but could not write a summary "
                    f"({exc.code}). Raw tool result, unedited: {raw}"
                ),
                "trace": [f"write_summary: model failed at summary ({exc.code}), returned raw data"],
            }
        return {
            "status": "answered",
            "answer": answer,
            "trace": ["write_summary: answered from tool data"],
        }

    if state.status == "unclear":
        return {
            "status": "escalated",
            "answer": CLARIFY_MESSAGE,
            "trace": ["write_summary: asked for the missing detail"],
        }

    error = (state.tool_result or {}).get("error", {}) or {}
    return {
        "status": "escalated",
        "answer": escalation_message(error, state.attempts),
        "trace": [
            f"write_summary: escalated after {state.attempts} attempt(s), code={error.get('code')}"
        ],
    }


def route_after_classify(state: AgentState) -> str:
    """Tool call if the classifier found one, otherwise straight to the answer."""
    return "call_tool" if state.tool_name else "write_summary"


def route_after_tool(state: AgentState, max_attempts: int = MAX_ATTEMPTS) -> str:
    """Retry once if the failure looks transient, otherwise stop and escalate.

    A rejected API key or an unknown device will fail the same way on the second
    try, so those escalate immediately. Only errors the tool marked ``retryable``
    get the second attempt.
    """
    if state.status == "tool_ok":
        return "write_summary"
    error = (state.tool_result or {}).get("error", {}) or {}
    if error.get("retryable") and state.attempts < max_attempts:
        return "call_tool"
    return "write_summary"
