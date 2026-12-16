"""The four nodes, written as pure functions.

A node receives the state plus an :class:`AgentDeps` bundle and returns only the
fields it changed. No node reads the environment, opens a connection or writes a
file, so each one can be tested on its own: pass a stub model and a client
pointed at the fake platform and nothing else is involved.

The graph has four nodes: classify, call_tool, retrieve_docs, write_summary. The
spec originally capped it at three, and the docs half lived inside
``write_summary``; the cap was lifted because a retrieval step has its own typed
input and output and deserves to be visible on the diagram. DECISIONS.md records
that change.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from sensor_triage import tools
from sensor_triage.agent.llm import LLM
from sensor_triage.agent.state import (
    AgentState,
    Classification,
    DocPassage,
    DocsQuery,
    DocsResult,
)
from sensor_triage.errors import LLMError
from sensor_triage.platform_client import SensorPlatformClient
from sensor_triage.rag.protocol import Retriever

MAX_ATTEMPTS = 2  # the first call, plus one retry

MODEL_FAILED_MESSAGE = (
    "The model call failed, so I could not work out what to ask the platform. "
    "Cause: {code} ({message}). Nothing was retrieved and nothing is estimated."
)

CLARIFY_MESSAGE = (
    "I can't answer that from this platform. I can report flagged anomalies, "
    "a job's data-quality score, or one device's statistics, and I can explain "
    "how the methods work. For a device question, include the device id, for "
    "example DEV-001."
)

NO_INDEX_MESSAGE = (
    "That is a question about how the methods work, which needs the "
    "documentation index, and no index is configured in this run. Nothing was "
    "retrieved and nothing is estimated."
)

NO_PASSAGE_MESSAGE = (
    "I searched the project documentation and found no passage that answers "
    "that. Nothing is estimated."
)

RETRIEVAL_FAILED_MESSAGE = (
    "The documentation search failed ({cause}), so there are no passages to "
    "answer from. Nothing is estimated."
)


@dataclass(frozen=True)
class AgentDeps:
    """Everything a node needs from outside itself."""

    llm: LLM
    client: SensorPlatformClient
    retriever: Retriever | None = None
    retrieval_k: int = 3
    max_attempts: int = MAX_ATTEMPTS


def tool_call_for(classification: Classification) -> tuple[str | None, dict[str, Any]]:
    """Map a classification onto a tool name and arguments. Pure, no I/O.

    Returns ``(None, {})`` when the question cannot be answered by a tool, when
    it needs a detail the user did not give (a device id), or when it is a
    documentation question for the retrieval node.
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
    """Ask the model what the question wants, then decide where it goes next."""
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
        if classification.intent == "docs":
            return {
                "status": "needs_docs",
                "tool_name": None,
                "tool_args": {},
                "trace": ["classify_question: intent=docs -> retrieve_docs"],
            }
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


async def run_retrieval(query: DocsQuery, deps: AgentDeps) -> DocsResult:
    """Search the documentation index, turning every failure into a typed reason."""
    if deps.retriever is None:
        return DocsResult(error={"code": "no_index", "message": NO_INDEX_MESSAGE})
    try:
        hits = deps.retriever.search(query.question, k=query.k)
    except Exception as exc:  # noqa: BLE001 - a search failure must not crash the run
        return DocsResult(
            error={
                "code": "retrieval_failed",
                "message": RETRIEVAL_FAILED_MESSAGE.format(cause=type(exc).__name__),
            }
        )
    if not hits:
        return DocsResult(error={"code": "no_passage", "message": NO_PASSAGE_MESSAGE})
    return DocsResult(
        passages=[
            DocPassage(source=hit.source, text=hit.text, score=hit.score) for hit in hits
        ]
    )


async def retrieve_docs(state: AgentState, deps: AgentDeps) -> dict[str, Any]:
    """Fourth node: answer the documentation half of the question from the index.

    Typed input, typed output: it takes a :class:`DocsQuery` (question plus k)
    and produces a :class:`DocsResult` (passages, or a typed reason there are
    none), so a test can call the node and assert on its contract rather than on
    a string.
    """
    result = await run_retrieval(
        DocsQuery(question=state.question, k=deps.retrieval_k), deps
    )
    if result.error is not None:
        return {
            "status": "docs_failed",
            "doc_passages": [],
            "doc_error": result.error,
            "trace": [f"retrieve_docs: {result.error['code']}"],
        }
    sources = ", ".join(dict.fromkeys(passage.source for passage in result.passages))
    return {
        "status": "docs_ok",
        "doc_passages": result.passages,
        "doc_error": None,
        "trace": [f"retrieve_docs: {len(result.passages)} chunk(s) from {sources}"],
    }


async def answer_from_docs(state: AgentState, deps: AgentDeps) -> dict[str, Any]:
    """Write the answer from the passages ``retrieve_docs`` already found."""
    passages = [(passage.source, passage.text) for passage in state.doc_passages]
    sources = ", ".join(dict.fromkeys(passage.source for passage in state.doc_passages))
    try:
        answer = await deps.llm.answer_from_docs(state.question, passages)
    except LLMError as exc:
        return {
            "status": "escalated",
            "answer": (
                f"I retrieved passages from {sources} but could not write an answer "
                f"({exc.code}). Nothing is estimated."
            ),
            "trace": [f"write_summary: model failed answering from docs ({exc.code})"],
        }
    return {
        "status": "answered",
        "answer": answer,
        "trace": [f"write_summary: answered from {len(passages)} doc chunk(s) in {sources}"],
    }


async def write_summary(state: AgentState, deps: AgentDeps) -> dict[str, Any]:
    """Write the answer, or escalate honestly. The only node that composes prose."""
    if state.status == "docs_ok":
        return await answer_from_docs(state, deps)

    if state.status == "docs_failed":
        error = state.doc_error or {}
        return {
            "status": "escalated",
            "answer": str(error.get("message", NO_PASSAGE_MESSAGE)),
            "trace": [
                f"write_summary: escalated, documentation lookup failed ({error.get('code')})"
            ],
        }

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
    """Tool call, documentation lookup, or straight to the answer."""
    if state.tool_name:
        return "call_tool"
    if state.status == "needs_docs":
        return "retrieve_docs"
    return "write_summary"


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
