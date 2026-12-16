"""The golden dataset: cases, loading, running and checking.

A golden dataset is a fixed list of questions with the answer each one should
produce: which tool, which arguments, what the answer must contain. You run it
after every change and the build fails when behaviour moves. It beats eyeballing
because eyeballing tests the cases you happen to remember on the day you happen
to look, while a golden set tests all of them every time, including the ones that
only fail on a bad day: a dead platform, a rejected key, an unknown device.

Two limits are worth knowing before trusting it. The expected values are only as
good as the day they were written, so the set needs a deliberate update when
behaviour is meant to change. And in CI the model is a deterministic stand-in
(``stub_model.KeywordRouterLLM``), so the suite locks the plumbing: routing,
argument passing, escalation and answer assembly. Point the same cases at a real
model with ``python -m scripts.run_golden --live`` and they measure the model.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from sensor_triage.agent.graph import run_agent
from sensor_triage.agent.nodes import AgentDeps
from sensor_triage.agent.state import AgentState

GOLDEN_PATH = (
    Path(__file__).resolve().parent.parent.parent / "tests" / "golden" / "cases.json"
)


class GoldenCase(BaseModel):
    """One question and everything the answer must satisfy."""

    id: str
    question: str
    expected_status: Literal["answered", "escalated"]
    expected_tool: str | None = None
    expected_argument_keys: list[str] = Field(default_factory=list)
    expected_answer_keywords: list[str] = Field(default_factory=list)
    expected_attempts: int | None = None
    platform: Literal["ok", "unavailable", "bad_key"] = "ok"
    note: str = ""


def load_cases(path: Path = GOLDEN_PATH) -> list[GoldenCase]:
    """Read and validate the case file. A malformed case fails loudly."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [GoldenCase.model_validate(case) for case in raw]


def check_case(
    case: GoldenCase, state: AgentState, *, check_keywords: bool = True
) -> list[str]:
    """Compare one run against its case. Returns the failures, empty on a pass.

    ``check_keywords`` is turned off for live runs: the expected keywords come
    from the fake platform's fixtures, so a real platform would fail them while
    giving the right answer.
    """
    failures: list[str] = []
    if state.status != case.expected_status:
        failures.append(f"status: expected {case.expected_status}, got {state.status}")
    if state.tool_name != case.expected_tool:
        failures.append(f"tool: expected {case.expected_tool}, got {state.tool_name}")

    missing = [key for key in case.expected_argument_keys if key not in state.tool_args]
    if missing:
        failures.append(f"arguments: missing {missing} from {sorted(state.tool_args)}")

    if case.expected_attempts is not None and state.attempts != case.expected_attempts:
        failures.append(f"attempts: expected {case.expected_attempts}, got {state.attempts}")

    if check_keywords:
        answer = (state.answer or "").lower()
        absent = [word for word in case.expected_answer_keywords if word.lower() not in answer]
        if absent:
            failures.append(f"answer: missing {absent} in {answer[:200]!r}")
    return failures


async def run_case(case: GoldenCase, deps: AgentDeps) -> AgentState:
    """Run one case through the graph."""
    return await run_agent(case.question, deps=deps)


def summarise(results: list[tuple[str, list[str]]]) -> dict[str, Any]:
    """A small report over many cases, for the live runner."""
    failed = [(case_id, failures) for case_id, failures in results if failures]
    return {
        "total": len(results),
        "passed": len(results) - len(failed),
        "failed": failed,
    }
