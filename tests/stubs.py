"""Test doubles for the model.

The agent only needs two things from a model, so a stub with two methods is
enough to test every path through the graph with no key, no network and no
nondeterminism.
"""

from __future__ import annotations

from typing import Any

from sensor_triage.agent.state import Classification


class StubLLM:
    """A model that answers from a script and records what it was asked."""

    def __init__(
        self,
        classification: Classification | None = None,
        summary: str = "Stub summary written from the tool data.",
        classify_error: Exception | None = None,
        summary_error: Exception | None = None,
    ) -> None:
        self.classification = classification or Classification()
        self.summary = summary
        self.classify_error = classify_error
        self.summary_error = summary_error
        self.classify_calls: list[str] = []
        self.summary_calls: list[tuple[str, str, dict[str, Any]]] = []

    async def classify(self, question: str) -> Classification:
        self.classify_calls.append(question)
        if self.classify_error is not None:
            raise self.classify_error
        return self.classification

    async def summarise(
        self, question: str, tool_name: str, data: dict[str, Any]
    ) -> str:
        self.summary_calls.append((question, tool_name, data))
        if self.summary_error is not None:
            raise self.summary_error
        return self.summary
