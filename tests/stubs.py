"""Test doubles for the model.

The agent only needs two things from a model, so a stub with two methods is
enough to test every path through the graph with no key, no network and no
nondeterminism.
"""

from __future__ import annotations

from typing import Any, Sequence

from sensor_triage.agent.state import Classification
from sensor_triage.rag.protocol import Hit


class StubLLM:
    """A model that answers from a script and records what it was asked."""

    def __init__(
        self,
        classification: Classification | None = None,
        summary: str = "Stub summary written from the tool data.",
        classify_error: Exception | None = None,
        summary_error: Exception | None = None,
        docs_answer: str = "Stub answer written from the retrieved passages.",
        docs_error: Exception | None = None,
    ) -> None:
        self.classification = classification or Classification()
        self.summary = summary
        self.classify_error = classify_error
        self.summary_error = summary_error
        self.docs_answer = docs_answer
        self.docs_error = docs_error
        self.docs_calls: list[tuple[str, list[tuple[str, str]]]] = []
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

    async def answer_from_docs(
        self, question: str, passages: Sequence[tuple[str, str]]
    ) -> str:
        self.docs_calls.append((question, list(passages)))
        if self.docs_error is not None:
            raise self.docs_error
        return self.docs_answer


class StubRetriever:
    """A retriever that returns a scripted list of hits, or raises."""

    def __init__(self, hits: list[Hit] | None = None, error: Exception | None = None) -> None:
        self.hits = hits if hits is not None else []
        self.error = error
        self.queries: list[tuple[str, int]] = []

    def search(self, query: str, k: int = 3) -> list[Hit]:
        self.queries.append((query, k))
        if self.error is not None:
            raise self.error
        return self.hits[:k]
