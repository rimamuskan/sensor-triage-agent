"""A deterministic stand-in for the model, used by the golden runner.

It reads the question with keyword rules and writes answers by echoing what it
was given, so it never invents a fact. That is what makes the golden dataset
runnable in CI with no key and no network.

It is a stand-in, not a model. The rules are fixed on purpose: the point is to
catch a regression in routing or argument passing, not to measure language
understanding. With ``LLM_API_KEY`` set, ``python -m scripts.run_golden --live``
runs the same cases against the real model.
"""

from __future__ import annotations

import json
import re
from typing import Any, Sequence

from sensor_triage.agent.state import Classification

DEVICE = re.compile(r"\bDEV-\d+\b", re.IGNORECASE)
JOB = re.compile(r"\bjob\s*(?:id\s*)?(\d+)\b", re.IGNORECASE)
ISO = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?")
METRICS = ("temperature", "vibration", "humidity")

DOCS_PATTERNS = (
    r"^how (is|are|does|do|should|can)\b",
    r"^why\b",
    r"^explain\b",
    r"\bendpoints?\b",
    r"\bformula\b",
    r"\bthreshold\b",
    r"\bweights?\b",
    r"\bmethod\b",
    r"^what does\b",
    r"\bwhat does .* mean\b",
)


def route(question: str) -> Classification:
    """Turn a question into a Classification with fixed rules."""
    lowered = question.lower()
    device = DEVICE.search(question)
    device_id = device.group(0).upper() if device else None
    metric = next((name for name in METRICS if name in lowered), None)
    stamps = ISO.findall(question)

    if any(re.search(pattern, lowered) for pattern in DOCS_PATTERNS):
        return Classification(intent="docs")

    if "anomal" in lowered or "flagged" in lowered:
        return Classification(
            intent="anomalies",
            device_id=device_id,
            metric=metric,
            from_ts=stamps[0] if stamps else None,
            to_ts=stamps[1] if len(stamps) > 1 else None,
        )

    if "quality" in lowered or "score" in lowered:
        job = JOB.search(lowered)
        return Classification(
            intent="quality_score", job_id=int(job.group(1)) if job else None
        )

    if any(word in lowered for word in ("stats", "statistics", "average", "mean", "history")):
        return Classification(
            intent="device_stats",
            device_id=device_id,
            from_ts=stamps[0] if stamps else None,
            to_ts=stamps[1] if len(stamps) > 1 else None,
        )

    return Classification(intent="unknown")


class KeywordRouterLLM:
    """Classifies with keyword rules and answers by echoing the data it was given."""

    def __init__(self) -> None:
        self.classify_calls: list[str] = []
        self.summary_calls: list[tuple[str, str, dict[str, Any]]] = []
        self.docs_calls: list[tuple[str, list[tuple[str, str]]]] = []

    async def classify(self, question: str) -> Classification:
        self.classify_calls.append(question)
        return route(question)

    async def summarise(
        self, question: str, tool_name: str, data: dict[str, Any]
    ) -> str:
        self.summary_calls.append((question, tool_name, data))
        return f"{tool_name} returned {json.dumps(data, default=str)[:500]}"

    async def answer_from_docs(
        self, question: str, passages: Sequence[tuple[str, str]]
    ) -> str:
        self.docs_calls.append((question, list(passages)))
        sources = ", ".join(dict.fromkeys(source for source, _text in passages))
        # Echo every passage it was given, trimmed per passage like the real
        # client does, so the answer shows what the model actually had to work
        # with rather than the first few hundred characters of it.
        blocks = []
        for source, text in passages:
            trimmed = " ".join(text.split())
            blocks.append(f"[{source}] {trimmed[:400]}")
        return f"From {sources}: " + " ".join(blocks)
