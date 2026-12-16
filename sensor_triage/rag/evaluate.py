"""Scoring for the retrieval experiment. Pure functions, no I/O, no Chroma.

A question counts as a hit when at least one of the top k chunks comes from a
document that should have answered it. That is the whole metric: it does not
care how the chunk is worded, only whether the right document surfaced.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class Question:
    """One evaluation question and the documents that should answer it."""

    text: str
    expected_sources: tuple[str, ...]


def hit_at_k(retrieved_sources: Sequence[str], expected_sources: Sequence[str], k: int) -> bool:
    """True when one of the first k retrieved chunks comes from an expected source."""
    if k <= 0:
        return False
    return any(source in set(expected_sources) for source in list(retrieved_sources)[:k])


def hit_rate(outcomes: Sequence[bool]) -> float:
    """The share of questions that hit. Zero questions is zero, not an error."""
    if not outcomes:
        return 0.0
    return sum(1 for outcome in outcomes if outcome) / len(outcomes)


def first_hit_rank(retrieved_sources: Sequence[str], expected_sources: Sequence[str]) -> int | None:
    """The 1-based rank of the first chunk from an expected source, or None."""
    expected = set(expected_sources)
    for rank, source in enumerate(retrieved_sources, start=1):
        if source in expected:
            return rank
    return None


def reciprocal_rank(rank: int | None) -> float:
    """1/rank for a hit, 0 for a miss. Averaged over questions it gives MRR."""
    return 0.0 if rank is None else 1.0 / rank


def mean_reciprocal_rank(ranks: Sequence[int | None]) -> float:
    """The mean of 1/rank across questions."""
    if not ranks:
        return 0.0
    return sum(reciprocal_rank(rank) for rank in ranks) / len(ranks)
