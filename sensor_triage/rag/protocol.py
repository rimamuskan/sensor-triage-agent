"""The retrieval contract, kept free of Chroma.

The agent only needs "search, return hits". Keeping the protocol and the hit
record in a module with no vector-database import means the agent and its tests
work with the base install, and Chroma stays an optional extra
(``requirements-rag.txt``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Hit:
    """One retrieved chunk."""

    source: str
    chunk_index: int
    text: str
    score: float


class Retriever(Protocol):
    """What the agent needs from a documentation index: a search, nothing else."""

    def search(self, query: str, k: int = 3) -> list[Hit]:
        """The k nearest chunks, best first."""
        ...
