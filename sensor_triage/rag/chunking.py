"""Split documents into chunks of roughly N tokens.

Token counts here are an approximation: one token is a word or a single
punctuation mark. It is not a real BPE count, but both configurations in the
experiment use the same counter, so the comparison between 300 and 800 tokens is
fair. DECISIONS.md records why this is an approximation and what would replace
it.

Chunks are packed by whole sentences with a tail overlap, so a chunk never ends
mid-sentence and the sentence that answers a question is not cut in half between
two chunks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]")
BOUNDARY = re.compile(r"(?<=[.!?:])\s+|\n\s*\n")

DEFAULT_MAX_TOKENS = 300
DEFAULT_OVERLAP_TOKENS = 40
# The experiment document describes the corpus, so it is not part of it.
EXCLUDED_SOURCES = {"rag_experiment.md"}


@dataclass(frozen=True)
class Document:
    """One source file, as text."""

    source: str
    text: str


@dataclass(frozen=True)
class Chunk:
    """One retrievable piece of a document."""

    source: str
    index: int
    text: str
    tokens: int


def count_tokens(text: str) -> int:
    """Approximate token count: words plus punctuation marks."""
    return len(TOKEN_PATTERN.findall(text))


def split_sentences(text: str) -> list[str]:
    """Split on sentence ends and blank lines, keeping the punctuation."""
    return [part.strip() for part in BOUNDARY.split(text) if part and part.strip()]


def _split_long_sentence(sentence: str, max_tokens: int) -> list[str]:
    """Hard-split a single sentence that is longer than a whole chunk.

    Each piece is checked before the next word is added, so a piece never
    crosses the budget. One exception cannot be avoided: a single
    whitespace-delimited word longer than ``max_tokens`` has no split point and
    is emitted on its own.
    """
    pieces: list[str] = []
    current: list[str] = []
    for word in sentence.split():
        candidate = current + [word]
        if current and count_tokens(" ".join(candidate)) > max_tokens:
            pieces.append(" ".join(current))
            current = [word]
        else:
            current = candidate
    if current:
        pieces.append(" ".join(current))
    return pieces


def _tail_overlap(sentences: Sequence[str], overlap_tokens: int) -> list[str]:
    """The last sentences of a chunk, up to the overlap budget."""
    if overlap_tokens <= 0:
        return []
    tail: list[str] = []
    tokens = 0
    for sentence in reversed(sentences):
        cost = count_tokens(sentence)
        if tokens + cost > overlap_tokens:
            break
        tail.insert(0, sentence)
        tokens += cost
    return tail


def chunk_text(
    text: str,
    *,
    source: str,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
) -> list[Chunk]:
    """Pack sentences into chunks of at most ``max_tokens``, with a tail overlap."""
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")

    units: list[str] = []
    for sentence in split_sentences(text):
        if count_tokens(sentence) > max_tokens:
            units.extend(_split_long_sentence(sentence, max_tokens))
        else:
            units.append(sentence)

    chunks: list[Chunk] = []
    current: list[str] = []
    current_tokens = 0

    def flush() -> None:
        if not current:
            return
        body = " ".join(current).strip()
        chunks.append(
            Chunk(source=source, index=len(chunks), text=body, tokens=count_tokens(body))
        )

    for unit in units:
        cost = count_tokens(unit)
        if current and current_tokens + cost > max_tokens:
            flush()
            current = _tail_overlap(current, overlap_tokens)
            current_tokens = count_tokens(" ".join(current)) if current else 0
            # The carry-over must never push this unit past the budget, so drop
            # overlap sentences until the unit fits.
            while current and current_tokens + cost > max_tokens:
                current.pop(0)
                current_tokens = count_tokens(" ".join(current)) if current else 0
        current.append(unit)
        current_tokens += cost
    flush()
    return chunks


def load_documents(paths: Iterable[Path]) -> list[Document]:
    """Read every path into a Document, skipping the experiment write-up."""
    documents: list[Document] = []
    for path in paths:
        if path.name in EXCLUDED_SOURCES:
            continue
        documents.append(Document(source=path.name, text=path.read_text(encoding="utf-8")))
    return documents


def default_corpus(root: Path) -> list[Path]:
    """The project README plus every document in docs/."""
    docs = sorted((root / "docs").glob("*.md"))
    readme = root / "README.md"
    paths = [readme] if readme.exists() else []
    return paths + [path for path in docs if path.name not in EXCLUDED_SOURCES]


def chunk_documents(
    documents: Sequence[Document],
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
) -> list[Chunk]:
    """Chunk every document, keeping source order."""
    chunks: list[Chunk] = []
    for document in documents:
        chunks.extend(
            chunk_text(
                document.text,
                source=document.source,
                max_tokens=max_tokens,
                overlap_tokens=overlap_tokens,
            )
        )
    return chunks
