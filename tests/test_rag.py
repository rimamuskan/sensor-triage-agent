"""Retrieval tests, with the hashing embedder so nothing is downloaded."""

from __future__ import annotations

from pathlib import Path

import pytest

from sensor_triage.rag.chunking import chunk_documents, default_corpus, load_documents
from sensor_triage.rag.embeddings import HashingEmbedder
from sensor_triage.rag.store import RagIndex, build_from_project


@pytest.fixture
def hashing_index(project_root: Path) -> RagIndex:
    """An in-memory index over the real project docs."""
    index = RagIndex.ephemeral(HashingEmbedder(), name="test_docs")
    build_from_project(project_root, HashingEmbedder(), index=index, max_tokens=300)
    return index


def test_build_stores_every_chunk(project_root: Path) -> None:
    documents = load_documents(default_corpus(project_root))
    chunks = chunk_documents(documents, max_tokens=300)
    index = RagIndex.ephemeral(HashingEmbedder(), name="count_check")

    stored = index.build(chunks)

    assert stored == len(chunks)
    assert index.count() == len(chunks)


def test_retrieval_finds_the_document_that_answers(project_root: Path) -> None:
    index = RagIndex.ephemeral(HashingEmbedder(), name="tukey_check")
    build_from_project(project_root, HashingEmbedder(), index=index, max_tokens=300)

    hits = index.search("Tukey fences IQR multiplier", k=3)

    assert hits, "retrieval returned nothing"
    assert "anomaly-methods.md" in {hit.source for hit in hits}
    assert hits[0].score >= hits[-1].score, "hits come back best first"


def test_search_respects_k(hashing_index: RagIndex) -> None:
    assert len(hashing_index.search("quality score weights", k=1)) == 1
    assert len(hashing_index.search("quality score weights", k=2)) == 2


def test_hits_carry_source_and_chunk_index(hashing_index: RagIndex) -> None:
    hit = hashing_index.search("what status code means the job is unfinished", k=1)[0]
    assert hit.source.endswith(".md")
    assert hit.chunk_index >= 0
    assert hit.text.strip()
    assert -1.0 <= hit.score <= 1.0


def test_an_empty_index_is_refused() -> None:
    index = RagIndex.ephemeral(HashingEmbedder(), name="empty_check")
    with pytest.raises(ValueError):
        index.build([])


def test_rebuilding_replaces_rather_than_duplicates(project_root: Path) -> None:
    documents = load_documents(default_corpus(project_root))
    chunks = chunk_documents(documents, max_tokens=300)
    index = RagIndex.ephemeral(HashingEmbedder(), name="rebuild_check")

    index.build(chunks)
    index.build(chunks)

    assert index.count() == len(chunks)
