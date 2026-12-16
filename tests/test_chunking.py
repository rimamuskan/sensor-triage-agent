"""Chunking tests: sizes are respected, nothing is lost, overlap works."""

from __future__ import annotations

from pathlib import Path

import pytest

from sensor_triage.rag.chunking import (
    chunk_documents,
    chunk_text,
    count_tokens,
    default_corpus,
    load_documents,
    split_sentences,
)

SAMPLE = (
    "Temperature is measured in degrees Celsius. "
    "Values outside the physical range are rejected, not flagged. "
    "Vibration is a dimensionless index on the platform's own scale. "
    "Humidity is relative humidity as a percentage. "
    "The cleaner interpolates gaps of at most three readings. "
    "Longer gaps fall back to a rolling mean over five readings. "
    "Each metric is scored separately, per device, because the scales differ."
)


def test_count_tokens_counts_words_and_punctuation() -> None:
    assert count_tokens("one two three") == 3
    assert count_tokens("a, b.") == 4
    assert count_tokens("") == 0


def test_split_sentences_keeps_punctuation() -> None:
    sentences = split_sentences(SAMPLE)
    assert len(sentences) == 7
    assert sentences[0].endswith("Celsius.")


def test_every_chunk_stays_within_the_token_budget() -> None:
    chunks = chunk_text(SAMPLE, source="sample.md", max_tokens=20, overlap_tokens=5)
    assert chunks
    assert all(chunk.tokens <= 20 for chunk in chunks)


def test_no_sentence_is_lost() -> None:
    chunks = chunk_text(SAMPLE, source="sample.md", max_tokens=25, overlap_tokens=8)
    packed = " ".join(chunk.text for chunk in chunks)
    for sentence in split_sentences(SAMPLE):
        assert sentence in packed


def test_neighbouring_chunks_overlap() -> None:
    chunks = chunk_text(SAMPLE, source="sample.md", max_tokens=25, overlap_tokens=12)
    assert len(chunks) > 1
    first_tail = chunks[0].text.split(". ")[-1].split(". ")[0]
    assert first_tail[:20] in chunks[1].text


def test_no_overlap_when_the_budget_is_zero() -> None:
    chunks = chunk_text(SAMPLE, source="sample.md", max_tokens=25, overlap_tokens=0)
    assert all(chunk.text.split()[0] for chunk in chunks)


def test_an_oversized_sentence_is_split_rather_than_dropped() -> None:
    long_sentence = " ".join(f"word{index}" for index in range(200)) + "."
    chunks = chunk_text(long_sentence, source="long.md", max_tokens=30, overlap_tokens=0)
    assert len(chunks) > 1
    assert all(chunk.tokens <= 30 for chunk in chunks)
    assert "word199." in " ".join(chunk.text for chunk in chunks)


def test_empty_text_produces_no_chunks() -> None:
    assert chunk_text("", source="empty.md") == []


def test_chunking_is_deterministic() -> None:
    first = chunk_text(SAMPLE, source="sample.md", max_tokens=25)
    second = chunk_text(SAMPLE, source="sample.md", max_tokens=25)
    assert first == second


def test_invalid_budget_is_refused() -> None:
    with pytest.raises(ValueError):
        chunk_text(SAMPLE, source="sample.md", max_tokens=0)


def test_default_corpus_is_the_readme_plus_docs(project_root: Path) -> None:
    names = [path.name for path in default_corpus(project_root)]
    assert "README.md" in names
    assert "anomaly-methods.md" in names
    assert "rag_experiment.md" not in names, "the experiment write-up is not corpus"


def test_load_documents_reads_every_path(project_root: Path) -> None:
    documents = load_documents(default_corpus(project_root))
    assert len(documents) >= 5
    assert all(document.text.strip() for document in documents)


def test_chunk_documents_keeps_sources_together(project_root: Path) -> None:
    documents = load_documents(default_corpus(project_root))
    chunks = chunk_documents(documents, max_tokens=200)
    assert {chunk.source for chunk in chunks} == {document.source for document in documents}
    assert all(chunk.tokens <= 200 for chunk in chunks)
