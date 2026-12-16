"""The experiment's scoring and its document, tested without running a model."""

from __future__ import annotations

from sensor_triage.rag.evaluate import (
    Question,
    first_hit_rank,
    hit_at_k,
    hit_rate,
    mean_reciprocal_rank,
    reciprocal_rank,
)
from scripts.rag_experiment import ConfigResult, rank_cell, render_markdown


def test_hit_at_k_only_looks_at_the_top_k() -> None:
    sources = ["a.md", "b.md", "c.md"]
    assert hit_at_k(sources, ["a.md"], 1) is True
    assert hit_at_k(sources, ["c.md"], 2) is False
    assert hit_at_k(sources, ["c.md"], 3) is True
    assert hit_at_k(sources, ["c.md"], 0) is False


def test_first_hit_rank_reports_position_or_none() -> None:
    assert first_hit_rank(["a.md", "b.md"], ["b.md"]) == 2
    assert first_hit_rank(["a.md", "b.md"], ["z.md"]) is None


def test_hit_rate_and_mrr() -> None:
    assert hit_rate([True, True, False, False]) == 0.5
    assert hit_rate([]) == 0.0
    assert reciprocal_rank(4) == 0.25
    assert reciprocal_rank(None) == 0.0
    assert mean_reciprocal_rank([1, 2, None]) == (1 + 0.5 + 0) / 3


def test_rank_cell_reads_a_miss_as_a_miss() -> None:
    assert rank_cell(1) == "1"
    assert rank_cell(None) == "miss"


def sample_results() -> list[ConfigResult]:
    return [
        ConfigResult(
            model="fake/model-a",
            chunk_tokens=300,
            chunks=23,
            hit_at_1=0.9,
            hit_at_3=1.0,
            mrr=0.95,
            build_seconds=1.0,
            query_ms=5.0,
            ranks=(1, 2),
            top1=("doc-one.md", "doc-two.md"),
        ),
        ConfigResult(
            model="fake/model-b",
            chunk_tokens=800,
            chunks=9,
            hit_at_1=0.5,
            hit_at_3=1.0,
            mrr=0.75,
            build_seconds=0.5,
            query_ms=4.0,
            ranks=(1, None),
            top1=("doc-one.md", "doc-three.md"),
        ),
    ]


TWO_QUESTIONS = (
    Question("first question", ("doc-one.md",)),
    Question("second question", ("doc-two.md",)),
)


def test_render_markdown_uses_the_numbers_it_is_given() -> None:
    document = render_markdown(
        sample_results(), [("doc-one.md", 100), ("doc-two.md", 50)], TWO_QUESTIONS
    )

    assert "| `fake/model-a` | 300 | 23 | 0.90 | 1.00 | 0.950 |" in document
    assert "| `fake/model-b` | 800 | 9 | 0.50 | 1.00 | 0.750 |" in document
    assert "| **total** | **150** |" in document
    assert "`doc-three.md`" in document, "the document ranked first on a miss is recorded"
    assert "miss" in document
    assert "## Caveats" in document


def test_render_markdown_says_nothing_about_misses_when_there_are_none() -> None:
    perfect = [
        ConfigResult(
            model="fake/model-a",
            chunk_tokens=300,
            chunks=5,
            hit_at_1=1.0,
            hit_at_3=1.0,
            mrr=1.0,
            build_seconds=1.0,
            query_ms=5.0,
            ranks=(1, 1),
            top1=("doc-one.md", "doc-two.md"),
        )
    ]

    document = render_markdown(perfect, [("doc-one.md", 100)], TWO_QUESTIONS)

    assert "Where the right document was not ranked first" not in document
    assert "1.00" in document


def test_questions_carry_their_expected_sources() -> None:
    question = Question("how is IQR used?", ("anomaly-methods.md",))
    assert question.expected_sources == ("anomaly-methods.md",)


def test_render_markdown_reports_a_model_gap_instead_of_claiming_a_tie() -> None:
    """The summary is read from the results, so it cannot contradict the table."""
    apart = [
        ConfigResult(
            model="fake/model-a",
            chunk_tokens=300,
            chunks=5,
            hit_at_1=0.9,
            hit_at_3=1.0,
            mrr=0.95,
            build_seconds=1.0,
            query_ms=5.0,
            ranks=(1, 1),
            top1=("doc-one.md", "doc-two.md"),
        ),
        ConfigResult(
            model="fake/model-b",
            chunk_tokens=300,
            chunks=5,
            hit_at_1=0.5,
            hit_at_3=1.0,
            mrr=0.7,
            build_seconds=0.5,
            query_ms=4.0,
            ranks=(1, 2),
            top1=("doc-one.md", "doc-one.md"),
        ),
    ]

    document = render_markdown(apart, [("doc-one.md", 100)], TWO_QUESTIONS)

    assert "matched each other at each size" not in document
    assert "Quality tied" not in document
    assert "ran from 0.50 to 0.90" in document
