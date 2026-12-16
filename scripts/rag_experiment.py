"""The chunking experiment: two chunk sizes, two embedding models, ten questions.

    python -m scripts.rag_experiment

Builds four indexes over the same corpus, asks the same ten questions of each,
and writes docs/rag_experiment.md from whatever the run produced. No number in
that document is typed by hand.

Metrics, all computed from the run:
  hit@1  the top chunk comes from the document that should answer the question
  hit@3  one of the top three chunks does
  MRR    mean of 1/rank of the first correct chunk, so a hit at rank 1 counts
         more than a hit at rank 3
"""

from __future__ import annotations

import statistics
import sys
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from sensor_triage.rag.chunking import count_tokens, default_corpus, load_documents
from sensor_triage.rag.embeddings import FASTEMBED_MODELS, FastEmbedEmbedder
from sensor_triage.rag.evaluate import (
    Question,
    first_hit_rank,
    hit_rate,
    mean_reciprocal_rank,
)
from sensor_triage.rag.store import RagIndex

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT = PROJECT_ROOT / "docs" / "rag_experiment.md"
CHUNK_SIZES = (300, 800)
TOP_K = 3
OVERLAP_TOKENS = 40

QUESTIONS: tuple[Question, ...] = (
    Question("How is the z-score threshold used to flag an anomaly?", ("anomaly-methods.md",)),
    Question("What multiplier does the IQR check use for its fences?", ("anomaly-methods.md",)),
    Question(
        "Why does the spike check use the median of the previous readings?",
        ("anomaly-methods.md",),
    ),
    Question(
        "What temperature range is plausible before a row is rejected?", ("sensor-types.md",)
    ),
    Question("Is vibration measured in a physical unit?", ("sensor-types.md",)),
    Question("How are the weights in the quality score set?", ("data-quality.md",)),
    Question("When does the cleaner interpolate a missing value?", ("data-quality.md",)),
    Question("Which endpoints does the platform expose?", ("platform-api.md",)),
    Question(
        "What status code comes back for a quality report on an unfinished job?",
        ("platform-api.md",),
    ),
    Question(
        "How do I run the tests and which Python versions does CI use?", ("README.md",)
    ),
)


@dataclass(frozen=True)
class ConfigResult:
    """Everything one configuration produced."""

    model: str
    chunk_tokens: int
    chunks: int
    hit_at_1: float
    hit_at_3: float
    mrr: float
    build_seconds: float
    query_ms: float
    ranks: tuple[int | None, ...]
    top1: tuple[str, ...]


def run_config(
    model_name: str, chunk_tokens: int, documents, embedder: FastEmbedEmbedder
) -> ConfigResult:
    """Build one index and ask every question of it."""
    from sensor_triage.rag.chunking import chunk_documents

    chunks = chunk_documents(
        documents, max_tokens=chunk_tokens, overlap_tokens=OVERLAP_TOKENS
    )
    index = RagIndex.ephemeral(embedder, name=f"exp_{chunk_tokens}")
    started = time.perf_counter()
    index.build(chunks)
    build_seconds = time.perf_counter() - started

    ranks: list[int | None] = []
    top1: list[str] = []
    query_times: list[float] = []
    for question in QUESTIONS:
        began = time.perf_counter()
        hits = index.search(question.text, k=TOP_K)
        query_times.append((time.perf_counter() - began) * 1000.0)
        ranks.append(first_hit_rank([hit.source for hit in hits], question.expected_sources))
        top1.append(hits[0].source if hits else "none")

    top_1 = hit_rate([rank == 1 for rank in ranks])
    top_3 = hit_rate([rank is not None and rank <= TOP_K for rank in ranks])
    return ConfigResult(
        model=model_name,
        chunk_tokens=chunk_tokens,
        chunks=len(chunks),
        hit_at_1=top_1,
        hit_at_3=top_3,
        mrr=mean_reciprocal_rank(ranks),
        build_seconds=build_seconds,
        query_ms=statistics.mean(query_times),
        ranks=tuple(ranks),
        top1=tuple(top1),
    )


def rank_cell(rank: int | None) -> str:
    """How a rank reads in the per-question table."""
    return "miss" if rank is None else f"{rank}"


def render_markdown(
    results: list[ConfigResult],
    corpus: list[tuple[str, int]],
    questions: tuple[Question, ...] = QUESTIONS,
) -> str:
    """The experiment document, built only from the results passed in."""
    best = max(results, key=lambda r: (r.hit_at_1, r.mrr))
    worst = min(results, key=lambda r: (r.hit_at_1, r.mrr))
    total_questions = len(questions)
    lines: list[str] = []
    lines.append("# RAG chunking experiment")
    lines.append("")
    lines.append(f"Run on {date.today().isoformat()} by `python -m scripts.rag_experiment`.")
    lines.append("Every number below comes from that run; none is typed by hand.")
    lines.append("")
    lines.append("## Corpus")
    lines.append("")
    lines.append("| Source | Approximate tokens |")
    lines.append("| --- | --- |")
    for source, tokens in corpus:
        lines.append(f"| `{source}` | {tokens} |")
    lines.append(f"| **total** | **{sum(tokens for _, tokens in corpus)}** |")
    lines.append("")
    lines.append("## What was measured")
    lines.append("")
    lines.append(
        f"Four configurations: {len(CHUNK_SIZES)} chunk sizes ({CHUNK_SIZES[0]} and "
        f"{CHUNK_SIZES[1]} tokens) crossed with {len(FASTEMBED_MODELS)} embedding models, "
        f"each asked the same {total_questions} questions. Chunks are packed by whole "
        f"sentences with a {OVERLAP_TOKENS}-token tail overlap, so no answer is cut in half."
    )
    lines.append("")
    lines.append("- **hit@1**: the top chunk comes from the document that should answer the question.")
    lines.append("- **hit@3**: one of the top three chunks does.")
    lines.append("- **MRR**: the mean of 1/rank of the first correct chunk, so rank 1 counts")
    lines.append("  more than rank 3. It is the metric that separates configurations when")
    lines.append("  hit@3 saturates.")
    lines.append("")
    lines.append("## Results")
    lines.append("")
    lines.append("| Model | Chunk tokens | Chunks | hit@1 | hit@3 | MRR | Build (s) | Mean query (ms) |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for result in results:
        lines.append(
            f"| `{result.model}` | {result.chunk_tokens} | {result.chunks} | "
            f"{result.hit_at_1:.2f} | {result.hit_at_3:.2f} | {result.mrr:.3f} | "
            f"{result.build_seconds:.2f} | {result.query_ms:.0f} |"
        )
    lines.append("")
    lines.append("## Rank of the first correct chunk, per question")
    lines.append("")
    header = "| Question | " + " | ".join(
        f"{result.model.split('/')[-1]} {result.chunk_tokens}" for result in results
    ) + " |"
    lines.append(header)
    lines.append("| --- | " + " | ".join("---" for _ in results) + " |")
    for position, question in enumerate(questions):
        cells = " | ".join(rank_cell(result.ranks[position]) for result in results)
        lines.append(f"| {question.text} | {cells} |")
    lines.append("")
    lines.append("## What the numbers say")
    lines.append("")
    by_size: dict[int, list[ConfigResult]] = {}
    for result in results:
        by_size.setdefault(result.chunk_tokens, []).append(result)

    def hit_range(size: int) -> tuple[float, float]:
        """The lowest and highest hit@1 the models reached at one chunk size."""
        scores = [result.hit_at_1 for result in by_size[size]]
        return min(scores), max(scores)

    def widest_size() -> int:
        """The chunk size where the models disagreed most on hit@1."""
        return max(by_size, key=lambda size: hit_range(size)[1] - hit_range(size)[0])

    # Only a size that ran more than one model says anything about the models.
    comparable = [
        group for group in by_size.values() if len({result.model for result in group}) > 1
    ]
    quality_tied = all(
        len({(result.hit_at_1, result.mrr) for result in group}) == 1 for group in comparable
    )

    for size in sorted(by_size):
        group = by_size[size]
        scores = sorted({f"{result.hit_at_1:.2f}" for result in group})
        joined = " and ".join(scores)
        mrr_values = {f"{result.mrr:.3f}" for result in group}
        mrr_text = (
            f"MRR {mrr_values.pop()}"
            if len(mrr_values) == 1
            else f"MRR {min(result.mrr for result in group):.3f} to {max(result.mrr for result in group):.3f}"
        )
        lines.append(
            f"- At {size}-token chunks ({group[0].chunks} chunks) hit@1 was {joined} "
            f"across {len(group)} models, with {mrr_text}."
        )
    lines.append("")
    sizes = sorted(by_size)
    if len(sizes) >= 2:
        small, large = sizes[0], sizes[-1]
        small_best = max(result.hit_at_1 for result in by_size[small])
        large_best = max(result.hit_at_1 for result in by_size[large])
        if small_best != large_best:
            # Both effects are read from the results. The corpus grows as the
            # docs grow, and the models do not always tie, so a fixed sentence
            # about which factor mattered more would go stale here.
            spread_size = widest_size()
            low, high = hit_range(spread_size)
            lines.append(
                f"Chunk size moved hit@1 by up to {abs(small_best - large_best):.2f}: "
                f"{small}-token chunks reached {small_best:.2f} at their best against "
                f"{large_best:.2f} at {large} tokens. Across models, hit@1 at {spread_size} "
                f"tokens ran from {low:.2f} to {high:.2f}."
            )
        else:
            lines.append(
                f"Chunk size did not separate the models here: both sizes reached "
                f"{small_best:.2f} hit@1 at their best."
            )
        lines.append("")
    models = {result.model for result in results}
    if len(models) > 1:
        fastest = min(results, key=lambda r: r.build_seconds)
        slowest = max(results, key=lambda r: r.build_seconds)
        ratio = slowest.build_seconds / fastest.build_seconds if fastest.build_seconds else 0.0
        lines.append(
            f"On speed, `{fastest.model}` built the index in {fastest.build_seconds:.2f}s "
            f"against {slowest.build_seconds:.2f}s for `{slowest.model}` ({ratio:.1f}x)."
        )
        if comparable and quality_tied:
            lines.append(
                "Quality tied, so on this corpus the cheaper model is the better default, and "
                "that is worth revisiting only if a larger corpus separates them."
            )
        elif comparable:
            spread_size = widest_size()
            low, high = hit_range(spread_size)
            lines.append(
                f"Quality did not tie at every size, so speed alone does not settle the "
                f"default: at {spread_size} tokens hit@1 ran from {low:.2f} to {high:.2f}."
            )
        lines.append("")
    saturated = [result for result in results if result.hit_at_3 == 1.0]
    if saturated:
        lines.append(
            f"hit@3 was {max(result.hit_at_3 for result in results):.2f} in every configuration. "
            f"With a corpus of {sum(tokens for _, tokens in corpus)} tokens, three chunks cover a "
            "large share of the whole corpus, so hit@3 cannot discriminate here. That is a "
            "property of the corpus size, not of the retrieval, and it is why hit@1 and MRR carry "
            "the conclusion."
        )
        lines.append("")
    misses = [
        position
        for position, question in enumerate(questions)
        if any(result.ranks[position] != 1 for result in results)
    ]
    if misses:
        lines.append("Where the right document was not ranked first, this is what came first:")
        lines.append("")
        lines.append("| Question | Configuration | Rank of right doc | Document ranked first |")
        lines.append("| --- | --- | --- | --- |")
        for position in misses:
            for result in results:
                rank = result.ranks[position]
                if rank == 1:
                    continue
                lines.append(
                    f"| {questions[position].text} | `{result.model.split('/')[-1]}` "
                    f"{result.chunk_tokens} | {rank_cell(rank)} | `{result.top1[position]}` |"
                )
        lines.append("")
    lines.append("## Caveats")
    lines.append("")
    lines.append(
        f"- {total_questions} questions is a small sample. One question moving changes hit@1 by "
        f"{1 / total_questions:.2f}."
    )
    lines.append(
        "- Tokens are counted as words plus punctuation marks, not with a real BPE tokenizer. "
        "Both chunk sizes use the same counter, so the comparison holds, but the numbers are "
        "not what a provider would bill."
    )
    lines.append(
        "- One run, one machine, CPU only. Build time and query time are indicative, not a "
        "benchmark."
    )
    lines.append(
        "- The questions were written against documents the author also wrote, which flatters "
        "both models. Questions from a real user would be messier."
    )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    """Run all configurations, print the summary, write the document."""
    paths = default_corpus(PROJECT_ROOT)
    documents = load_documents(paths)
    corpus = [(document.source, count_tokens(document.text)) for document in documents]

    results: list[ConfigResult] = []
    for model_name in FASTEMBED_MODELS:
        embedder = FastEmbedEmbedder(model_name)
        for chunk_tokens in CHUNK_SIZES:
            result = run_config(model_name, chunk_tokens, documents, embedder)
            results.append(result)
            print(
                f"{model_name} @ {chunk_tokens}: chunks={result.chunks} "
                f"hit@1={result.hit_at_1:.2f} hit@3={result.hit_at_3:.2f} "
                f"mrr={result.mrr:.3f} build={result.build_seconds:.2f}s "
                f"query={result.query_ms:.0f}ms"
            )

    OUTPUT.write_text(render_markdown(results, corpus), encoding="utf-8")
    print(f"\nwrote {OUTPUT.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
