"""Ask the project documentation a question.

    python -m sensor_triage.rag "how is the z-score threshold used?" --rebuild

Builds an index over README.md and docs/*.md with fastembed, stores it under
.chroma/, and prints the top chunks with their sources and scores.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from sensor_triage.rag.embeddings import DEFAULT_FASTEMBED_MODEL, FastEmbedEmbedder
from sensor_triage.rag.store import RagIndex, build_from_project

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
INDEX_DIR = PROJECT_ROOT / ".chroma"


def parse_args(argv: list[str]) -> argparse.Namespace:
    """A question, the number of chunks, and whether to rebuild."""
    parser = argparse.ArgumentParser(description="Search the project docs.")
    parser.add_argument("question", help="what to look for")
    parser.add_argument("--k", type=int, default=3, help="how many chunks to show")
    parser.add_argument("--model", default=DEFAULT_FASTEMBED_MODEL, help="embedding model")
    parser.add_argument(
        "--rebuild", action="store_true", help="rebuild the index before searching"
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    """Build or reuse the index, then print the best chunks."""
    args = parse_args(argv)
    if args.rebuild and INDEX_DIR.exists():
        shutil.rmtree(INDEX_DIR)
    embedder = FastEmbedEmbedder(args.model)
    index = RagIndex.persistent(INDEX_DIR, embedder)
    if args.rebuild or not INDEX_DIR.exists():
        count = build_from_project(PROJECT_ROOT, embedder, index=index)
        print(f"indexed {count} chunks with {embedder.name}")
    print(f"\nquestion: {args.question}\n")
    for rank, hit in enumerate(index.search(args.question, k=args.k), start=1):
        preview = " ".join(hit.text.split())[:300]
        print(f"{rank}. {hit.source} chunk {hit.chunk_index}  score {hit.score:.3f}")
        print(f"   {preview}\n")
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
