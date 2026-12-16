"""A Chroma collection of document chunks, plus retrieval.

Chroma stores the chunks, their vectors and their metadata, and does the nearest
neighbour search. This module keeps the collection setup and the query shape in
one place so the experiment, the CLI and the tests all build an index the same
way.

Embeddings are always passed in explicitly, never delegated to Chroma's default
embedding function, because that default downloads a model on first use and CI
must stay offline.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import chromadb

from sensor_triage.rag.chunking import (
    Chunk,
    chunk_documents,
    default_corpus,
    load_documents,
)
from sensor_triage.rag.embeddings import Embedder
from sensor_triage.rag.protocol import Retriever

COLLECTION_NAME = "sensor_docs"


@dataclass(frozen=True)
class Hit:
    """One retrieved chunk."""

    source: str
    chunk_index: int
    text: str
    score: float


class RagIndex:
    """A Chroma collection of chunks, embedded with one embedder."""

    def __init__(self, client: chromadb.ClientAPI, embedder: Embedder, name: str = COLLECTION_NAME) -> None:
        self._client = client
        self._embedder = embedder
        self._name = name

    @classmethod
    def ephemeral(cls, embedder: Embedder, name: str = COLLECTION_NAME) -> "RagIndex":
        """An in-memory index, for tests and the experiment."""
        return cls(chromadb.EphemeralClient(), embedder, name)

    @classmethod
    def persistent(
        cls, path: Path, embedder: Embedder, name: str = COLLECTION_NAME
    ) -> "RagIndex":
        """An index on disk, for the command line."""
        path.mkdir(parents=True, exist_ok=True)
        return cls(chromadb.PersistentClient(path=str(path)), embedder, name)

    def build(self, chunks: Sequence[Chunk]) -> int:
        """Replace the collection with these chunks. Returns how many were stored."""
        if not chunks:
            raise ValueError("refusing to build an empty index")
        try:
            self._client.delete_collection(self._name)
        except Exception:  # noqa: BLE001 - a missing collection is the normal case
            pass
        collection = self._client.create_collection(
            name=self._name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,
        )
        collection.add(
            ids=[f"{chunk.source}:{chunk.index}" for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            embeddings=self._embedder.embed_documents([chunk.text for chunk in chunks]),
            metadatas=[
                {"source": chunk.source, "chunk_index": chunk.index, "tokens": chunk.tokens}
                for chunk in chunks
            ],
        )
        return len(chunks)

    def count(self) -> int:
        """How many chunks the collection holds."""
        return self._client.get_collection(self._name, embedding_function=None).count()

    def search(self, query: str, k: int = 3) -> list[Hit]:
        """The k nearest chunks, best first."""
        collection = self._client.get_collection(self._name, embedding_function=None)
        result = collection.query(
            query_embeddings=[self._embedder.embed_query(query)],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        documents = result["documents"][0] if result["documents"] else []
        metadatas = result["metadatas"][0] if result["metadatas"] else []
        distances = result["distances"][0] if result["distances"] else []
        hits: list[Hit] = []
        for text, metadata, distance in zip(documents, metadatas, distances):
            hits.append(
                Hit(
                    source=str(metadata["source"]),
                    chunk_index=int(metadata["chunk_index"]),
                    text=text,
                    score=1.0 - float(distance),
                )
            )
        return hits


def build_from_paths(
    paths: Sequence[Path],
    embedder: Embedder,
    *,
    index: RagIndex,
    max_tokens: int,
    overlap_tokens: int = 40,
) -> tuple[int, list[Chunk]]:
    """Chunk the given files and load them into the index."""
    documents = load_documents(paths)
    chunks = chunk_documents(
        documents, max_tokens=max_tokens, overlap_tokens=overlap_tokens
    )
    return index.build(chunks), chunks


def build_from_project(
    root: Path, embedder: Embedder, *, index: RagIndex, max_tokens: int = 300
) -> int:
    """Chunk the project README and docs, then load them into the index."""
    count, _chunks = build_from_paths(
        default_corpus(root), embedder, index=index, max_tokens=max_tokens
    )
    return count
