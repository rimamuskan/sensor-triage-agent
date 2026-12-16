"""Embedders, behind a two-method protocol.

``FastEmbedEmbedder`` runs ONNX models through fastembed, which means no torch:
the whole dependency is about 90 to 130 MB per model instead of a gigabyte of
PyTorch. It is used for the experiment and the command line.

``HashingEmbedder`` needs no model and no download at all: it hashes words into a
fixed vector, so lexical overlap becomes cosine similarity. Tests use it, which
is why CI can exercise ingest and retrieval with no network.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol, Sequence

WORD = re.compile(r"[a-z0-9]+")

DEFAULT_FASTEMBED_MODEL = "BAAI/bge-small-en-v1.5"
FASTEMBED_MODELS = (
    "BAAI/bge-small-en-v1.5",
    "sentence-transformers/all-MiniLM-L6-v2",
)


class Embedder(Protocol):
    """What the index needs from an embedding model."""

    name: str

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """One vector per document chunk."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """One vector for a question."""
        ...


class FastEmbedEmbedder:
    """ONNX embeddings through fastembed. Downloads the model on first use."""

    def __init__(self, model_name: str = DEFAULT_FASTEMBED_MODEL) -> None:
        from fastembed import TextEmbedding  # heavy optional dependency, imported lazily

        self.name = model_name
        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [
            [float(value) for value in vector] for vector in self._model.embed(list(texts))
        ]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class HashingEmbedder:
    """A deterministic bag-of-words embedder: no model, no download, no network."""

    def __init__(self, dims: int = 256) -> None:
        if dims <= 0:
            raise ValueError("dims must be positive")
        self.dims = dims
        self.name = f"hashing-{dims}"

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dims
        for word in WORD.findall(text.lower()):
            digest = hashlib.sha256(word.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dims
            vector[index] += 1.0
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:
            return vector
        return [value / norm for value in vector]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)
