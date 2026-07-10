"""Embeddings backends (LangChain-compatible).

- ``HashingEmbeddings`` (default): deterministic feature-hashing embeddings — no model
  download, works offline, good enough for keyword-overlap retrieval and tests.
- sentence-transformers: real semantic embeddings, opt-in.
"""

from __future__ import annotations

import hashlib
import math
import re

from langchain_core.embeddings import Embeddings

_TOKEN = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class HashingEmbeddings(Embeddings):
    """Deterministic feature-hashing embeddings (offline, dependency-free)."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in _tokenize(text):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)  # noqa: S324 (not security)
            idx = h % self.dim
            sign = 1.0 if (h >> 8) & 1 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def get_embeddings(config) -> Embeddings:
    """Build the configured embeddings, falling back to hashing on any error."""
    backend = getattr(config.embeddings, "backend", "hashing")
    if backend in ("sentence-transformers", "st"):
        try:
            from langchain_community.embeddings import HuggingFaceEmbeddings

            return HuggingFaceEmbeddings(model_name=config.embeddings.st_model)
        except Exception as exc:
            print(f"[embeddings] sentence-transformers unavailable ({exc}); using hashing.")
    return HashingEmbeddings(dim=getattr(config.embeddings, "dim", 256))
