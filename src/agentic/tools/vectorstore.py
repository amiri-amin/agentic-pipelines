"""Vector retrieval tool — FAISS by default, Milvus (Lite) optional.

Indexes local documents (``.txt``/``.md``) and returns the most relevant chunks for
a query. Uses the configured embeddings (hashing fallback works offline).
"""

from __future__ import annotations

import re
from pathlib import Path

from ..embeddings import get_embeddings
from .base import Tool


def _chunk(text: str, size: int = 600, overlap: int = 80) -> list[str]:
    """Split text into overlapping chunks on paragraph/sentence boundaries."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    buf = ""
    for para in paras:
        if len(buf) + len(para) + 1 <= size:
            buf = f"{buf}\n{para}".strip()
        else:
            if buf:
                chunks.append(buf)
            if len(para) <= size:
                buf = para
            else:
                for i in range(0, len(para), size - overlap):
                    chunks.append(para[i : i + size])
                buf = ""
    if buf:
        chunks.append(buf)
    return chunks or ([text.strip()] if text.strip() else [])


_STOPWORDS = frozenset(
    "the a an of to in on for and or is are was what which how many who when where "
    "does do did with from about into according this that these those it its as by "
    "come comes have has i you we they me my our".split()
)


def _tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]{3,}", text.lower()) if w not in _STOPWORDS}


def _lexical_rerank(query: str, candidates, top_k: int):
    """Re-rank vector candidates by query-term overlap; vector order breaks ties.

    Candidates with zero lexical overlap keep their (lower) vector ranking, so the
    result degrades gracefully to pure vector search when the query shares no terms.
    """
    q = _tokens(query)
    scored = []
    for rank, doc in enumerate(candidates):
        overlap = len(q & _tokens(doc.page_content)) if q else 0
        scored.append((-overlap, rank, doc))
    scored.sort(key=lambda t: (t[0], t[1]))
    return [doc for _, _, doc in scored[:top_k]]


def _load_documents(docs_dir: str) -> list[tuple[str, str]]:
    """Return ``(chunk_text, source)`` pairs from all docs in ``docs_dir``."""
    out: list[tuple[str, str]] = []
    p = Path(docs_dir)
    if not p.exists():
        return out
    for f in sorted(p.rglob("*")):
        if f.suffix.lower() in {".txt", ".md"} and f.is_file():
            for ch in _chunk(f.read_text(encoding="utf-8", errors="ignore")):
                out.append((ch, f.name))
    return out


class VectorStore:
    """Lazily builds a FAISS index over the documents and answers queries."""

    def __init__(self, config) -> None:
        self.config = config
        self._store = None

    def _build(self):
        from langchain_community.vectorstores import FAISS

        embeddings = get_embeddings(self.config)
        pairs = _load_documents(self.config.docs_dir)
        if not pairs:
            return None
        texts = [t for t, _ in pairs]
        metadatas = [{"source": s} for _, s in pairs]
        return FAISS.from_texts(texts, embeddings, metadatas=metadatas)

    def retrieve(self, query: str) -> str:
        if self._store is None:
            self._store = self._build()
        if self._store is None:
            return (
                "No documents are indexed. Add .txt/.md files under the docs directory "
                "(see scripts/build_index.py)."
            )
        top_k = self.config.top_k
        # Hybrid retrieval: pull a wider candidate pool from the vector index, then
        # re-rank by lexical overlap with the query. This keeps recall high even with
        # the offline hashing embeddings, and generalises as the corpus grows.
        pool = max(top_k * 5, 20)
        candidates = self._store.similarity_search(query, k=pool)
        docs = _lexical_rerank(query, candidates, top_k)
        if not docs:
            return "No relevant passages found in the knowledge base."
        lines = []
        for i, d in enumerate(docs, 1):
            src = d.metadata.get("source", "?")
            lines.append(f"[{i}] ({src}) {d.page_content.strip()}")
        return "\n".join(lines)


def make_vector_tool(config) -> Tool:
    store = VectorStore(config)
    return Tool(
        name="vector_retrieve",
        description="Search the local document knowledge base (FAISS) for relevant passages.",
        fn=store.retrieve,
    )
