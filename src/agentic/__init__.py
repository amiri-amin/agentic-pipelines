"""Agentic Pipelines — orchestrated multi-agent workflows (planner/tool-caller/critic).

Runs fully offline with a deterministic StubLLM + hashing embeddings; optional
OpenAI / local-transformers LLMs and sentence-transformers embeddings plug in via
config. Tools: FAISS/Milvus retrieval, SQL, web search, image QA.
"""

__version__ = "0.1.0"

SUPERSTEP_TYPES = ("plan", "act", "observe", "summarize", "critique", "finish")
