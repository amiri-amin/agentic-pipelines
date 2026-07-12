"""Configuration loading (YAML + environment overrides)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class LLMConfig:
    backend: str = "auto"  # auto | stub | openai | local
    temperature: float = 0.1
    openai_model: str = "gpt-4o-mini"
    local_llm_id: str = "Qwen/Qwen2.5-1.5B-Instruct"


@dataclass
class EmbeddingsConfig:
    backend: str = "hashing"
    st_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    dim: int = 256


@dataclass
class OrchestratorConfig:
    max_steps: int = 6
    max_seconds: float = 120.0
    summarize_over_chars: int = 800
    allow_replan: bool = True


@dataclass
class GuardrailsConfig:
    tool_allowlist: list[str] = field(
        default_factory=lambda: [
            "vector_retrieve",
            "sql_query",
            "web_search",
            "image_qa",
            "final_answer",
        ]
    )
    redact_secrets: bool = True
    block_patterns: list[str] = field(
        default_factory=lambda: [r"\bdelete\s+from\b", r"\bdrop\s+table\b", r"rm\s+-rf"]
    )


@dataclass
class Config:
    llm: LLMConfig = field(default_factory=LLMConfig)
    embeddings: EmbeddingsConfig = field(default_factory=EmbeddingsConfig)
    orchestrator: OrchestratorConfig = field(default_factory=OrchestratorConfig)
    guardrails: GuardrailsConfig = field(default_factory=GuardrailsConfig)
    tools: dict[str, Any] = field(default_factory=dict)
    evaluation: dict[str, Any] = field(default_factory=dict)

    # -- convenience accessors for tool settings --
    @property
    def index_dir(self) -> str:
        return self.tools.get("vectorstore", {}).get("index_dir", "data/index")

    @property
    def docs_dir(self) -> str:
        return self.tools.get("vectorstore", {}).get("docs_dir", "data/documents")

    @property
    def top_k(self) -> int:
        return int(self.tools.get("vectorstore", {}).get("top_k", 4))

    @property
    def db_path(self) -> str:
        return self.tools.get("sql", {}).get("db_path", "data/demo.db")

    @property
    def websearch_mode(self) -> str:
        return os.getenv("AGENTIC_WEBSEARCH", self.tools.get("websearch", "auto"))

    @property
    def image_qa_mode(self) -> str:
        return os.getenv("AGENTIC_IMAGE_QA", self.tools.get("image_qa", "auto"))


def load_config(path: str | Path | None = None) -> Config:
    """Load config from YAML (if present) and apply environment overrides."""
    data: dict[str, Any] = {}
    if path and Path(path).exists():
        data = yaml.safe_load(Path(path).read_text()) or {}

    cfg = Config(
        llm=LLMConfig(**{**LLMConfig().__dict__, **data.get("llm", {})}),
        embeddings=EmbeddingsConfig(
            **{**EmbeddingsConfig().__dict__, **data.get("embeddings", {})}
        ),
        orchestrator=OrchestratorConfig(
            **{**OrchestratorConfig().__dict__, **data.get("orchestrator", {})}
        ),
        guardrails=GuardrailsConfig(
            **{**GuardrailsConfig().__dict__, **data.get("guardrails", {})}
        ),
        tools=data.get("tools", {}),
        evaluation=data.get("evaluation", {}),
    )

    # Environment overrides (take precedence).
    cfg.llm.backend = os.getenv("AGENTIC_LLM", cfg.llm.backend)
    cfg.llm.openai_model = os.getenv("OPENAI_MODEL", cfg.llm.openai_model)
    cfg.llm.local_llm_id = os.getenv("LOCAL_LLM_ID", cfg.llm.local_llm_id)
    cfg.embeddings.backend = os.getenv("AGENTIC_EMBEDDINGS", cfg.embeddings.backend)
    cfg.orchestrator.max_steps = int(os.getenv("AGENTIC_MAX_STEPS", cfg.orchestrator.max_steps))
    cfg.orchestrator.max_seconds = float(
        os.getenv("AGENTIC_MAX_SECONDS", cfg.orchestrator.max_seconds)
    )
    return cfg
