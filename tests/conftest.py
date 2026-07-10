"""Shared fixtures. Everything runs offline (StubLLM + hashing embeddings)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from agentic.config import load_config  # noqa: E402


@pytest.fixture
def config(tmp_path):
    """Config using the repo's sample docs and a freshly seeded temp SQLite db."""
    import seed_db  # scripts/seed_db.py

    db = tmp_path / "test.db"
    seed_db.seed(str(db))

    cfg = load_config(str(ROOT / "configs" / "default.yaml"))
    cfg.llm.backend = "stub"
    cfg.embeddings.backend = "hashing"
    cfg.tools.setdefault("vectorstore", {})["docs_dir"] = str(ROOT / "data" / "documents")
    cfg.tools.setdefault("sql", {})["db_path"] = str(db)
    cfg.tools["websearch"] = "off"  # deterministic offline
    cfg.tools["image_qa"] = "auto"
    return cfg
