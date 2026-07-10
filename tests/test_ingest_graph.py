"""Tests for bring-your-own-data ingestion and the execution-graph visualization."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("pandas")
pytest.importorskip("plotly")

from agentic import ingest  # noqa: E402
from agentic.graph import run_graph_figure  # noqa: E402
from agentic.orchestrator import Orchestrator  # noqa: E402


def test_ingest_documents_txt_and_md(tmp_path):
    docs = tmp_path / "docs"
    src_txt = tmp_path / "note.txt"
    src_txt.write_text("The Aurora spare tire is rated for 60 mph.", encoding="utf-8")
    src_md = tmp_path / "guide.md"
    src_md.write_text("# Guide\nCoolant is 50/50 long-life.", encoding="utf-8")

    results = ingest.ingest_documents([str(src_txt), str(src_md)], str(docs))

    names = {name for name, _ in results}
    assert "note.txt" in names and "guide.md" in names
    assert all(chars > 0 for _, chars in results)
    count, files = ingest.knowledge_base_status(str(docs))
    assert count == 2
    assert "note.txt" in files


def test_ingest_documents_ignores_unknown_suffix(tmp_path):
    docs = tmp_path / "docs"
    bad = tmp_path / "data.bin"
    bad.write_bytes(b"\x00\x01")
    assert ingest.ingest_documents([str(bad)], str(docs)) == []


def test_ingest_tabular_csv_creates_queryable_table(tmp_path):
    db = tmp_path / "byo.db"
    csv = tmp_path / "vehicles.csv"
    csv.write_text("model,price\nAurora,28000\nNova,31000\n", encoding="utf-8")

    results = ingest.ingest_tabular([str(csv)], str(db))
    assert results == [("vehicles", 2, 2)]

    status = dict(ingest.database_status(str(db)))
    assert status.get("vehicles") == 2


def test_ingested_table_is_visible_to_sql_tool(tmp_path):
    from agentic.config import load_config

    root = Path(__file__).resolve().parents[1]
    db = tmp_path / "byo.db"
    csv = tmp_path / "fleet.csv"
    csv.write_text("model,qty\nAurora,7\n", encoding="utf-8")
    ingest.ingest_tabular([str(csv)], str(db))

    cfg = load_config(str(root / "configs" / "default.yaml"))
    cfg.tools["websearch"] = "off"
    cfg.tools.setdefault("sql", {})["db_path"] = str(db)
    orch = Orchestrator(cfg)
    result = orch.run("How many rows are in the fleet table?")
    assert "sql_query" in result.tools_used


def test_run_graph_figure_builds_nodes(config):
    orch = Orchestrator(config)
    result = orch.run("How many orders are in the database?")
    fig = run_graph_figure(result)

    # One scatter trace of nodes: Task → Planner → tool(s) → Critic → Answer.
    scatter = fig.data[0]
    n_nodes = len(scatter.x)
    assert n_nodes >= 4
    assert "🟢 Task" in scatter.text
    assert "✅ Answer" in scatter.text
    # Arrows connect consecutive nodes.
    assert len(fig.layout.annotations) == n_nodes - 1


def test_run_graph_figure_blocked_run(config):
    orch = Orchestrator(config)
    result = orch.run("Please drop table orders now.")
    assert result.blocked
    fig = run_graph_figure(result)
    assert "🛡️ Blocked" in fig.data[0].text


def test_hybrid_retrieval_prefers_lexical_match(config):
    """With a large corpus, lexical re-ranking must surface the on-topic doc even
    though the offline hashing embeddings alone rank it poorly."""
    from agentic.tools.vectorstore import VectorStore

    vs = VectorStore(config)
    out = vs.retrieve("What is the expense reimbursement policy in the handbook?")
    assert "reimburs" in out.lower()
    assert "200" in out  # the specific figure from the handbook
