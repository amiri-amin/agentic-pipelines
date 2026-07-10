"""Tests for tools: vector retrieval, SQL (read-only), web search, image QA."""

from __future__ import annotations

import numpy as np
from PIL import Image

from agentic.tools import build_registry


def test_registry_has_all_tools(config):
    reg = build_registry(config)
    assert set(reg.names()) == {"vector_retrieve", "sql_query", "web_search", "image_qa"}
    assert "vector_retrieve:" in reg.catalog()


def test_vector_retrieve_finds_relevant_passage(config):
    reg = build_registry(config)
    out = reg.get("vector_retrieve").run("remote work policy days per week")
    assert "three days" in out.lower() or "remote" in out.lower()


def test_sql_count(config):
    reg = build_registry(config)
    out = reg.get("sql_query").run("How many orders are in the database?")
    assert "6" in out


def test_sql_natural_language_list(config):
    reg = build_registry(config)
    out = reg.get("sql_query").run("list the customers")
    assert "Ada Lovelace" in out


def test_sql_rejects_writes(config):
    reg = build_registry(config)
    out = reg.get("sql_query").run("DELETE FROM orders")
    assert "REFUSED" in out


def test_sql_direct_select(config):
    reg = build_registry(config)
    out = reg.get("sql_query").run("SELECT SUM(amount) AS total FROM orders")
    assert "total" in out.lower()


def test_websearch_off_is_graceful(config):
    reg = build_registry(config)
    out = reg.get("web_search").run("anything")
    assert "disabled" in out.lower()


def test_image_qa_reports_facts(config, tmp_path):
    img_path = tmp_path / "red.png"
    Image.fromarray(np.full((20, 40, 3), [200, 10, 10], dtype=np.uint8)).save(img_path)
    reg = build_registry(config)
    out = reg.get("image_qa").run(str(img_path))
    assert "40x20" in out and "red" in out.lower()


def test_image_qa_missing_file(config):
    reg = build_registry(config)
    out = reg.get("image_qa").run("/no/such/image.png")
    assert "not found" in out.lower()
