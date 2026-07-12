"""Tests for the StubLLM brain and hashing embeddings."""

from __future__ import annotations

import json

from agentic.embeddings import HashingEmbeddings
from agentic.llm import StubLLM, get_llm, resolve_backend


def _planner_prompt(task, tools="vector_retrieve\nsql_query\nweb_search\nimage_qa"):
    return f"planner\n\nTASK:\n{task}\n\nTOOLS:\n{tools}\n"


def test_stub_planner_routes_to_sql():
    out = StubLLM().complete(
        _planner_prompt("How many orders are in the database?"), mode="planner"
    )
    plan = json.loads(out)
    tools = [s["tool"] for s in plan["steps"]]
    assert "sql_query" in tools
    assert tools[-1] == "final_answer"


def test_stub_planner_routes_to_vector():
    out = StubLLM().complete(
        _planner_prompt("What does the policy document say about remote work?"), mode="planner"
    )
    tools = [s["tool"] for s in json.loads(out)["steps"]]
    assert "vector_retrieve" in tools


def test_stub_planner_routes_to_websearch():
    out = StubLLM().complete(_planner_prompt("What is the latest news about AI?"), mode="planner")
    tools = [s["tool"] for s in json.loads(out)["steps"]]
    assert "web_search" in tools


def test_stub_critic_finish_when_evidence():
    prompt = "critic\n\nTASK:\nx\n\nOBSERVATIONS:\nThe answer is 42 units.\n"
    crit = json.loads(StubLLM().complete(prompt, mode="critic"))
    assert crit["verdict"] == "finish"
    assert "42" in crit["answer"]


def test_stub_summarize_is_query_aware():
    content = "The sky is blue. The warranty is 24 months. Cats are mammals. Water boils at 100C."
    prompt = f"summarize\n\nTASK:\nwhat is the warranty\n\nCONTENT:\n{content}\n"
    summary = StubLLM().complete(prompt, mode="summarize")
    assert "24 months" in summary


def test_get_llm_falls_back_to_stub_for_unknown_backend():
    class C:
        class llm:
            backend = "does-not-exist"
            openai_model = "x"
            local_llm_id = "y"
            temperature = 0.0

    assert isinstance(get_llm(C), StubLLM)


def test_resolve_backend_auto_without_key_is_stub(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert resolve_backend("auto") == "stub"


def test_resolve_backend_auto_with_key_is_openai(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert resolve_backend("auto") == "openai"


def test_resolve_backend_passthrough():
    assert resolve_backend("stub") == "stub"
    assert resolve_backend("local") == "local"


def test_get_llm_auto_offline_is_stub(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    class C:
        class llm:
            backend = "auto"
            openai_model = "gpt-4o-mini"
            local_llm_id = "Qwen/Qwen2.5-1.5B-Instruct"
            temperature = 0.0

    assert isinstance(get_llm(C), StubLLM)


def test_hashing_embeddings_deterministic_and_normalized():
    emb = HashingEmbeddings(dim=64)
    v1 = emb.embed_query("remote work policy")
    v2 = emb.embed_query("remote work policy")
    assert v1 == v2
    assert len(v1) == 64
    norm = sum(x * x for x in v1) ** 0.5
    assert abs(norm - 1.0) < 1e-6


def test_hashing_similar_texts_closer_than_unrelated():
    emb = HashingEmbeddings(dim=256)
    import numpy as np

    a = np.array(emb.embed_query("remote work vacation policy"))
    b = np.array(emb.embed_query("remote work from home days"))
    c = np.array(emb.embed_query("quantum chromodynamics lattice"))
    assert float(a @ b) > float(a @ c)
