"""Guardrails, tool-use memory, and summarization."""

from __future__ import annotations

from agentic.guardrails import Guardrails
from agentic.llm import StubLLM
from agentic.memory import ToolMemory
from agentic.schemas import Observation
from agentic.summarize import summarize_observation


def test_guardrails_block_dangerous_task(config):
    g = Guardrails(config)
    blocked, reason = g.check_task("please DROP TABLE orders")
    assert blocked and "policy" in reason.lower()


def test_guardrails_allow_normal_task(config):
    g = Guardrails(config)
    blocked, _ = g.check_task("how many orders are there")
    assert not blocked


def test_guardrails_tool_allowlist(config):
    g = Guardrails(config)
    assert g.tool_allowed("sql_query")
    assert not g.tool_allowed("shell_exec")


def test_guardrails_redacts_secrets(config):
    g = Guardrails(config)
    out = g.redact("here is sk-ABCDEF0123456789ABCDEF and api_key=supersecret")
    assert "sk-ABCDEF" not in out
    assert "supersecret" not in out
    assert "[REDACTED]" in out


def test_memory_dedup_and_transcript():
    mem = ToolMemory()
    obs = Observation(tool="sql_query", tool_input="q", content="result 6")
    mem.add(obs)
    assert mem.seen("sql_query", "q")
    assert not mem.seen("sql_query", "other")
    assert "result 6" in mem.transcript()


def test_summarize_only_when_long():
    llm = StubLLM()
    short, was = summarize_observation(llm, "short text", "task", over_chars=800)
    assert not was and short == "short text"

    long_text = "The warranty is 24 months. " + ("filler sentence. " * 100)
    summary, was2 = summarize_observation(llm, long_text, "what is the warranty", over_chars=200)
    assert was2 and len(summary) < len(long_text)
    assert "24 months" in summary
