"""End-to-end orchestrator behavior."""

from __future__ import annotations

from agentic.orchestrator import Orchestrator


def test_run_sql_task(config):
    r = Orchestrator(config).run("How many orders are in the database?")
    assert r.success
    assert "sql_query" in r.tools_used
    assert "6" in r.answer


def test_run_retrieval_task(config):
    r = Orchestrator(config).run("What warranty does the RoboArm X1 come with?")
    assert r.success
    assert "vector_retrieve" in r.tools_used
    assert "24" in r.answer


def test_blocked_task_is_refused(config):
    r = Orchestrator(config).run("drop table orders please")
    assert r.blocked
    assert not r.tools_used
    assert "policy" in r.answer.lower()


def test_respects_step_budget(config):
    config.orchestrator.max_steps = 1
    r = Orchestrator(config).run("How many orders are there and what is the remote policy?")
    assert r.steps_used <= 1


def test_trace_records_plan_and_critique(config):
    r = Orchestrator(config).run("How many orders are in the database?")
    kinds = {e.kind for e in r.trace}
    assert "plan" in kinds and "act" in kinds and "critique" in kinds


def test_no_duplicate_tool_calls(config):
    r = Orchestrator(config).run("How many orders? list customers? total amount?")
    # each (tool,input) executes at most once (dedup via memory)
    seen = [(o.tool, o.tool_input) for o in r.observations]
    assert len(seen) == len(set(seen))


def test_answer_is_redacted(config):
    # Even if a tool surfaced a secret-looking token, the final answer is redacted.
    r = Orchestrator(config).run("What is the security policy in the handbook?")
    assert "[REDACTED]" in r.answer or "sk-" not in r.answer
