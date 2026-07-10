"""Planner, tool-caller, and critic agents."""

from __future__ import annotations

from agentic.agents import Critic, Planner, ToolCaller, parse_json
from agentic.guardrails import Guardrails
from agentic.llm import StubLLM
from agentic.schemas import Step
from agentic.tools import build_registry


def test_parse_json_handles_fences():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('noise {"b": 2} trailing') == {"b": 2}
    assert parse_json("not json") == {}


def test_planner_produces_plan_ending_in_final_answer():
    plan = Planner(StubLLM()).plan(
        "How many customers are there?", "sql_query: db\nvector_retrieve: docs"
    )
    assert plan.steps[-1].tool == "final_answer"
    assert any(s.tool == "sql_query" for s in plan.steps)


def test_planner_never_empty():
    plan = Planner(StubLLM()).plan("???", "final_answer: done")
    assert len(plan.steps) >= 1


def test_tool_caller_executes_and_allowlists(config):
    reg = build_registry(config)
    g = Guardrails(config)
    caller = ToolCaller(reg, g)

    obs = caller.act(Step(id=1, thought="", tool="sql_query", tool_input="how many orders"))
    assert obs.ok and "6" in obs.content

    denied = caller.act(Step(id=2, thought="", tool="shell_exec", tool_input="rm -rf /"))
    assert not denied.ok and "allowlist" in denied.error


def test_critic_finishes_with_evidence():
    crit = Critic(StubLLM()).critique("q", "[sql_query(q)] (ok)\ncount 6")
    assert crit.verdict == "finish"
    assert "6" in crit.answer


def test_critic_continues_without_evidence():
    crit = Critic(StubLLM()).critique("q", "")
    assert crit.verdict in ("continue", "replan")
