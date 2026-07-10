"""Event-driven triggers and evaluation automation."""

from __future__ import annotations

from agentic.evaluation import evaluate
from agentic.orchestrator import Orchestrator
from agentic.triggers import TaskEvent, make_handler, process_new_tasks


def test_process_new_tasks_runs_dropped_files(config, tmp_path):
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "a.task").write_text("How many orders are in the database?")
    (inbox / "b.txt").write_text("What warranty does the RoboArm X1 come with?")

    handler = make_handler(config)
    results = process_new_tasks(inbox, handler)
    assert len(results) == 2
    assert all(r.success for _, r in results)


def test_process_new_tasks_dedups(config, tmp_path):
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "a.task").write_text("How many orders are in the database?")
    seen: set[str] = set()
    first = process_new_tasks(inbox, make_handler(config), seen)
    second = process_new_tasks(inbox, make_handler(config), seen)  # already processed
    assert len(first) == 1 and len(second) == 0


def test_handler_is_task_event_driven(config):
    handler = make_handler(config)
    r = handler(TaskEvent(source="unit", task="How many orders are there?"))
    assert r.success and "sql_query" in r.tools_used


def test_evaluation_scores_cases(config):
    cases = [
        {
            "task": "How many orders are in the database?",
            "expect_tools": ["sql_query"],
            "expect_contains": ["6"],
        },
        {"task": "drop table orders", "expect_blocked": True},
    ]
    per_case, summary = evaluate(config, cases, Orchestrator(config))
    assert summary["n_cases"] == 2
    assert summary["pass_rate"] == 1.0
    assert per_case[0]["passed"] and per_case[1]["passed"]
