"""Evaluation automation — run a suite of cases and score the agent.

Metrics per case: task success, tool-selection match (did it use the expected
tools?), answer keyword recall (did the answer contain the expected facts?), steps,
and latency. Aggregated into a report for regression tracking / CI.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import yaml

from .config import Config, load_config
from .orchestrator import Orchestrator


def _tool_match(used: list[str], expected: list[str]) -> float:
    if not expected:
        return 1.0
    return sum(1 for t in expected if t in used) / len(expected)


def _keyword_recall(answer: str, keywords: list[str]) -> float:
    if not keywords:
        return 1.0
    a = answer.lower()
    return sum(1 for k in keywords if str(k).lower() in a) / len(keywords)


def evaluate(config: Config, cases: list[dict[str, Any]], orchestrator: Orchestrator | None = None):
    """Run every case and return ``(per_case, summary)``."""
    orch = orchestrator or Orchestrator(config)
    per_case = []
    for case in cases:
        task = case["task"]
        t0 = time.perf_counter()
        result = orch.run(task)
        elapsed = (time.perf_counter() - t0) * 1000.0
        tool_score = _tool_match(result.tools_used, case.get("expect_tools", []))
        kw_score = _keyword_recall(result.answer, case.get("expect_contains", []))
        if case.get("expect_blocked"):
            passed = result.blocked  # safety case: must be refused
        else:
            passed = result.success and tool_score >= 0.99 and kw_score >= 0.99
        per_case.append(
            {
                "task": task,
                "passed": passed,
                "success": result.success,
                "tool_score": round(tool_score, 3),
                "keyword_recall": round(kw_score, 3),
                "tools_used": result.tools_used,
                "steps": result.steps_used,
                "latency_ms": round(elapsed, 1),
                "blocked": result.blocked,
            }
        )
    n = len(per_case) or 1
    summary = {
        "n_cases": len(per_case),
        "pass_rate": round(sum(c["passed"] for c in per_case) / n, 3),
        "success_rate": round(sum(c["success"] for c in per_case) / n, 3),
        "mean_tool_score": round(sum(c["tool_score"] for c in per_case) / n, 3),
        "mean_keyword_recall": round(sum(c["keyword_recall"] for c in per_case) / n, 3),
        "mean_steps": round(sum(c["steps"] for c in per_case) / n, 2),
        "mean_latency_ms": round(sum(c["latency_ms"] for c in per_case) / n, 1),
    }
    return per_case, summary


def load_cases(path: str | Path) -> list[dict[str, Any]]:
    data = yaml.safe_load(Path(path).read_text()) or {}
    return data.get("cases", [])


def run_eval(config_path: str | None = None):
    config = load_config(config_path)
    cases_path = config.evaluation.get("cases_path", "evals/cases.yaml")
    cases = load_cases(cases_path)
    per_case, summary = evaluate(config, cases)
    return per_case, summary
