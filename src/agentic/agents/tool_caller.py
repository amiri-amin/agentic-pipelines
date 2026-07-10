"""Tool-caller agent — executes a step's tool call and returns an Observation.

Enforces the guardrail allowlist and redacts secrets from tool output.
"""

from __future__ import annotations

import time

from ..schemas import Observation, Step


class ToolCaller:
    def __init__(self, registry, guardrails) -> None:
        self.registry = registry
        self.guardrails = guardrails

    def act(self, step: Step) -> Observation:
        tool_name = step.tool
        tool_input = step.tool_input

        if not self.guardrails.tool_allowed(tool_name):
            return Observation(
                tool=tool_name,
                tool_input=tool_input,
                content="",
                ok=False,
                error=f"tool '{tool_name}' not in allowlist",
            )
        tool = self.registry.get(tool_name)
        if tool is None:
            return Observation(
                tool=tool_name,
                tool_input=tool_input,
                content="",
                ok=False,
                error=f"unknown tool '{tool_name}'",
            )

        t0 = time.perf_counter()
        raw = tool.run(tool_input)
        latency = (time.perf_counter() - t0) * 1000.0
        content = self.guardrails.redact(raw)
        ok = not content.startswith("ERROR:")
        return Observation(
            tool=tool_name,
            tool_input=tool_input,
            content=content,
            ok=ok,
            error=None if ok else content,
            latency_ms=round(latency, 1),
        )
