"""Planner agent — decomposes a task into an ordered Plan of tool-using Steps."""

from __future__ import annotations

from ..schemas import Plan, Step

PLANNER_SYSTEM = (
    "You are a planning agent. Given a TASK and the available TOOLS, produce a short, "
    "ordered plan of steps that use the tools to accomplish the task, ending with a "
    "'final_answer' step. Respond ONLY with JSON of the form: "
    '{"task": str, "rationale": str, "steps": [{"id": int, "thought": str, '
    '"tool": str, "tool_input": str}]}. Use only the listed tool names.'
)


class Planner:
    def __init__(self, llm) -> None:
        self.llm = llm

    def plan(self, task: str, tool_catalog: str) -> Plan:
        from . import parse_json

        prompt = f"{PLANNER_SYSTEM}\n\nTASK:\n{task}\n\nTOOLS:\n{tool_catalog}\n"
        raw = self.llm.complete(prompt, mode="planner")
        data = parse_json(raw)
        steps = []
        for i, s in enumerate(data.get("steps", []) or []):
            try:
                steps.append(
                    Step(
                        id=int(s.get("id", i + 1)),
                        thought=str(s.get("thought", "")),
                        tool=str(s.get("tool", "final_answer")),
                        tool_input=str(s.get("tool_input", task)),
                    )
                )
            except Exception:
                continue
        if not steps:  # never return an empty plan
            steps = [Step(id=1, thought="Answer directly.", tool="final_answer", tool_input=task)]
        return Plan(task=task, steps=steps, rationale=str(data.get("rationale", "")))
