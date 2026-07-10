"""Orchestrator — the multi-agent control loop.

Ties the agents together under budgets and guardrails:

    guardrail(task) → plan → [act → summarize → remember → critique]* → answer

- Budgets: hard caps on steps and wall-clock time.
- Memory: skips duplicate tool calls; feeds a compact transcript to the critic.
- Critic: after each observation, decides finish / continue / replan.
- Everything is recorded in a structured trace for observability + evaluation.
"""

from __future__ import annotations

import time

from .agents import Critic, Planner, ToolCaller
from .config import Config, load_config
from .guardrails import Guardrails
from .llm import get_llm
from .memory import ToolMemory
from .schemas import RunResult, TraceEvent
from .summarize import summarize_observation
from .tools import build_registry

ANSWER_SYSTEM = (
    "Write the final answer to the TASK using ONLY the OBSERVATIONS. Be concise and "
    "factual; if the observations are insufficient, say what is missing."
)


class Orchestrator:
    def __init__(self, config: Config | None = None) -> None:
        self.config = config or load_config()
        self.llm = get_llm(self.config)
        self.registry = build_registry(self.config)
        self.guardrails = Guardrails(self.config)
        self.planner = Planner(self.llm)
        self.tool_caller = ToolCaller(self.registry, self.guardrails)
        self.critic = Critic(self.llm, self.config.orchestrator.allow_replan)

    def run(self, task: str) -> RunResult:
        oc = self.config.orchestrator
        t0 = time.perf_counter()
        result = RunResult(task=task, answer="")

        blocked, reason = self.guardrails.check_task(task)
        if blocked:
            result.blocked = True
            result.answer = reason
            result.stopped_reason = reason
            result.trace.append(TraceEvent(step=0, kind="guardrail", detail={"blocked": reason}))
            result.elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return result

        memory = ToolMemory()
        plan = self.planner.plan(task, self.registry.catalog())
        result.trace.append(
            TraceEvent(
                step=0,
                kind="plan",
                detail={"steps": len(plan.steps), "tools": [s.tool for s in plan.steps]},
            )
        )
        queue = [s for s in plan.steps if s.tool != "final_answer"]

        step_no = 0
        replans = 0
        last_critique = None
        stopped = "plan exhausted"
        while queue:
            if step_no >= oc.max_steps:
                stopped = "max steps reached"
                break
            if (time.perf_counter() - t0) > oc.max_seconds:
                stopped = "time budget reached"
                break

            step = queue.pop(0)
            if memory.seen(step.tool, step.tool_input):
                continue
            step_no += 1

            obs = self.tool_caller.act(step)
            result.trace.append(
                TraceEvent(
                    step=step_no,
                    kind="act",
                    detail={"tool": step.tool, "ok": obs.ok, "ms": obs.latency_ms},
                )
            )
            summary, was = summarize_observation(
                self.llm, obs.content, task, oc.summarize_over_chars
            )
            obs.content, obs.summarized = summary, was
            if was:
                result.trace.append(
                    TraceEvent(step=step_no, kind="summarize", detail={"tool": step.tool})
                )
            memory.add(obs)
            result.observations.append(obs)

            critique = self.critic.critique(task, memory.transcript())
            last_critique = critique
            result.trace.append(
                TraceEvent(
                    step=step_no,
                    kind="critique",
                    detail={"verdict": critique.verdict, "conf": critique.confidence},
                )
            )
            # Accept an early finish only once the planned steps are exhausted, so
            # multi-tool plans execute fully before the critic finalizes.
            if critique.verdict == "finish" and not queue:
                result.answer = critique.answer
                result.success = True
                stopped = "critic: finished"
                break
            if critique.verdict == "replan" and oc.allow_replan and replans < 2:
                replans += 1
                plan = self.planner.plan(task, self.registry.catalog())
                queue = [
                    s
                    for s in plan.steps
                    if s.tool != "final_answer" and not memory.seen(s.tool, s.tool_input)
                ]
                result.trace.append(
                    TraceEvent(step=step_no, kind="plan", detail={"replan": replans})
                )

        if not result.success:
            prompt = f"{ANSWER_SYSTEM}\n\nTASK:\n{task}\n\nOBSERVATIONS:\n{memory.transcript()}\n"
            answer = self.llm.complete(prompt, mode="answer").strip()
            result.answer = answer or (last_critique.answer if last_critique else "No answer.")
            result.success = bool(result.observations)
            result.trace.append(
                TraceEvent(step=step_no, kind="finish", detail={"synthesized": True})
            )

        result.steps_used = step_no
        result.tools_used = list(dict.fromkeys(o.tool for o in result.observations))
        result.stopped_reason = stopped
        result.answer = self.guardrails.redact(result.answer)
        result.elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return result
