"""Typed contracts exchanged between agents (Pydantic v2).

Agents pass validated structures — a Plan of Steps, ToolCalls, Observations, and a
Critique — instead of free-form text, which makes the pipeline testable and safe.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class Step(BaseModel):
    """A single planned action."""

    id: int
    thought: str = Field(..., description="Why this step is needed.")
    tool: str = Field(..., description="Tool name to call (or 'final_answer').")
    tool_input: str = Field("", description="Argument/query for the tool.")


class Plan(BaseModel):
    """The planner's decomposition of a task into ordered steps."""

    task: str
    steps: list[Step] = Field(default_factory=list)
    rationale: str = ""


class ToolCall(BaseModel):
    """A concrete tool invocation."""

    tool: str
    tool_input: str = ""


class Observation(BaseModel):
    """Result of executing a tool (possibly summarized)."""

    tool: str
    tool_input: str
    content: str
    summarized: bool = False
    ok: bool = True
    error: str | None = None
    latency_ms: float = 0.0


class Critique(BaseModel):
    """The critic's verdict on progress toward the goal."""

    verdict: Literal["finish", "continue", "replan"]
    reason: str = ""
    answer: str = Field("", description="Final answer when verdict == 'finish'.")
    confidence: float = Field(0.5, ge=0.0, le=1.0)


class TraceEvent(BaseModel):
    """One entry in the run trace (for observability/evaluation)."""

    step: int
    kind: str  # plan | act | observe | summarize | critique | finish | guardrail
    detail: dict[str, Any] = Field(default_factory=dict)


class RunResult(BaseModel):
    """Everything produced by one agentic run."""

    task: str
    answer: str
    success: bool = False
    steps_used: int = 0
    tools_used: list[str] = Field(default_factory=list)
    observations: list[Observation] = Field(default_factory=list)
    trace: list[TraceEvent] = Field(default_factory=list)
    elapsed_ms: float = 0.0
    stopped_reason: str = ""
    blocked: bool = False
