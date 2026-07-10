"""Lightweight observability — pretty-print a run trace (rich if available)."""

from __future__ import annotations

from .schemas import RunResult


def render_run(result: RunResult) -> str:
    """Return a readable multi-line trace of a run (plain text)."""
    lines = [
        f"TASK: {result.task}",
        f"SUCCESS: {result.success} | steps: {result.steps_used} | "
        f"tools: {', '.join(result.tools_used) or '-'} | {result.elapsed_ms:.0f} ms",
        f"STOP: {result.stopped_reason}",
        "-" * 60,
    ]
    for ev in result.trace:
        detail = "; ".join(f"{k}={v}" for k, v in ev.detail.items())
        lines.append(f"[{ev.step:>2}] {ev.kind:<9} {detail}")
    lines.append("-" * 60)
    lines.append("ANSWER:")
    lines.append(result.answer)
    return "\n".join(lines)


def print_run(result: RunResult) -> None:
    try:
        from rich.console import Console
        from rich.panel import Panel

        console = Console()
        console.print(Panel.fit(render_run(result), title="agentic run", border_style="cyan"))
    except Exception:
        print(render_run(result))
