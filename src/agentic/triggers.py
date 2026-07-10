"""Event-driven triggering — run the pipeline in response to events.

Two built-in triggers:
- **File-drop**: watch a directory; when a ``.task``/``.txt`` file appears, run its
  contents as a task (great for queues / integrations).
- **Schedule**: run a fixed task on an interval.

A webhook trigger is provided by the optional FastAPI service (``api.py``). Each
trigger just calls a ``handler(TaskEvent) -> RunResult`` you provide.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .config import Config
from .orchestrator import Orchestrator
from .schemas import RunResult


@dataclass
class TaskEvent:
    source: str
    task: str


def make_handler(config: Config | None = None) -> Callable[[TaskEvent], RunResult]:
    """A handler that runs each event's task through the orchestrator."""
    orch = Orchestrator(config)

    def handler(event: TaskEvent) -> RunResult:
        return orch.run(event.task)

    return handler


def process_new_tasks(
    dirpath: str | Path,
    handler: Callable[[TaskEvent], RunResult],
    seen: set[str] | None = None,
) -> list[tuple[TaskEvent, RunResult]]:
    """Scan ``dirpath`` once; run any unseen ``.task``/``.txt`` files. Returns results."""
    seen = seen if seen is not None else set()
    out: list[tuple[TaskEvent, RunResult]] = []
    p = Path(dirpath)
    if not p.exists():
        return out
    for f in sorted(p.glob("*")):
        if f.suffix.lower() not in {".task", ".txt"} or not f.is_file():
            continue
        key = f"{f}:{f.stat().st_mtime_ns}"
        if key in seen:
            continue
        seen.add(key)
        task = f.read_text(encoding="utf-8", errors="ignore").strip()
        if not task:
            continue
        event = TaskEvent(source=str(f), task=task)
        out.append((event, handler(event)))
    return out


def watch_directory(
    dirpath: str | Path,
    handler: Callable[[TaskEvent], RunResult],
    poll_seconds: float = 2.0,
    max_iterations: int | None = None,
) -> None:  # pragma: no cover - long-running loop
    """Poll a directory for new task files and run them until stopped."""
    seen: set[str] = set()
    i = 0
    print(f"[trigger] watching {dirpath} (drop .task/.txt files to run) …")
    while max_iterations is None or i < max_iterations:
        for event, result in process_new_tasks(dirpath, handler, seen):
            print(f"[trigger] {event.source} → success={result.success} tools={result.tools_used}")
        i += 1
        time.sleep(poll_seconds)


def on_schedule(
    task: str,
    handler: Callable[[TaskEvent], RunResult],
    interval_seconds: float,
    iterations: int | None = None,
) -> list[RunResult]:  # pragma: no cover - timing loop
    """Run ``task`` every ``interval_seconds`` for ``iterations`` (or forever)."""
    results = []
    i = 0
    while iterations is None or i < iterations:
        results.append(handler(TaskEvent(source="schedule", task=task)))
        i += 1
        if iterations is not None and i >= iterations:
            break
        time.sleep(interval_seconds)
    return results
