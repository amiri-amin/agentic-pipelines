"""Tool-use memory — an episodic record of tool calls and their observations.

Lets the orchestrator avoid repeating identical calls, and gives the critic a
compact history of what has been tried and learned.
"""

from __future__ import annotations

from .schemas import Observation


class ToolMemory:
    def __init__(self) -> None:
        self._episodes: list[Observation] = []
        self._seen: set[tuple[str, str]] = set()

    def seen(self, tool: str, tool_input: str) -> bool:
        """Whether this exact tool call already happened (avoid loops)."""
        return (tool, tool_input.strip()) in self._seen

    def add(self, obs: Observation) -> None:
        self._episodes.append(obs)
        self._seen.add((obs.tool, obs.tool_input.strip()))

    def episodes(self) -> list[Observation]:
        return list(self._episodes)

    def transcript(self, max_chars: int = 2000) -> str:
        """Compact history for prompting the critic/answerer."""
        parts = []
        for e in self._episodes:
            status = "ok" if e.ok else f"error: {e.error}"
            parts.append(f"[{e.tool}({e.tool_input})] ({status})\n{e.content}")
        text = "\n\n".join(parts)
        return text[-max_chars:] if len(text) > max_chars else text
