"""Tool interface + registry.

A Tool is a named, described callable ``run(input: str) -> str``. The registry is
built from config and injected into the agents. Every tool is defensive: it returns
a helpful string on failure rather than raising, so a bad tool call never crashes a
run (the critic/guardrails handle recovery).
"""

from __future__ import annotations

from collections.abc import Callable


class Tool:
    """A named tool the agents can call."""

    def __init__(self, name: str, description: str, fn: Callable[[str], str]) -> None:
        self.name = name
        self.description = description
        self._fn = fn

    def run(self, tool_input: str) -> str:
        try:
            return self._fn(tool_input or "")
        except Exception as exc:  # never crash a run on a tool error
            return f"ERROR: tool '{self.name}' failed: {exc}"


class ToolRegistry:
    """Holds the available tools and exposes a catalog for the planner."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def catalog(self) -> str:
        """Human/LLM-readable list of tools for prompts."""
        return "\n".join(f"- {t.name}: {t.description}" for t in self._tools.values())


def build_registry(config) -> ToolRegistry:
    """Construct the tool registry from config (with graceful fallbacks)."""
    from .image_qa import make_image_qa_tool
    from .sql import make_sql_tool
    from .vectorstore import make_vector_tool
    from .websearch import make_websearch_tool

    reg = ToolRegistry()
    reg.register(make_vector_tool(config))
    reg.register(make_sql_tool(config))
    reg.register(make_websearch_tool(config))
    reg.register(make_image_qa_tool(config))
    return reg
