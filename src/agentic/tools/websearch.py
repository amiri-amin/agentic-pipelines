"""Web search tool — DuckDuckGo (free, no API key) with an offline-safe fallback."""

from __future__ import annotations

from .base import Tool


class WebSearch:
    def __init__(self, config) -> None:
        self.mode = config.websearch_mode  # auto | off

    def run(self, query: str) -> str:
        if self.mode == "off":
            return "Web search is disabled by configuration."
        query = (query or "").strip()
        if not query:
            return "No search query provided."
        try:
            from duckduckgo_search import DDGS

            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=5))
        except Exception as exc:
            return (
                f"Web search unavailable ({exc}). Install duckduckgo-search and ensure "
                "network access, or set AGENTIC_WEBSEARCH=off."
            )
        if not results:
            return f"No web results for '{query}'."
        lines = []
        for i, r in enumerate(results, 1):
            title = r.get("title", "")
            body = r.get("body", "")
            href = r.get("href", "")
            lines.append(f"[{i}] {title}\n{body}\n{href}")
        return "\n\n".join(lines)


def make_websearch_tool(config) -> Tool:
    return Tool(
        name="web_search",
        description="Search the public web (DuckDuckGo) for current information.",
        fn=WebSearch(config).run,
    )
