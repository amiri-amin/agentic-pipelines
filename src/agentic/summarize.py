"""Observation summarization — compress long tool outputs before feeding them back.

Keeps the agent context small and focused. Uses the configured LLM (the StubLLM does
extractive summarization offline).
"""

from __future__ import annotations


def summarize_observation(llm, content: str, task: str, over_chars: int) -> tuple[str, bool]:
    """Return ``(text, was_summarized)``. Summarize only if longer than ``over_chars``."""
    if not content or len(content) <= over_chars:
        return content, False
    prompt = (
        "Summarize the CONTENT below into the key facts relevant to the TASK. "
        "Be faithful and concise.\n\n"
        f"TASK:\n{task}\n\nCONTENT:\n{content}\n"
    )
    try:
        summary = llm.complete(prompt, mode="summarize").strip()
    except Exception:
        summary = ""
    if not summary:
        summary = content[:over_chars] + " …[truncated]"
    return summary, True
