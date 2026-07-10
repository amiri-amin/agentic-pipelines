"""Agents: planner, tool-caller, critic."""

from __future__ import annotations

import json
import re
from typing import Any


def parse_json(text: str) -> dict[str, Any]:
    """Best-effort extraction of a JSON object from an LLM response."""
    if not text:
        return {}
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    # Direct parse, else grab the outermost {...}.
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        pass
    start, depth = text.find("{"), 0
    if start == -1:
        return {}
    for i in range(start, len(text)):
        depth += (text[i] == "{") - (text[i] == "}")
        if depth == 0:
            try:
                obj = json.loads(text[start : i + 1])
                return obj if isinstance(obj, dict) else {}
            except Exception:
                return {}
    return {}


from .critic import Critic  # noqa: E402
from .planner import Planner  # noqa: E402
from .tool_caller import ToolCaller  # noqa: E402

__all__ = ["Planner", "ToolCaller", "Critic", "parse_json"]
