"""Critic agent — judges progress and decides finish / continue / replan.

Also produces the final answer (grounded in the observations) when finishing.
"""

from __future__ import annotations

from ..schemas import Critique

CRITIC_SYSTEM = (
    "You are a critic agent. Given the TASK and the OBSERVATIONS gathered so far, "
    "decide whether they are sufficient to answer. Respond ONLY with JSON: "
    '{"verdict": "finish"|"continue"|"replan", "reason": str, "answer": str, '
    '"confidence": number}. When verdict is "finish", "answer" must fully answer the '
    "task, grounded ONLY in the observations."
)


class Critic:
    def __init__(self, llm, allow_replan: bool = True) -> None:
        self.llm = llm
        self.allow_replan = allow_replan

    def critique(self, task: str, observations_text: str) -> Critique:
        from . import parse_json

        prompt = f"{CRITIC_SYSTEM}\n\nTASK:\n{task}\n\nOBSERVATIONS:\n{observations_text}\n"
        raw = self.llm.complete(prompt, mode="critic")
        data = parse_json(raw)

        verdict = str(data.get("verdict", "continue")).lower()
        if verdict not in ("finish", "continue", "replan"):
            verdict = "continue"
        if verdict == "replan" and not self.allow_replan:
            verdict = "continue"
        try:
            confidence = float(data.get("confidence", 0.5))
        except (TypeError, ValueError):
            confidence = 0.5
        return Critique(
            verdict=verdict,
            reason=str(data.get("reason", "")),
            answer=str(data.get("answer", "")),
            confidence=max(0.0, min(1.0, confidence)),
        )
