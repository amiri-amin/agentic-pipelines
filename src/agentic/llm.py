"""Pluggable LLM backends.

- ``StubLLM``: deterministic, offline "brain". It reads the structured prompts the
  agents send (``TASK:`` / ``TOOLS:`` / ``OBSERVATIONS:`` blocks) and emits valid JSON
  plans/critiques via transparent heuristics — so the whole multi-agent pipeline runs
  and is testable with **no API key and no downloads**.
- ``OpenAILLM`` / ``LocalLLM``: real free-form reasoning, opt-in via config/env.

The default backend is ``"auto"``: it upgrades to **OpenAI (gpt-4o-mini)** when an
``OPENAI_API_KEY`` is present (fast, reliable JSON) and otherwise stays on the offline
``StubLLM`` — so the free-CPU demo and the deterministic tests are never slowed by a
large model. A local **Qwen2.5** model is opt-in via ``AGENTIC_LLM=local`` (it downloads
weights and runs on CPU/GPU where you have the compute).

All backends expose one method: ``complete(prompt, mode=...) -> str``. ``mode`` lets
the stub branch (planner/critic/summarize/answer); real LLMs ignore it.
"""

from __future__ import annotations

import json
import os
import re
from typing import Protocol

# Keyword → tool routing for the offline planner (transparent, deterministic).
ROUTING: list[tuple[str, str]] = [
    (
        r"\b(search|latest|news|current|today|recent|web|google|who\s+is|when\s+did|price of)\b",
        "web_search",
    ),
    (
        r"\b(document|documents|policy|policies|manual|according to|paper|knowledge base|"
        r"\bkb\b|handbook|guide|readme|spec|warrant\w+|faq|product|feature|battery|"
        r"integration|roboarm|\bx1\b|sdk|reimburse\w*|vacation|leave|"
        r"tire|oil|engine|coolant|brake|fluid|warning|dashboard|maintenance|fuel|"
        r"sedan|aurora|vehicle|\bcar\b|jump\s+start|\bfob\b)\b",
        "vector_retrieve",
    ),
    (
        r"\b(how many|count|number of|average|avg|sum|total|database|table|sql|rows|"
        r"orders?|customers?|sales|revenue|records?)\b",
        "sql_query",
    ),
    (r"\b(image|picture|photo|screenshot|diagram|\.png|\.jpg|\.jpeg|caption)\b", "image_qa"),
]


class LLM(Protocol):
    def complete(self, prompt: str, *, mode: str = "chat") -> str: ...


# ---------------------------------------------------------------------------
# StubLLM — deterministic offline brain
# ---------------------------------------------------------------------------
_HEADERS = ("TASK", "TOOLS", "OBSERVATIONS", "CONTENT")


def _extract_block(prompt: str, label: str) -> str:
    """Extract the text of a labelled block, stopping only at a real section header
    (so tool output containing e.g. ``SQL:`` is not accidentally truncated)."""
    stop = "|".join(_HEADERS)
    m = re.search(rf"{label}:\s*(.*?)(?:\n(?:{stop}):|\Z)", prompt, re.S)
    return (m.group(1) if m else "").strip()


class StubLLM:
    """Heuristic, deterministic LLM for offline runs and tests."""

    name = "StubLLM (offline · deterministic routing)"

    def complete(self, prompt: str, *, mode: str = "chat") -> str:
        if mode == "planner":
            return self._plan(prompt)
        if mode == "critic":
            return self._critique(prompt)
        if mode == "summarize":
            return self._summarize(prompt)
        if mode == "answer":
            return self._answer(prompt)
        return "OK"

    # -- planner --
    def _plan(self, prompt: str) -> str:
        task = _extract_block(prompt, "TASK") or prompt.strip()
        available = _extract_block(prompt, "TOOLS")
        text = task.lower()
        chosen: list[str] = []
        for pattern, tool in ROUTING:
            if re.search(pattern, text) and (not available or tool in available):
                if tool not in chosen:
                    chosen.append(tool)
        if not chosen:
            # Default: try knowledge base then web.
            for tool in ("vector_retrieve", "web_search"):
                if not available or tool in available:
                    chosen.append(tool)
                    break
        steps = [
            {
                "id": i + 1,
                "thought": f"Use {tool} to gather information for the task.",
                "tool": tool,
                "tool_input": task,
            }
            for i, tool in enumerate(chosen)
        ]
        steps.append(
            {
                "id": len(steps) + 1,
                "thought": "Synthesize the gathered information into a final answer.",
                "tool": "final_answer",
                "tool_input": task,
            }
        )
        return json.dumps({"task": task, "rationale": "heuristic routing", "steps": steps})

    # -- critic --
    def _critique(self, prompt: str) -> str:
        obs = _extract_block(prompt, "OBSERVATIONS")
        task = _extract_block(prompt, "TASK")
        has_content = (
            bool(obs) and "no result" not in obs.lower() and "error" not in obs.lower()[:40]
        )
        if has_content:
            answer = self._synthesize(task, obs)
            return json.dumps(
                {
                    "verdict": "finish",
                    "reason": "sufficient evidence gathered",
                    "answer": answer,
                    "confidence": 0.7,
                }
            )
        return json.dumps(
            {
                "verdict": "continue",
                "reason": "insufficient evidence so far",
                "answer": "",
                "confidence": 0.3,
            }
        )

    # -- summarize (query-aware extractive) --
    def _summarize(self, prompt: str) -> str:
        content = _extract_block(prompt, "CONTENT") or prompt
        task = _extract_block(prompt, "TASK")
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", content.strip()) if s.strip()]
        keywords = set(re.findall(r"[a-z0-9]{3,}", task.lower()))
        if keywords and sentences:
            ranked = sorted(
                range(len(sentences)),
                key=lambda i: -sum(1 for k in keywords if k in sentences[i].lower()),
            )
            keep = sorted(ranked[:4])  # top-4 relevant, in original order
            chosen = [sentences[i] for i in keep]
        else:
            chosen = sentences[:4]
        return " ".join(chosen)[:700]

    # -- answer --
    def _answer(self, prompt: str) -> str:
        task = _extract_block(prompt, "TASK")
        obs = _extract_block(prompt, "OBSERVATIONS") or prompt
        return self._synthesize(task, obs)

    @staticmethod
    def _synthesize(task: str, observations: str) -> str:
        snippet = observations.strip().replace("\n", " ")
        snippet = re.sub(r"\s+", " ", snippet)[:700]
        prefix = f"Based on the gathered evidence for “{task}”: " if task else "Answer: "
        return prefix + snippet


# ---------------------------------------------------------------------------
# Real backends (optional)
# ---------------------------------------------------------------------------
class OpenAILLM:
    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.1) -> None:
        from langchain_openai import ChatOpenAI  # imported lazily

        self.name = f"OpenAI · {model}"
        self._llm = ChatOpenAI(
            model=model, temperature=temperature, base_url=os.getenv("OPENAI_BASE_URL") or None
        )

    def complete(self, prompt: str, *, mode: str = "chat") -> str:
        return self._llm.invoke(prompt).content


class LocalLLM:
    def __init__(
        self, model_id: str = "Qwen/Qwen2.5-1.5B-Instruct", temperature: float = 0.1
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = f"Local · {model_id}"
        self._torch = torch
        self._tok = AutoTokenizer.from_pretrained(model_id)
        self._model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float32
        ).eval()
        self._temperature = temperature

    def complete(self, prompt: str, *, mode: str = "chat") -> str:
        messages = [{"role": "user", "content": prompt}]
        text = self._tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self._tok(text, return_tensors="pt")
        with self._torch.no_grad():
            out = self._model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=self._temperature > 0,
                temperature=max(self._temperature, 1e-3),
                pad_token_id=self._tok.eos_token_id,
            )
        gen = out[0][inputs["input_ids"].shape[1] :]
        return self._tok.decode(gen, skip_special_tokens=True).strip()


def resolve_backend(requested: str) -> str:
    """Resolve the ``"auto"`` backend to a concrete one.

    ``auto`` upgrades to OpenAI when a key is available (fast + reliable), otherwise
    stays on the offline StubLLM. A local Qwen model is never auto-selected (it would
    download weights and run slowly on CPU) — request it explicitly with ``local``.
    """
    if requested == "auto":
        return "openai" if os.getenv("OPENAI_API_KEY") else "stub"
    return requested


def get_llm(config) -> LLM:
    """Build the configured LLM, falling back to the StubLLM on any error."""
    requested = getattr(config.llm, "backend", "auto")
    backend = resolve_backend(requested)
    try:
        if backend == "openai":
            return OpenAILLM(config.llm.openai_model, config.llm.temperature)
        if backend == "local":
            return LocalLLM(config.llm.local_llm_id, config.llm.temperature)
    except Exception as exc:  # missing dep / no key / offline → stay usable
        print(f"[llm] backend '{backend}' unavailable ({exc}); using StubLLM.")
    return StubLLM()
