# Agentic Pipelines (LangChain / AutoGen) — Implementation Plan

A production-shaped, **offline-runnable**, tested multi-agent system.

## Goal
Orchestrated multi-agent workflows — **planner → tool-caller → critic** — over real
tools (FAISS/Milvus vector retrieval, SQL, web search, image QA), with **guardrails**,
**tool-use memory**, **observation summarization**, **event-driven triggering**, and
**evaluation automation**.

## Design principles
- **No paid API required.** The LLM is pluggable: a deterministic **StubLLM** (default)
  makes the whole pipeline run + testable offline; optional **OpenAI** (`OPENAI_API_KEY`)
  or **local transformers** backends give real reasoning. Same for embeddings: a
  deterministic **HashingEmbeddings** fallback keeps FAISS working with zero downloads;
  `sentence-transformers` is the real option.
- **Graceful degradation** everywhere (web search / image QA / Milvus optional → clean
  fallbacks). The core always runs.
- **Typed contracts** (Pydantic): `Plan`, `Step`, `ToolCall`, `Observation`, `Critique`,
  `RunResult` — so agents exchange validated structures, not free text.
- **Safety-first**: input/output guardrails, a tool **allowlist**, secret/PII redaction,
  step/time budgets.

## Architecture
```
Event/Trigger ─▶ Orchestrator
                   │  (loop, budgeted)
                   ├─▶ Planner   (task + tools + memory → Plan of Steps)
                   ├─▶ ToolCaller(Step → ToolCall → Tool → Observation)  ──▶ Summarizer
                   │        └─ Guardrails (allowlist, redaction) + Tool-use Memory
                   └─▶ Critic   (observations vs goal → continue / replan / finish)
                                    │
                                    ▼
                              RunResult (answer + trace + metrics)
```

## Components / build order
1. Project files (requirements, pyproject, gitignore, env, config).
2. `schemas.py` (typed contracts) → `config.py` → `llm.py` (Stub/OpenAI/local) →
   `embeddings.py` (Hashing/ST).
3. `tools/` — base + registry, `vectorstore` (FAISS), `sql` (sqlite), `websearch`
   (DuckDuckGo + fallback), `image_qa` (BLIP + fallback).
4. `guardrails.py`, `memory.py`, `summarize.py`, `observability.py`.
5. `agents/` — planner, tool_caller, critic (+ optional `autogen_adapter.py`).
6. `orchestrator.py` — the budgeted loop tying it together.
7. `triggers.py` — file-watch / schedule / webhook event triggering.
8. `evaluation.py` — eval harness (cases → run → metrics: success, tool-precision,
   steps, latency) with automation.
9. `cli.py` (+ optional FastAPI `api.py`).
10. `scripts/` (build_index, seed_db), sample `data/`, `evals/cases.yaml`.
11. Tests (use StubLLM + HashingEmbeddings → no API/downloads), docs, CI.

## Verification
- `pytest -q` (offline, deterministic).
- `python -m agentic.cli run "..."` executes a real multi-agent run over the tools.
- `python -m agentic.evaluation --config configs/default.yaml` runs the eval suite.
- `ruff check .` / `ruff format --check .`.
