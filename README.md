---
title: Agentic Pipelines
emoji: 🤖
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 5.50.0
python_version: "3.11"
app_file: app.py
pinned: false
license: mit
short_description: Multi-agent workflows over RAG, SQL, web & image tools
---

# Agentic Pipelines (LangChain / AutoGen)

**Developed by Amin Amiri.** · **[Live demo](https://huggingface.co/spaces/amin-amiri/agentic-pipelines)**

Orchestrated **multi-agent workflows** — a **planner → tool-caller → critic** loop —
over real tools (**FAISS/Milvus** vector retrieval, **SQL**, **web search**,
**image QA**), with **guardrails**, **tool-use memory**, **observation
summarization**, **event-driven triggering**, and **evaluation automation**.

Runs and is fully tested **offline** with a deterministic brain (no API key, no
model downloads); real LLMs (OpenAI / local transformers) and semantic embeddings
plug in via config.

---

## Architecture

```mermaid
flowchart TD
    E[Event / Trigger<br/>file-drop · schedule · webhook · CLI] --> O[Orchestrator<br/>budgeted loop]
    O --> G{Guardrails<br/>block · allowlist · redact}
    G -->|blocked| X[Refused]
    G -->|ok| P[Planner<br/>task → Plan of Steps]
    P --> T[Tool-Caller<br/>Step → Tool → Observation]
    T --> S[Summarizer<br/>compress long observations]
    S --> M[(Tool-use Memory<br/>dedup · transcript)]
    M --> C[Critic<br/>finish / continue / replan]
    C -->|continue/replan| P
    C -->|finish| R[RunResult<br/>answer · trace · metrics]
    T -.-> TL[Tools: vector_retrieve · sql_query · web_search · image_qa]
```

## Features

- **Multi-agent orchestration** — planner, tool-caller, and critic exchange **typed
  Pydantic contracts** (`Plan`, `Step`, `Observation`, `Critique`, `RunResult`), not
  free text, under **step + wall-clock budgets**.
- **Tools** — FAISS document retrieval (Milvus-ready), read-only SQL analytics,
  DuckDuckGo web search, and image analysis/QA. Each tool fails soft (never crashes a
  run).
- **Bring your own data** — upload **PDF / TXT / DOCX** documents (added to the FAISS
  knowledge base) and **CSV / Excel** spreadsheets (loaded as queryable SQLite tables)
  straight from the web UI; the agents pick them up with no restart.
- **Dynamic execution graph** — every run renders an interactive **Plotly** graph
  (`Task → Planner → tools → Critic → Answer`) with per-node hover details.
- **Guardrails** — task blocklist (e.g. destructive SQL), a tool **allowlist**, and
  **secret/PII redaction** on everything shown or logged.
- **Tool-use memory** — episodic record that **deduplicates** repeated calls and
  feeds a compact transcript to the critic.
- **Observation summarization** — long tool outputs are compressed **query-aware**
  before re-entering the context.
- **Event-driven triggering** — run on a **file drop**, a **schedule**, or a
  **webhook** (FastAPI).
- **Evaluation automation** — a case suite scoring task success, **tool-selection
  accuracy**, **answer keyword recall**, steps, and latency — wired into CI.
- **Pluggable backends** — StubLLM (offline) / OpenAI / local transformers;
  hashing embeddings (offline) / sentence-transformers. Graceful fallback everywhere.

## Quickstart

```bash
# 1. Install (editable) — core is enough to run everything offline
pip install -e .            # or: pip install -r requirements-core.txt && export PYTHONPATH=src

# 2. Seed the demo SQL database
python scripts/seed_db.py --db-path data/demo.db

# 3. Run a task through the multi-agent pipeline
python -m agentic.cli run "How many orders are in the database?"
python -m agentic.cli run "What tire pressure and engine oil does the Aurora Sedan need?"
python -m agentic.cli run "What is the remote work policy?" --json

# 4. Run the evaluation suite
python -m agentic.cli eval

# 5. Event-driven: drop task files into a folder and watch them run
python -m agentic.cli watch data/inbox

# 6. Optional webhook service
pip install fastapi uvicorn
python -m agentic.cli serve      # POST /run {"task": "..."}
```

Example run output (offline stub brain routing to the right tool):

```
TASK: How many orders are in the database?
SUCCESS: True | steps: 1 | tools: sql_query | ~30 ms
[ 0] plan      steps=2; tools=['sql_query', 'final_answer']
[ 1] act       tool=sql_query; ok=True
[ 1] critique  verdict=finish; conf=0.7
ANSWER: … SELECT COUNT(*) AS count FROM orders … count 6
```

## Choosing the reasoning brain

The planner/critic/answer "brain" is pluggable. The default backend is **`auto`**:

- **`auto`** (default) — uses **OpenAI `gpt-4o-mini`** when an `OPENAI_API_KEY` is
  present (fast, reliable JSON), otherwise stays on the offline **StubLLM**. This keeps
  the free-CPU demo instant and the test suite deterministic, while transparently
  upgrading to a real LLM the moment a key is available.
- **`stub`** — deterministic offline routing brain (no key, no downloads).
- **`openai`** — force `gpt-4o-mini` (needs `OPENAI_API_KEY`).
- **`local`** — **Qwen2.5-1.5B-Instruct** via `transformers`. Real free-form reasoning,
  but it downloads weights and is **slow on a free CPU** (fine on a GPU) — opt-in only.

You can also switch the brain **at runtime** from the app's **🧠 Reasoning brain**
dropdown (it rebuilds the pipeline and reports the brain actually in use, including any
graceful fallback to Stub).

## Enabling real backends (optional)

Everything below is opt-in — the defaults need no keys and no downloads.

```bash
pip install -r requirements.txt          # full extras

# Real LLM (OpenAI-compatible):
export AGENTIC_LLM=openai OPENAI_API_KEY=sk-...
# …or a local open-source LLM (transformers) — Qwen2.5:
export AGENTIC_LLM=local LOCAL_LLM_ID=Qwen/Qwen2.5-1.5B-Instruct

# Semantic embeddings instead of hashing:
export AGENTIC_EMBEDDINGS=sentence-transformers

# Real web search / image captioning:
export AGENTIC_WEBSEARCH=auto            # DuckDuckGo (no key)
export AGENTIC_IMAGE_CAPTION=1           # download a caption model on first image
```

Configuration lives in `configs/default.yaml`; env vars override it (see
`.env.example`).

## Components

| Module | Role |
|---|---|
| `agentic/orchestrator.py` | The budgeted planner→act→summarize→critic control loop |
| `agentic/agents/` | `planner`, `tool_caller`, `critic` (+ optional `autogen_adapter`) |
| `agentic/tools/` | `vectorstore` (FAISS/Milvus), `sql`, `websearch`, `image_qa` + registry |
| `agentic/guardrails.py` | Task blocking, tool allowlist, secret redaction |
| `agentic/memory.py` | Tool-use (episodic) memory + dedup |
| `agentic/summarize.py` | Query-aware observation summarization |
| `agentic/triggers.py` | File-drop / schedule / (webhook) event triggering |
| `agentic/evaluation.py` | Eval harness + metrics |
| `agentic/llm.py`, `embeddings.py` | Pluggable, offline-capable backends |

## LangChain / AutoGen

LangChain provides the tool/vectorstore/LLM abstractions (FAISS, embeddings,
`ChatOpenAI`). The planner/tool-caller/critic orchestration is implemented directly
for full testability; an **AutoGen** group-chat adapter with the same roles is in
`agentic/agents/autogen_adapter.py` (`pip install pyautogen`).

## Extending — add a tool

```python
from agentic.tools.base import Tool
def my_fn(x: str) -> str: return f"handled: {x}"
registry.register(Tool("my_tool", "what it does", my_fn))
# add "my_tool" to guardrails.tool_allowlist and a routing rule in llm.ROUTING
```

## Testing & CI

```bash
pytest -q                 # 46 offline, deterministic tests
ruff check . && ruff format --check .
python -m agentic.cli eval
```

GitHub Actions runs lint + tests + the evaluation suite on every push.

## License

MIT — see [`LICENSE`](LICENSE).
