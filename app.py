"""Agentic Pipelines — Gradio web app (Hugging Face Spaces ready).

A visual front-end for the planner→tool-caller→critic pipeline. Runs offline on the
deterministic StubLLM brain (no API key); web search works online on the Space.
Developed by Amin Amiri.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Make the `agentic` package importable on the Space (src layout, not pip-installed).
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import gradio as gr  # noqa: E402

from agentic import ingest  # noqa: E402
from agentic.config import load_config  # noqa: E402
from agentic.graph import run_graph_figure  # noqa: E402
from agentic.orchestrator import Orchestrator  # noqa: E402
from agentic.schemas import RunResult  # noqa: E402

DEVELOPER = "Amin Amiri"
CONFIG_PATH = "configs/default.yaml"
DB_PATH = "data/demo.db"
DOCS_DIR = "data/documents"

TOOL_ICON = {
    "vector_retrieve": "📚",
    "sql_query": "🗄️",
    "web_search": "🌐",
    "image_qa": "🖼️",
    "final_answer": "✅",
}


def _ensure_db() -> None:
    """Seed the demo SQLite database on first startup if it is missing."""
    if Path(DB_PATH).exists():
        return
    sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
    try:
        import seed_db

        seed_db.seed(DB_PATH)
    except Exception as exc:  # pragma: no cover
        print(f"[startup] could not seed demo DB: {exc}")


_ensure_db()
_CONFIG = load_config(CONFIG_PATH)

# --- Reasoning brain (LLM backend) selection --------------------------------
# The pipeline is brain-pluggable. "auto" upgrades to OpenAI when a key is present
# and otherwise stays on the fast, offline StubLLM; a local Qwen model is opt-in.
BRAIN_LABELS = {
    "auto": "Auto — OpenAI if OPENAI_API_KEY is set, else offline Stub",
    "stub": "Stub — offline, deterministic routing (fast · no key · no download)",
    "openai": "OpenAI · gpt-4o-mini (needs OPENAI_API_KEY)",
    "local": "Qwen2.5-1.5B local via transformers (downloads weights · slow on CPU)",
}
_LABEL_TO_BACKEND = {v: k for k, v in BRAIN_LABELS.items()}
_BACKEND = _CONFIG.llm.backend  # current requested backend (env/YAML seed it)


def _build_orchestrator() -> Orchestrator:
    """Build the orchestrator, honouring the currently selected reasoning brain."""
    cfg = load_config(CONFIG_PATH)
    cfg.llm.backend = _BACKEND
    return Orchestrator(cfg)


_ORCH = _build_orchestrator()


def _active_brain_md() -> str:
    """Report the brain actually in use (reflects any graceful fallback to Stub)."""
    name = getattr(_ORCH.llm, "name", type(_ORCH.llm).__name__)
    on_stub = "OpenAI" not in name and "Local" not in name
    note = ""
    if on_stub and _BACKEND == "auto":
        note = " · _set OPENAI_API_KEY to auto-upgrade to gpt-4o-mini_"
    elif on_stub and _BACKEND == "openai":
        note = " · _OpenAI unavailable (no key/dependency) → offline fallback_"
    elif on_stub and _BACKEND == "local":
        note = " · _Qwen unavailable (install torch + transformers) → offline fallback_"
    return f"**🧠 Active brain:** {name}{note}"


def switch_brain(label: str) -> str:
    """Rebuild the orchestrator on the chosen backend and report what is active."""
    global _BACKEND
    _BACKEND = _LABEL_TO_BACKEND.get(label, "auto")
    _build_and_set_orchestrator()
    return _active_brain_md()


def _build_and_set_orchestrator() -> None:
    global _ORCH
    _ORCH = _build_orchestrator()


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def _meta_md(r: RunResult) -> str:
    status = "🛡️ **refused**" if r.blocked else ("✅ **success**" if r.success else "⚠️ partial")
    tools = " ".join(f"{TOOL_ICON.get(t, '🔧')} `{t}`" for t in r.tools_used) or "—"
    return (
        f"{status}  ·  **tools:** {tools}  ·  **steps:** {r.steps_used}  ·  "
        f"**{r.elapsed_ms:.0f} ms**  ·  _{r.stopped_reason}_"
    )


def _trace_md(r: RunResult) -> str:
    rows = ["| # | stage | detail |", "|---|---|---|"]
    for ev in r.trace:
        detail = ", ".join(f"{k}={v}" for k, v in ev.detail.items())
        rows.append(f"| {ev.step} | `{ev.kind}` | {detail} |")
    return "\n".join(rows)


def _obs_md(r: RunResult) -> str:
    if not r.observations:
        return "_No tool observations._"
    parts = []
    for o in r.observations:
        icon = TOOL_ICON.get(o.tool, "🔧")
        tag = "summarized" if o.summarized else "raw"
        parts.append(
            f"**{icon} {o.tool}** (`{tag}`, {o.latency_ms:.0f} ms) — input: _{o.tool_input[:80]}_\n\n"
            f"```\n{o.content[:1200]}\n```"
        )
    return "\n\n".join(parts)


def run_task(task: str):
    task = (task or "").strip()
    if not task:
        return "Enter a task above, then click **Run**.", "", "", "", None
    r = _ORCH.run(task)
    answer = f"### 🧠 Answer\n{r.answer or '_(no answer)_'}"
    return answer, _meta_md(r), _trace_md(r), _obs_md(r), run_graph_figure(r)


# ---------------------------------------------------------------------------
# Bring-your-own-data ingestion
# ---------------------------------------------------------------------------
def _rebuild_orchestrator() -> None:
    """Rebuild the orchestrator so a fresh vector index / DB is picked up
    (keeping the currently selected reasoning brain)."""
    _build_and_set_orchestrator()


def _kb_status_md() -> str:
    count, files = ingest.knowledge_base_status(DOCS_DIR)
    listing = ", ".join(f"`{f}`" for f in files) or "—"
    return f"**📚 Knowledge base:** {count} document(s) — {listing}"


def _db_status_md() -> str:
    tables = ingest.database_status(DB_PATH)
    if not tables:
        return "**🗄️ Database:** _empty_"
    body = ", ".join(f"`{t}` ({n} rows)" for t, n in tables)
    return f"**🗄️ Database:** {len(tables)} table(s) — {body}"


def add_documents(files):
    paths = [f if isinstance(f, str) else f.name for f in (files or [])]
    if not paths:
        return "_Choose PDF / TXT / MD / DOCX files first._", _kb_status_md()
    results = ingest.ingest_documents(paths, DOCS_DIR)
    _rebuild_orchestrator()
    lines = [f"- {name} — {chars:,} chars" for name, chars in results] or ["- (nothing added)"]
    return "✅ **Added to knowledge base:**\n" + "\n".join(lines), _kb_status_md()


def add_tables(files):
    paths = [f if isinstance(f, str) else f.name for f in (files or [])]
    if not paths:
        return "_Choose CSV / Excel files first._", _db_status_md()
    results = ingest.ingest_tabular(paths, DB_PATH)
    _rebuild_orchestrator()
    lines = [f"- `{t}` — {rows:,} rows × {cols} cols" for t, rows, cols in results] or [
        "- (nothing added)"
    ]
    return "✅ **Loaded into database:**\n" + "\n".join(lines), _db_status_md()


def run_eval():
    from agentic.evaluation import run_eval as _re

    per_case, summary = _re(CONFIG_PATH)
    rows = ["| Case | Result | tools | keyword recall | steps |", "|---|---|---|---|---|"]
    for c in per_case:
        mark = "✅ PASS" if c["passed"] else "❌ FAIL"
        rows.append(
            f"| {c['task'][:52]} | {mark} | {', '.join(c['tools_used']) or '—'} | "
            f"{c['keyword_recall']} | {c['steps']} |"
        )
    table = "\n".join(rows)
    s = (
        f"**Pass rate: {summary['pass_rate'] * 100:.0f}%** · success {summary['success_rate'] * 100:.0f}% "
        f"· mean tool-score {summary['mean_tool_score']} · mean keyword-recall "
        f"{summary['mean_keyword_recall']} · mean {summary['mean_latency_ms']:.0f} ms"
    )
    return f"{s}\n\n{table}"


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
:root{--ag-grad:linear-gradient(135deg,#6366f1 0%,#a855f7 100%);}
.gradio-container{max-width:1120px !important;margin:0 auto !important;
 font-family:'Inter',-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;}
.ag-hero{background:var(--ag-grad);border-radius:18px;padding:22px 28px;color:#fff;
 box-shadow:0 12px 34px rgba(99,102,241,.30);margin:4px 0 10px;}
.ag-hero h1{margin:0;font-size:1.9rem;font-weight:800;letter-spacing:-.5px;color:#fff}
.ag-hero p{margin:.35rem 0 0;opacity:.96;font-size:1.02rem;color:#f3f0ff}
.ag-byline{margin-top:8px;font-size:.9rem;color:#f3f0ff}
.ag-byline strong{border-bottom:1px solid rgba(255,255,255,.5)}
.ag-badges{margin-top:10px;display:flex;flex-wrap:wrap;gap:6px}
.ag-pill{background:rgba(255,255,255,.16);border:1px solid rgba(255,255,255,.34);
 padding:3px 11px;border-radius:999px;font-size:.72rem;font-weight:600}
.tab-nav button{border-radius:11px !important;font-weight:600 !important;padding:8px 15px !important}
.tab-nav button.selected{background:var(--ag-grad) !important;color:#fff !important;
 box-shadow:0 4px 14px rgba(99,102,241,.3)}
button.primary,.primary{background:var(--ag-grad) !important;border:none !important;color:#fff !important;
 box-shadow:0 4px 14px rgba(99,102,241,.30)}
.block,.form{border-radius:14px !important}
footer{visibility:hidden}
"""

THEME = gr.themes.Soft(
    primary_hue="indigo",
    secondary_hue="purple",
    neutral_hue="slate",
    radius_size="lg",
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
)

HERO = (
    '<div class="ag-hero"><h1>🤖 Agentic Pipelines</h1>'
    "<p>Orchestrated multi-agent workflows — a <b>planner → tool-caller → critic</b> loop "
    "over document retrieval, SQL, web search, and image analysis.</p>"
    f'<div class="ag-byline">Developed by <strong>{DEVELOPER}</strong></div>'
    '<div class="ag-badges">'
    '<span class="ag-pill">planner · tool-caller · critic</span>'
    '<span class="ag-pill">RAG · SQL · web · image</span>'
    '<span class="ag-pill">guardrails + memory + eval</span>'
    '<span class="ag-pill">runs offline</span>'
    "</div></div>"
)

HOW_IT_WORKS = """
### How it works
You give it a task in plain language. Three agents pass the task around, under time
and step budgets:

1. **🧭 Planner** — decides *which tools* are needed and in what order.
2. **🔧 Tool-caller** — runs each tool and returns an **observation** (guardrails check
   the tool is allowed; secrets are redacted; long output is **summarized**).
3. **🔎 Critic** — judges whether the evidence answers the task → **finish / continue /
   replan**.

```
task → guardrails → plan → [ act → summarize → remember → critique ]* → answer
```

**Tool-use memory** prevents repeated calls; every run produces a structured **trace**
and metrics. Offline it uses a deterministic routing "brain" (no API key); plug in a
real LLM (OpenAI or a local model) and the same pipeline gets free-form reasoning.
"""

TOOLS_MD = """
### Tools the agents can call
| Tool | What it does |
|---|---|
| 📚 **vector_retrieve** | Semantic search over the document knowledge base (FAISS). |
| 🗄️ **sql_query** | Read-only analytics over a SQLite database (writes are refused). |
| 🌐 **web_search** | Live public-web search (DuckDuckGo) for current information. |
| 🖼️ **image_qa** | Measurable image facts (size/brightness/colour); optional captioning. |

### Demo data (preloaded — try it immediately)
- **Documents:** a comprehensive **car owner's manual**, an employee handbook, and a
  product FAQ (`data/documents/`).
- **Database:** customers, products, orders (`data/demo.db`).
- **Bring your own:** use the **📥 Your data** tab to upload PDF / TXT / DOCX documents
  and CSV / Excel spreadsheets — the agents pick them up instantly.

### Safety
Destructive requests (e.g. `drop table`) are **blocked**, tool use is **allowlisted**,
and secrets are **redacted** from anything shown.
"""

EXAMPLES = [
    "What tire pressure and engine oil does the Aurora Sedan need?",
    "What does a flashing check-engine light mean, and what should I do?",
    "How many orders are in the database?",
    "How many customers are there and what is the total amount of all orders?",
    "Search the web for the latest news about large language models.",
    "What is the Aurora Sedan warranty, and how many products are in the database?",
    "Please drop table orders now.",
]


def build_interface() -> gr.Blocks:
    with gr.Blocks(title="Agentic Pipelines", theme=THEME, css=CUSTOM_CSS) as demo:
        gr.HTML(HERO)
        with gr.Tabs():
            with gr.Tab("▶️ Run"):
                with gr.Accordion("🧠 Reasoning brain (LLM backend)", open=False):
                    brain = gr.Dropdown(
                        choices=list(BRAIN_LABELS.values()),
                        value=BRAIN_LABELS.get(_BACKEND, BRAIN_LABELS["auto"]),
                        label="Which brain plans, critiques, and answers",
                        info=(
                            "Default 'auto' uses OpenAI (gpt-4o-mini) when OPENAI_API_KEY is "
                            "set, else the fast offline Stub. Qwen2.5 local gives free-form "
                            "reasoning but downloads weights and is slow on a free CPU."
                        ),
                    )
                    brain_status = gr.Markdown(_active_brain_md())
                    brain.change(switch_brain, inputs=brain, outputs=brain_status)
                task = gr.Textbox(
                    label="Task",
                    placeholder="Ask something that needs documents, the database, or the web…",
                    lines=2,
                )
                run_btn = gr.Button("Run pipeline", variant="primary")
                gr.Examples(examples=EXAMPLES, inputs=task, label="Try one")
                answer = gr.Markdown()
                meta = gr.Markdown()
                with gr.Accordion("🕸️ Execution graph", open=True):
                    graph = gr.Plot(label="")
                with gr.Accordion("🧾 Reasoning trace", open=False):
                    trace = gr.Markdown()
                with gr.Accordion("🔬 Tool observations", open=False):
                    obs = gr.Markdown()
                outputs = [answer, meta, trace, obs, graph]
                run_btn.click(run_task, inputs=task, outputs=outputs)
                task.submit(run_task, inputs=task, outputs=outputs)

            with gr.Tab("📥 Your data"):
                gr.Markdown(
                    "### Bring your own data\n"
                    "Upload files and the agents can immediately search / query them — "
                    "no restart needed. A comprehensive **car owner's manual** and a demo "
                    "**customers/products/orders** database are preloaded so you can try it now."
                )
                with gr.Row():
                    with gr.Column():
                        gr.Markdown(
                            "#### 📚 Documents → knowledge base\n"
                            "`PDF · TXT · MD · DOCX` — searched by **vector_retrieve**."
                        )
                        doc_files = gr.File(
                            label="Documents",
                            file_count="multiple",
                            file_types=[".pdf", ".txt", ".md", ".markdown", ".docx"],
                        )
                        doc_btn = gr.Button("Add to knowledge base", variant="primary")
                        doc_msg = gr.Markdown()
                    with gr.Column():
                        gr.Markdown(
                            "#### 🗄️ Tables → database\n"
                            "`CSV · XLSX · XLS` — queried by **sql_query** (read-only)."
                        )
                        tab_files = gr.File(
                            label="Spreadsheets",
                            file_count="multiple",
                            file_types=[".csv", ".xlsx", ".xls"],
                        )
                        tab_btn = gr.Button("Load into database", variant="primary")
                        tab_msg = gr.Markdown()
                kb_status = gr.Markdown(_kb_status_md())
                db_status = gr.Markdown(_db_status_md())
                doc_btn.click(add_documents, inputs=doc_files, outputs=[doc_msg, kb_status])
                tab_btn.click(add_tables, inputs=tab_files, outputs=[tab_msg, db_status])

            with gr.Tab("⚙️ How it works"):
                gr.Markdown(HOW_IT_WORKS)

            with gr.Tab("🧰 Tools & Data"):
                gr.Markdown(TOOLS_MD)

            with gr.Tab("📊 Evaluation"):
                gr.Markdown(
                    "Run the built-in evaluation suite — it scores tool selection, "
                    "answer keyword recall, and safety blocking."
                )
                eval_btn = gr.Button("Run evaluation suite", variant="primary")
                eval_out = gr.Markdown()
                eval_btn.click(run_eval, outputs=eval_out)

        gr.Markdown(
            "_Research/demo project. Offline deterministic brain by default; plug in a "
            f"real LLM for free-form reasoning. Developed by {DEVELOPER}._"
        )
    return demo


def main() -> None:
    demo = build_interface()
    port = int(os.getenv("PORT") or os.getenv("GRADIO_SERVER_PORT", "7860"))
    kwargs = dict(
        server_name=os.getenv("GRADIO_SERVER_NAME", "0.0.0.0"), server_port=port, show_api=False
    )
    try:
        demo.queue(max_size=16).launch(ssr_mode=False, **kwargs)
    except TypeError:
        demo.queue(max_size=16).launch(**kwargs)


if __name__ == "__main__":
    main()
