"""Beautiful, interactive execution-graph visualization of a run (Plotly).

Renders the actual path a task took — Task → Planner → (tools, in order) → Critic →
Answer — as a styled directed graph with hover details. Updates per run.
"""

from __future__ import annotations

from .schemas import RunResult

_STYLE = {
    "task": ("#64748b", "🟢 Task"),
    "planner": ("#6366f1", "🧭 Planner"),
    "critic": ("#a855f7", "🔎 Critic"),
    "answer": ("#22c55e", "✅ Answer"),
    "guardrail": ("#ef4444", "🛡️ Guardrail"),
    "tool": ("#0ea5a4", "🔧 Tool"),
}
_TOOL_LABEL = {
    "vector_retrieve": "📚 Retrieve",
    "sql_query": "🗄️ SQL",
    "web_search": "🌐 Web",
    "image_qa": "🖼️ Image",
}


def _wrap(text: str, width: int = 42) -> str:
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return "<br>".join(lines[:6])


def run_graph_figure(result: RunResult):
    """Return a Plotly Figure visualizing the execution path of ``result``."""
    import plotly.graph_objects as go

    nodes: list[tuple[str, str, str]] = [("task", "🟢 Task", _wrap(result.task))]
    if result.blocked:
        nodes.append(("guardrail", "🛡️ Blocked", _wrap(result.stopped_reason)))
    else:
        nodes.append(("planner", "🧭 Planner", _wrap("Plans which tools to use")))
        for o in result.observations:
            label = _TOOL_LABEL.get(o.tool, f"🔧 {o.tool}")
            status = "ok" if o.ok else "error"
            nodes.append(
                (
                    "tool" if o.ok else "guardrail",
                    label,
                    _wrap(f"input: {o.tool_input}<br>{status} · {o.latency_ms:.0f} ms"),
                )
            )
        nodes.append(("critic", "🔎 Critic", _wrap(result.stopped_reason)))
        nodes.append(("answer", "✅ Answer", _wrap(result.answer)))

    n = len(nodes)
    xs = list(range(n))
    ys = [0.0] * n
    colors = [_STYLE.get(kind, _STYLE["tool"])[0] for kind, _, _ in nodes]
    labels = [lbl for _, lbl, _ in nodes]
    hovers = [f"<b>{lbl}</b><br>{h}" for _, lbl, h in nodes]

    fig = go.Figure()

    # Edges (arrows between consecutive nodes).
    for i in range(n - 1):
        fig.add_annotation(
            x=xs[i + 1],
            y=ys[i + 1],
            ax=xs[i],
            ay=ys[i],
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=3,
            arrowsize=1.4,
            arrowwidth=2.2,
            arrowcolor="#94a3b8",
            opacity=0.9,
        )

    # Nodes.
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="markers+text",
            marker=dict(size=46, color=colors, line=dict(width=3, color="white"), symbol="circle"),
            text=labels,
            textposition="bottom center",
            textfont=dict(size=12, color="#334155"),
            hovertext=hovers,
            hoverinfo="text",
            showlegend=False,
        )
    )

    fig.update_layout(
        title=dict(
            text=f"Execution graph — {result.steps_used} step(s), "
            f"{len(result.tools_used)} tool(s), {result.elapsed_ms:.0f} ms",
            font=dict(size=14),
        ),
        xaxis=dict(visible=False, range=[-0.6, n - 0.4]),
        yaxis=dict(visible=False, range=[-0.8, 0.8]),
        height=300,
        margin=dict(l=20, r=20, t=44, b=30),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig
