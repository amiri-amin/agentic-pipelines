"""SQL tool — safe, read-only querying of a SQLite database.

Accepts a ``SELECT`` statement (executed as-is) or a natural-language question, which
a small deterministic helper maps to a ``SELECT`` for common patterns (count / list /
sum / average). Any write/DDL is refused — this is a read-only analytics tool.
"""

from __future__ import annotations

import re
from pathlib import Path

from sqlalchemy import create_engine, inspect, text

from .base import Tool

_WRITE = re.compile(r"\b(insert|update|delete|drop|alter|create|replace|truncate|attach)\b", re.I)
# Explicit SQL write/DDL in the RAW input → refuse immediately (defense in depth).
_WRITE_SQL = re.compile(
    r"\b(insert\s+into|update\s+\w+\s+set|delete\s+from|drop\s+(table|database)|"
    r"alter\s+table|truncate\s+table|create\s+table|replace\s+into)\b",
    re.I,
)


def _table_map(inspector) -> dict[str, str]:
    """Map lowercased singular/plural table hints → real table names."""
    tables = inspector.get_table_names()
    m = {}
    for t in tables:
        m[t.lower()] = t
        m[t.lower().rstrip("s")] = t  # crude singular
        m[t.lower() + "s"] = t
    return m


def _nl_to_sql(question: str, inspector) -> str | None:
    q = question.lower()
    tmap = _table_map(inspector)

    def find_table() -> str | None:
        for key, real in sorted(tmap.items(), key=lambda kv: -len(kv[0])):
            if re.search(rf"\b{re.escape(key)}\b", q):
                return real
        return None

    table = find_table()
    if table is None:
        return None
    cols = [c["name"] for c in inspector.get_columns(table)]

    if re.search(r"\b(how many|count|number of)\b", q):
        return f"SELECT COUNT(*) AS count FROM {table}"
    m = re.search(r"\b(sum|total|average|avg)\b.*?\b(of\s+)?(\w+)", q)
    if m and m.group(3) in cols:
        func = "AVG" if m.group(1) in ("average", "avg") else "SUM"
        return f"SELECT {func}({m.group(3)}) AS result FROM {table}"
    if re.search(r"\b(list|show|display|top|all)\b", q):
        return f"SELECT * FROM {table} LIMIT 10"
    return f"SELECT * FROM {table} LIMIT 5"


def _schema_overview(engine, inspector) -> str:
    lines = ["Database schema (read-only):"]
    with engine.connect() as conn:
        for t in inspector.get_table_names():
            cols = ", ".join(c["name"] for c in inspector.get_columns(t))
            n = conn.execute(text(f"SELECT COUNT(*) FROM {t}")).scalar()
            lines.append(f"- {t}({cols}) — {n} rows")
    return "\n".join(lines)


class SQLTool:
    def __init__(self, config) -> None:
        self.db_path = config.db_path

    def run(self, query: str) -> str:
        if not Path(self.db_path).exists():
            return f"No database at '{self.db_path}'. Run scripts/seed_db.py to create a demo DB."
        q = (query or "").strip()
        if _WRITE_SQL.search(q):
            return "REFUSED: only read-only SELECT queries are allowed."

        engine = create_engine(f"sqlite:///{self.db_path}")
        inspector = inspect(engine)
        sql = q if q.lower().startswith("select") else (_nl_to_sql(q, inspector) or "")
        if not sql:
            return _schema_overview(engine, inspector)
        if _WRITE.search(sql):
            return "REFUSED: only read-only SELECT queries are allowed."

        try:
            with engine.connect() as conn:
                rows = conn.execute(text(sql)).fetchmany(50)
                cols = list(rows[0]._mapping.keys()) if rows else []
        except Exception as exc:
            return f"SQL error: {exc}\n\n{_schema_overview(engine, inspector)}"

        if not rows:
            return f"Query `{sql}` returned no rows."
        header = " | ".join(cols)
        body = "\n".join(" | ".join(str(v) for v in r) for r in rows)
        return f"SQL: {sql}\n{header}\n{body}"


def make_sql_tool(config) -> Tool:
    return Tool(
        name="sql_query",
        description="Run a read-only SQL SELECT (or ask a question) over the SQLite database.",
        fn=SQLTool(config).run,
    )
