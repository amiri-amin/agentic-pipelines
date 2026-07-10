"""Bring-your-own-data ingestion.

- Documents (PDF / TXT / MD / DOCX) → the FAISS knowledge base (as text files in the
  docs directory; PDFs are text-extracted).
- Tabular files (CSV / Excel) → tables in the SQLite database, queryable by the SQL
  tool.

All functions are defensive and return a summary of what was ingested.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

DOC_SUFFIXES = {".pdf", ".txt", ".md", ".markdown", ".docx"}
TABULAR_SUFFIXES = {".csv", ".xlsx", ".xls"}


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", Path(name).stem).strip("_").lower() or "table"


def _pdf_to_text(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return "\n\n".join((page.extract_text() or "") for page in reader.pages)


def _docx_to_text(path: Path) -> str:
    from docx import Document  # optional dep

    doc = Document(str(path))
    return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())


def ingest_documents(file_paths: list[str], docs_dir: str) -> list[tuple[str, int]]:
    """Add documents to the knowledge base. Returns ``[(name, chars), …]``."""
    out: list[tuple[str, int]] = []
    dest = Path(docs_dir)
    dest.mkdir(parents=True, exist_ok=True)
    for fp in file_paths or []:
        p = Path(fp)
        suffix = p.suffix.lower()
        if suffix not in DOC_SUFFIXES or not p.exists():
            continue
        try:
            if suffix == ".pdf":
                text = _pdf_to_text(p)
                (dest / f"{p.stem}.txt").write_text(text, encoding="utf-8")
            elif suffix == ".docx":
                text = _docx_to_text(p)
                (dest / f"{p.stem}.txt").write_text(text, encoding="utf-8")
            else:  # .txt / .md
                text = p.read_text(encoding="utf-8", errors="ignore")
                shutil.copy2(p, dest / p.name)
        except Exception as exc:  # noqa: BLE001
            out.append((f"{p.name} (failed: {exc})", 0))
            continue
        out.append((p.name, len(text)))
    return out


def ingest_tabular(file_paths: list[str], db_path: str) -> list[tuple[str, int, int]]:
    """Load CSV/Excel files into SQLite tables. Returns ``[(table, rows, cols), …]``."""
    import pandas as pd
    from sqlalchemy import create_engine

    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{db_path}")
    out: list[tuple[str, int, int]] = []
    for fp in file_paths or []:
        p = Path(fp)
        suffix = p.suffix.lower()
        if suffix not in TABULAR_SUFFIXES or not p.exists():
            continue
        try:
            if suffix == ".csv":
                frames = {_safe_name(p.name): pd.read_csv(p)}
            else:
                sheets = pd.read_excel(p, sheet_name=None)  # dict of DataFrames
                base = _safe_name(p.name)
                frames = {
                    (base if name in ("Sheet1", 0) else _safe_name(f"{base}_{name}")): df
                    for name, df in sheets.items()
                }
            for table, df in frames.items():
                df.to_sql(table, engine, if_exists="replace", index=False)
                out.append((table, int(df.shape[0]), int(df.shape[1])))
        except Exception as exc:  # noqa: BLE001
            out.append((f"{p.name} (failed: {exc})", 0, 0))
    return out


def knowledge_base_status(docs_dir: str) -> tuple[int, list[str]]:
    p = Path(docs_dir)
    files = (
        sorted(f.name for f in p.glob("*") if f.suffix.lower() in {".txt", ".md"})
        if p.exists()
        else []
    )
    return len(files), files


def database_status(db_path: str) -> list[tuple[str, int]]:
    if not Path(db_path).exists():
        return []
    from sqlalchemy import create_engine, inspect, text

    engine = create_engine(f"sqlite:///{db_path}")
    inspector = inspect(engine)
    out = []
    with engine.connect() as conn:
        for t in inspector.get_table_names():
            n = conn.execute(text(f"SELECT COUNT(*) FROM {t}")).scalar()
            out.append((t, int(n)))
    return out
