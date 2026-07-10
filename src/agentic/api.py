"""Optional FastAPI service — webhook-style event triggering + a run endpoint.

    uvicorn agentic.api:app        # or: python -m agentic.cli serve

POST /run {"task": "..."} → RunResult JSON. Useful as an event/webhook trigger from
other systems.
"""

from __future__ import annotations

from .config import load_config
from .orchestrator import Orchestrator

try:
    from fastapi import FastAPI
    from pydantic import BaseModel
except ImportError as exc:  # pragma: no cover
    raise ImportError("Install fastapi + uvicorn for the API: pip install fastapi uvicorn") from exc

app = FastAPI(title="Agentic Pipeline API", version="0.1.0")
_orch: Orchestrator | None = None


def _get_orch() -> Orchestrator:
    global _orch
    if _orch is None:
        _orch = Orchestrator(load_config("configs/default.yaml"))
    return _orch


class RunRequest(BaseModel):
    task: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/run")
def run(req: RunRequest) -> dict:
    result = _get_orch().run(req.task)
    return result.model_dump()


def serve(
    host: str = "0.0.0.0", port: int = 8000, config_path: str | None = None
) -> None:  # pragma: no cover
    import uvicorn

    global _orch
    _orch = Orchestrator(load_config(config_path or "configs/default.yaml"))
    uvicorn.run(app, host=host, port=port)
