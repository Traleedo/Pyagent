"""Optional FastAPI service wrapper around the coding agent (M9.5).

Deliberately thin and optional — the runtime never depends on it. Install
with ``pip install pyagent[service]`` and run::

    uvicorn applications.coding_agent.service:create_app --factory --workspace PATH

Endpoints (all synchronous — one run per request, one agent per run):

- ``GET  /health``          — liveness + workspace echo
- ``POST /runs``            — start a run: ``{"task": "...", "max_steps": 40?}``
- ``GET  /runs``            — list persisted runs
- ``GET  /runs/{run_id}``   — one run's persisted state (404 if unknown)

API key/base/model come from the same ``PYAGENT_*`` environment variables
the CLI uses. This is a single-process learning service, not a production
job queue: requests run inline, concurrency is your deployment's problem.

NOTE: no ``from __future__ import annotations`` here. FastAPI resolves string
annotations against the MODULE globals; ``RunRequest`` is local to
``create_app``, so a lazy annotation made ``POST /runs`` read its body as a
required query parameter and answer 422 to every request.
"""

import os
import sqlite3
from pathlib import Path
from typing import Any


class ServiceDependencyError(ImportError):
    """Raised by ``create_app`` when FastAPI is not installed."""


def _build_agent(workspace: Path, max_steps: int):
    """Import lazily and assemble one coding agent (same wiring as the CLI)."""
    import sys

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from pyagent.memory import MemoryStore
    from pyagent.model.models import OpenAIModel
    from pyagent.state import CheckpointStore

    from .agent import build_coding_agent, default_condenser, embedder_from_env

    api_key = os.environ.get("PYAGENT_API_KEY")
    if not api_key:
        raise RuntimeError("Set PYAGENT_API_KEY before starting the service.")

    db_path = workspace / ".pyagent" / "checkpoints.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    store = CheckpointStore(sqlite3.connect(str(db_path), check_same_thread=False))
    store.set_up()
    embedder = embedder_from_env()
    memory_store = MemoryStore(MemoryStore.default_path(workspace), embedder=embedder)
    memory_store.set_up()
    model = OpenAIModel(
        model_id=os.environ.get("PYAGENT_MODEL_ID", "deepseek-chat"),
        api_base=os.environ.get("PYAGENT_API_BASE", "https://api.deepseek.com"),
        api_key=api_key,
    )
    agent = build_coding_agent(
        workspace,
        model,
        checkpoint_store=store,
        memory_store=memory_store,
        condenser=default_condenser(embedder, model=model),
        max_steps=max_steps,
        allow_shell=False,  # service default: shell stays off unless explicitly enabled
    )
    return agent, store


def create_app(workspace: str | Path = ".", max_steps: int = 40) -> Any:
    """Build the FastAPI application. Raises ``ServiceDependencyError`` when
    the ``service`` extra is not installed."""
    try:
        from fastapi import FastAPI, HTTPException
        from pydantic import BaseModel
    except ImportError as e:
        raise ServiceDependencyError(
            "The service wrapper requires FastAPI, which is not installed. "
            "Install it with: pip install pyagent[service]"
        ) from e

    workspace_path = Path(workspace).resolve()

    class RunRequest(BaseModel):
        task: str
        max_steps: int | None = None

    app = FastAPI(title="PyAgent Coding Agent Service", version="0.1.0")

    @app.get("/health")
    def health():
        return {"status": "ok", "workspace": str(workspace_path)}

    @app.post("/runs")
    def start_run(request: RunRequest):
        agent, store = _build_agent(workspace_path, request.max_steps or max_steps)
        try:
            output = agent.run(task=request.task)
            run_id = agent.current_run_id
            state = store.get(run_id) if run_id else None
            return {
                "run_id": run_id,
                "status": state.status.value if state else "unknown",
                "output": output,
            }
        finally:
            store.close()

    @app.get("/runs")
    def list_runs():
        import sys

        from pyagent.state import CheckpointStore

        db_path = workspace_path / ".pyagent" / "checkpoints.db"
        if not db_path.exists():
            return {"runs": []}
        store = CheckpointStore(sqlite3.connect(str(db_path), check_same_thread=False))
        store.set_up()
        try:
            return {"runs": store.list()}
        finally:
            store.close()

    @app.get("/runs/{run_id}")
    def get_run(run_id: str):
        import sys

        from pyagent.state import CheckpointStore

        db_path = workspace_path / ".pyagent" / "checkpoints.db"
        if not db_path.exists():
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        store = CheckpointStore(sqlite3.connect(str(db_path), check_same_thread=False))
        store.set_up()
        try:
            run = store.get(run_id)
            if run is None:
                raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
            return {
                "run_id": run.run_id,
                "session_id": run.session_id,
                "task": run.task,
                "status": run.status.value,
                "steps_number": run.steps_number,
                "token_usage": run.token_usage.dict() if run.token_usage else None,
            }
        finally:
            store.close()

    return app
