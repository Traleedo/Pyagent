"""Workflow checkpoint storage (M6.3): SQLite snapshots for pause/resume.

Same pattern as M4's CheckpointStore / M7's MemoryStore: one connection
created with ``check_same_thread=False`` (node execution happens on executor
worker threads), a lock serializing every access, idempotent ``set_up``.

One row per workflow id: the compiled spec + the live state + the completed
node set. The engine upserts after every node completion, so a crash loses at
most the nodes of the current level (same event-stream philosophy as M4).
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from pathlib import Path

from ..core.errors import WorkflowValidationError
from .schema import WorkflowSpec

logger = logging.getLogger(__name__)


class WorkflowState:
    """A loaded snapshot: everything needed to resume mid-workflow."""

    def __init__(self, spec: WorkflowSpec, outputs: dict, completed: set[str], status: str):
        self.spec = spec
        self.outputs = outputs
        self.completed = completed
        self.status = status


class WorkflowStore:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.is_setup = False
        self.lock = threading.Lock()

    def set_up(self) -> None:
        if self.is_setup:
            return
        with self.lock:
            self.conn.executescript(
                """
                PRAGMA journal_mode=WAL;
                PRAGMA busy_timeout=5000;
                CREATE TABLE IF NOT EXISTS workflow_runs (
                    workflow_id TEXT PRIMARY KEY,
                    name        TEXT NOT NULL,
                    spec_json   TEXT NOT NULL,
                    status      TEXT NOT NULL,
                    outputs     TEXT NOT NULL,
                    completed   TEXT NOT NULL,
                    updated_at  REAL NOT NULL
                );
                """
            )
            self.is_setup = True

    def save(
        self,
        spec: WorkflowSpec,
        outputs: dict,
        completed: set[str],
        status: str,
    ) -> None:
        """Upsert the snapshot. Called after every node completion (M4 point-②
        pattern: the durable truth advances one node at a time)."""
        import time

        with self.lock:
            self.conn.execute(
                "INSERT INTO workflow_runs(workflow_id, name, spec_json, status, outputs, "
                "completed, updated_at) VALUES(?,?,?,?,?,?,?) "
                "ON CONFLICT(workflow_id) DO UPDATE SET "
                "spec_json=excluded.spec_json, status=excluded.status, "
                "outputs=excluded.outputs, completed=excluded.completed, "
                "updated_at=excluded.updated_at",
                (
                    spec.id,
                    spec.name,
                    json.dumps(spec.to_dict(), ensure_ascii=False),
                    status,
                    json.dumps(outputs, ensure_ascii=False, default=str),
                    json.dumps(sorted(completed)),
                    time.time(),
                ),
            )
            self.conn.commit()

    def load(self, workflow_id: str) -> WorkflowState | None:
        row = self.conn.execute(
            "SELECT spec_json, status, outputs, completed FROM workflow_runs WHERE workflow_id=?",
            (workflow_id,),
        ).fetchone()
        if row is None:
            return None
        try:
            spec = WorkflowSpec.from_dict(json.loads(row[0]))
        except (KeyError, TypeError) as e:
            raise WorkflowValidationError(f"Stored workflow {workflow_id!r} is corrupt: {e}") from e
        return WorkflowState(
            spec=spec,
            outputs=json.loads(row[2]),
            completed=set(json.loads(row[3])),
            status=row[1],
        )

    def list_workflows(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT workflow_id, name, status, updated_at FROM workflow_runs ORDER BY updated_at DESC"
        ).fetchall()
        return [
            {"workflow_id": r[0], "name": r[1], "status": r[2], "updated_at": r[3]}
            for r in rows
        ]

    def close(self) -> None:
        with self.lock:
            self.conn.close()
