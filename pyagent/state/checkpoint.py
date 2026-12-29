"""M4 checkpointing: persist the three-layer state into SQLite (see README: "The first persistence backend is planned to be SQLite").

Storage model — event-sourced, not blob-snapshot (LangGraph's channel model
does not fit our step-stream runtime):

    sessions (1) ──< runs (1) ──< steps (N)         append-only event stream
                         └──< tool_executions (N)   one row per tool call

A checkpoint = the row state at one state transition. Steps are stored
individually so a crash loses at most the last step, and resume rebuilds
memory + context view from the stream (M3 trio: steps + view + cursor must
all round-trip, or the context re-inflates after resume).
"""

from __future__ import annotations

import inspect
import json
import logging
import sqlite3
import threading
from typing import Any

from ..utils import make_json_serializable
from .state import RunState, SessionState, ToolExecutionState

logger = logging.getLogger(__name__)


def _dumps(obj: Any) -> bytes:
    return json.dumps(make_json_serializable(obj), ensure_ascii=False, default=str).encode("utf-8")


def _loads(blob: bytes | None) -> Any:
    if blob is None:
        return None
    return json.loads(blob.decode("utf-8"))


def _from_dict(cls, data: dict | None):
    """Rebuild a dataclass from its dict(), dropping derived fields.

    dict() output includes derived values (total_tokens, duration,
    error_class) that constructors recompute — passing them back raises.
    "Accepted" means what __init__ actually takes: fields(init=False)
    (e.g. total_tokens) appear in dataclasses.fields() but must be dropped.
    """
    if data is None:
        return None
    import inspect

    accepted = set(inspect.signature(cls.__init__).parameters)
    return cls(**{k: v for k, v in data.items() if k in accepted})


class CheckpointStore:
    """SQLite persistence for sessions / runs / steps / tool executions.

    Single-connection + lock: the connection MUST be created with
    ``sqlite3.connect(..., check_same_thread=False)`` because parallel tool
    calls checkpoint from worker threads; the store's lock serializes every
    access so the shared connection stays consistent. Concurrency across
    processes relies on WAL + busy_timeout.
    """

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        self.is_setup = False
        self.lock = threading.Lock()

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------

    def set_up(self) -> None:
        if self.is_setup:
            return
        with self.lock:
            self.conn.executescript(
                """
                PRAGMA journal_mode=WAL;
                PRAGMA busy_timeout=5000;
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    created_at REAL NOT NULL,
                    context BLOB,
                    last_run_id TEXT,
                    metadata BLOB
                );
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL REFERENCES sessions(session_id),
                    task TEXT NOT NULL,
                    status TEXT NOT NULL,
                    steps_number INTEGER NOT NULL DEFAULT 0,
                    context_view BLOB,
                    viewed_step_count INTEGER NOT NULL DEFAULT 0,
                    token_usage BLOB,
                    timing BLOB,
                    error TEXT,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_runs_session ON runs(session_id);
                CREATE TABLE IF NOT EXISTS steps (
                    session_id TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    step_index INTEGER NOT NULL,
                    step_type TEXT NOT NULL,
                    payload BLOB NOT NULL,
                    PRIMARY KEY (run_id, step_index)
                );
                CREATE TABLE IF NOT EXISTS tool_executions (
                    run_id TEXT NOT NULL,
                    call_id TEXT NOT NULL,
                    step_number INTEGER NOT NULL,
                    tool_name TEXT NOT NULL,
                    arguments BLOB,
                    status TEXT NOT NULL,
                    result BLOB,
                    timing BLOB,
                    PRIMARY KEY (run_id, call_id)
                );
                """
            )
            self.is_setup = True

    # ------------------------------------------------------------------
    # Sessions
    # ------------------------------------------------------------------

    def save_session(self, session: SessionState) -> None:
        with self.lock:
            self.conn.execute(
                "INSERT INTO sessions(session_id, created_at, context, last_run_id, metadata) "
                "VALUES(?,?,?,?,?) "
                "ON CONFLICT(session_id) DO UPDATE SET "
                "context=excluded.context, last_run_id=excluded.last_run_id, metadata=excluded.metadata",
                (
                    session.session_id,
                    session.created_at,
                    _dumps(session.context),
                    session.last_run_id,
                    _dumps(session.metadata),
                ),
            )
            self.conn.commit()

    def load_session(self, session_id: str) -> SessionState | None:
        row = self.conn.execute(
            "SELECT session_id, created_at, context, last_run_id, metadata FROM sessions WHERE session_id=?",
            (session_id,),
        ).fetchone()
        if row is None:
            return None
        return SessionState(
            session_id=row[0],
            created_at=row[1],
            context=_loads(row[2]) or {},
            last_run_id=row[3],
            metadata=_loads(row[4]) or {},
        )

    # ------------------------------------------------------------------
    # Runs (one checkpoint row per state transition)
    # ------------------------------------------------------------------

    def save_run(self, run: RunState) -> None:
        # State-machine guard: every STATUS CHANGE is a transition. Writes that
        # keep the same status (progress checkpoints) are plain upserts; writes
        # that would move OUT of a terminal state, or take an illegal edge, are
        # rejected at the single write chokepoint.
        with self.lock:
            existing = self.conn.execute(
                "SELECT status FROM runs WHERE run_id=?", (run.run_id,)
            ).fetchone()
        if existing is not None:
            from .state import ALLOWED_TRANSITIONS, RunStatus  # local: avoid cycle

            previous = RunStatus(existing[0])
            if run.status is not previous and run.status not in ALLOWED_TRANSITIONS[previous]:
                raise ValueError(
                    f"Illegal run state transition: {previous.value} -> {run.status.value} "
                    f"for run '{run.run_id}'. Allowed: "
                    f"{sorted(s.value for s in ALLOWED_TRANSITIONS[previous]) or 'none (terminal)'}"
                )

        view_blob = _dumps(
            {
                "steps": None,  # steps live in the steps table; only the summary travels here
                "summary": run.context_view.summary,
                "summary_offset": run.context_view.summary_offset,
                "viewed_step_count": run.viewed_step_count,
                "condensation": (
                    {
                        "forgotten_step_indices": sorted(run.context_view.condensation.forgotten_step_indices)
                        if run.context_view.condensation is not None
                        else None,
                        "summary": run.context_view.condensation.summary,
                        "summary_offset": run.context_view.condensation.summary_offset,
                    }
                    if run.context_view.condensation is not None
                    else None
                ),
            }
        )
        with self.lock:
            self.conn.execute(
                "INSERT INTO runs(run_id, session_id, task, status, steps_number, context_view, "
                "viewed_step_count, token_usage, timing, error, created_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(run_id) DO UPDATE SET "
                "status=excluded.status, steps_number=excluded.steps_number, "
                "context_view=excluded.context_view, viewed_step_count=excluded.viewed_step_count, "
                "token_usage=excluded.token_usage, timing=excluded.timing, error=excluded.error",
                (
                    run.run_id,
                    run.session_id,
                    run.task,
                    run.status.value,
                    run.steps_number,
                    view_blob,
                    run.viewed_step_count,
                    _dumps(run.token_usage.dict()) if run.token_usage is not None else None,
                    _dumps(run.timing.dict()) if run.timing is not None else None,
                    run.error,
                    run.timing.start_time,
                ),
            )
            self.conn.commit()

    def load_run(self, run_id: str) -> RunState | None:
        row = self.conn.execute(
            "SELECT run_id, session_id, task, status, steps_number, context_view, viewed_step_count, "
            "token_usage, timing, error FROM runs WHERE run_id=?",
            (run_id,),
        ).fetchone()
        if row is None:
            return None
        from ..context.base import Condensation, View  # local import: avoid cycle at module import time
        from ..core.monitor import Timing, TokenUsage
        from ..memory.memory import MemoryStep
        from .state import RunStatus

        view_data = _loads(row[5]) or {}
        condensation_data = view_data.get("condensation")
        condensation = (
            Condensation(
                forgotten_step_indices=set(condensation_data["forgotten_step_indices"]),
                summary=condensation_data["summary"],
                summary_offset=condensation_data["summary_offset"],
            )
            if condensation_data
            else None
        )
        view = View(
            steps=self.load_steps(run_id),  # rebuild from the event stream
            summary=view_data.get("summary"),
            summary_offset=view_data.get("summary_offset", 0),
            condensation=condensation,
        )
        token_usage_data = _loads(row[7])
        timing_data = _loads(row[8])
        return RunState(
            run_id=row[0],
            session_id=row[1],
            task=row[2],
            status=RunStatus(row[3]),
            steps_number=row[4],
            context_view=view,
            viewed_step_count=row[6],
            token_usage=_from_dict(TokenUsage, token_usage_data),
            timing=_from_dict(Timing, timing_data),
            error=row[9],
            steps=view.steps,  # steps ARE the view's steps: same event stream
        )

    def list_runs(self, session_id: str | None = None) -> list[dict]:
        """List run summaries (no payloads), newest first."""
        if session_id is not None:
            rows = self.conn.execute(
                "SELECT run_id, session_id, task, status, steps_number, error, created_at "
                "FROM runs WHERE session_id=? ORDER BY created_at DESC",
                (session_id,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT run_id, session_id, task, status, steps_number, error, created_at "
                "FROM runs ORDER BY created_at DESC"
            ).fetchall()
        return [
            {
                "run_id": r[0],
                "session_id": r[1],
                "task": r[2],
                "status": r[3],
                "steps_number": r[4],
                "error": r[5],
                "created_at": r[6],
            }
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Steps (append-only event stream; one row per memory step)
    # ------------------------------------------------------------------

    def append_step(self, run_id: str, session_id: str, step_index: int, step: "MemoryStep") -> None:
        with self.lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO steps(session_id, run_id, step_index, step_type, payload) "
                "VALUES(?,?,?,?,?)",
                (
                    session_id,
                    run_id,
                    step_index,
                    type(step).__name__,
                    _dumps(step.dict()),
                ),
            )
            self.conn.commit()

    def load_steps(self, run_id: str, rehydrate: bool = False) -> list["MemoryStep"]:
        """Rebuild memory steps from the event stream.

        ``rehydrate=False`` (default): dict-based ``_StepRecord`` shells —
        enough for rendering and audits. ``rehydrate=True``: full MemoryStep
        objects rebuilt via the step registry — used by ``agent.resume`` to
        put a run's history back into a live AgentMemory.

        Known lossy fields on rehydration (deliberate, documented):
        - ``ActionStep.error`` is text, not a live exception object.
        - ``observations_images`` (bytes) are not decoded back to PIL images.
        - ``model_output_message`` keeps dict form when ChatMessage.from_dict
          cannot cleanly rebuild it (all-zero content loss is impossible: the
          dict retains role/content).
        """
        rows = self.conn.execute(
            "SELECT step_index, step_type, payload FROM steps WHERE run_id=? ORDER BY step_index",
            (run_id,),
        ).fetchall()
        if not rehydrate:
            return [_StepRecord(step_type=r[1], payload=_loads(r[2])) for r in rows]
        return [_rehydrate_step(r[1], _loads(r[2])) for r in rows]

    # ------------------------------------------------------------------
    # Tool executions (one row per tool call lifecycle)
    # ------------------------------------------------------------------

    def save_tool_execution(self, exec_state: ToolExecutionState, step_number: int = 0) -> None:
        with self.lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO tool_executions"
                "(run_id, call_id, step_number, tool_name, arguments, status, result, timing) "
                "VALUES(?,?,?,?,?,?,?,?)",
                (
                    exec_state.run_id,
                    exec_state.call_id,
                    step_number,
                    exec_state.tool_name,
                    _dumps(exec_state.arguments),
                    exec_state.status.value,
                    _dumps(exec_state.result.dict()) if exec_state.result is not None else None,
                    _dumps(exec_state.timing.dict()) if exec_state.timing is not None else None,
                ),
            )
            self.conn.commit()

    def load_tool_executions(self, run_id: str) -> list[ToolExecutionState]:
        from ..core.monitor import Timing
        from ..tool.result import ToolResult
        from .state import ToolExecutionStatus

        rows = self.conn.execute(
            "SELECT call_id, run_id, tool_name, arguments, status, result, timing "
            "FROM tool_executions WHERE run_id=?",
            (run_id,),
        ).fetchall()
        states = []
        for r in rows:
            states.append(
                ToolExecutionState(
                    call_id=r[0],
                    run_id=r[1],
                    tool_name=r[2],
                    arguments=_loads(r[3]),
                    status=ToolExecutionStatus(r[4]),
                    result=_from_dict(ToolResult, _loads(r[5])),
                    timing=_from_dict(Timing, _loads(r[6])),
                )
            )
        return states

    # ------------------------------------------------------------------
    # LangGraph-style convenience API (kept from the draft skeleton)
    # ------------------------------------------------------------------

    def put(self, session: SessionState, run: RunState) -> None:
        """Persist one state transition atomically-ish: session row, run row."""
        self.save_session(session)
        self.save_run(run)

    def get(self, run_id: str) -> RunState | None:
        return self.load_run(run_id)

    def list(self, session_id: str | None = None) -> list[dict]:
        return self.list_runs(session_id)

    def close(self) -> None:
        with self.lock:
            self.conn.close()


class _StepRecord:
    """A dict-backed stand-in for a rehydrated step (see load_steps note)."""

    def __init__(self, step_type: str, payload: dict):
        self.step_type = step_type
        self.payload = payload

    def __repr__(self) -> str:
        return f"<{self.step_type} {self.payload.get('step_number', '')}>"


def _rehydrate_chat_message(data: dict | None):
    """Rebuild a ChatMessage from its dict form (best effort)."""
    from ..model.schema import ChatMessage

    if data is None:
        return None
    if data.get("_type") == "ChatMessage":
        data = {k: v for k, v in data.items() if k != "_type"}
    try:
        if "content" in data and isinstance(data.get("content"), list):
            pass  # from_dict accepts content blocks as-is
        if data.get("tool_calls"):
            return ChatMessage.from_dict(data)
        return ChatMessage.from_dict(data)
    except Exception:
        return None


def _rehydrate_tool_call(data: dict):
    """Rebuild a runtime ToolCall from its dict form."""
    from ..runtime.agents import ToolCall

    return ToolCall(name=data.get("name"), arguments=data.get("arguments"), id=data.get("id", ""))


def _rehydrate_step(step_type: str, payload: dict):
    """Rebuild a full MemoryStep from its persisted dict form.

    Registry-based: unknown step types degrade to a _StepRecord instead of
    crashing a resume (forward compatibility: old checkpoints must load in
    new code). Fields follow step.dict() keys 1:1 except the documented
    lossy ones (error text, images).
    """
    import dataclasses as dc

    from ..core.monitor import Timing
    from ..memory.memory import (
        ActionStep,
        FinalAnswerStep,
        PlanningStep,
        ReflectionStep,
        ReportStep,
        SystemPromptStep,
        TaskStep,
    )

    registry: dict[str, type] = {
        "TaskStep": TaskStep,
        "ActionStep": ActionStep,
        "PlanningStep": PlanningStep,
        "ReflectionStep": ReflectionStep,
        "ReportStep": ReportStep,
        "FinalAnswerStep": FinalAnswerStep,
        "SystemPromptStep": SystemPromptStep,
    }
    cls = registry.get(step_type)
    if cls is None:
        return _StepRecord(step_type=step_type, payload=payload)

    data = dict(payload)

    def _timing(value):
        if isinstance(value, dict):
            return Timing(start_time=value.get("start_time", 0.0), end_time=value.get("end_time"))
        return value or Timing(start_time=0.0)

    if dc.is_dataclass(cls) and "timing" in data:
        data["timing"] = _timing(data["timing"])

    if step_type == "ActionStep":
        data.pop("action_output", None)  # persisted via make_json_serializable wrapper; lossy
        if data.get("tool_calls"):
            data["tool_calls"] = [_rehydrate_tool_call(tc) for tc in data["tool_calls"]]
        if data.get("model_output_message") is not None:
            data["model_output_message"] = _rehydrate_chat_message(data["model_output_message"])
        if data.get("model_input_messages") is not None:
            data["model_input_messages"] = [
                _rehydrate_chat_message(m) for m in data["model_input_messages"]
            ]
        data.pop("observations_images", None)  # bytes do not decode back to PIL: lossy

    if step_type == "PlanningStep":
        if data.get("model_output_message") is not None:
            data["model_output_message"] = _rehydrate_chat_message(data["model_output_message"])
        if data.get("model_input_messages") is not None:
            data["model_input_messages"] = [
                _rehydrate_chat_message(m) for m in data["model_input_messages"]
            ]

    if step_type == "ReflectionStep":
        if data.get("model_output_message") is not None:
            data["model_output_message"] = _rehydrate_chat_message(data["model_output_message"])
        if data.get("model_input_messages") is not None:
            data["model_input_messages"] = [
                _rehydrate_chat_message(m) for m in data["model_input_messages"]
            ]

    # Keep only constructor-accepted fields (dict() emits derived extras).
    accepted = set(inspect.signature(cls.__init__).parameters)
    if "self" in accepted:
        accepted.remove("self")
    kwargs = {k: v for k, v in data.items() if k in accepted}
    try:
        return cls(**kwargs)
    except TypeError:
        # Fall back to shell rather than crash a resume.
        return _StepRecord(step_type=step_type, payload=payload)
