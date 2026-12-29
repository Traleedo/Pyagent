"""Workspace metadata store: one SQLite database for every workbench entity.

Tables map 1:1 to the data model in docs/workspace/ARCHITECTURE.md §3:

    workspaces 1─<N sessions 1─<N messages
    workspaces 1─<N agents            (tool binding by name list)
    workspaces 1─<N plugins 1─N tools (via tools_json snapshot)
    workspaces 1─<N workflow_definitions 1─<N workflow_instances 1─<N workflow_executions
    workflow_executions 1─<N execution_events   (replayable, seq per execution)

Design rules:
- Rows come back as JSON-ready dicts (``*_json`` columns decoded).
- Workflow instances FREEZE a definition snapshot at creation time; editing a
  definition never mutates existing instances or their executions.
- Every access is serialized by an RLock (same convention as the framework's
  CheckpointStore), so service threads can call in from anywhere.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from typing import Any

from .db import connect_db, prepare_conn


def _now() -> float:
    return time.time()


def _uid() -> str:
    return uuid.uuid4().hex


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


def _loads(text: str | None, default: Any) -> Any:
    if text is None or text == "":
        return default
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return default


class WorkspaceStore:
    """All workbench metadata. One row per entity, dict-shaped at the edge."""

    def __init__(self, db_path, conn: sqlite3.Connection | None = None):
        self.db_path = db_path
        self.conn = conn if conn is not None else connect_db(db_path)
        prepare_conn(self.conn)
        self.is_setup = False
        self.lock = threading.RLock()

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------

    def set_up(self) -> None:
        if self.is_setup:
            return
        with self.lock:
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS workspaces (
                    workspace_id TEXT PRIMARY KEY,
                    name         TEXT NOT NULL,
                    root_path    TEXT NOT NULL,
                    settings_json TEXT NOT NULL DEFAULT '{}',
                    created_at   REAL NOT NULL,
                    updated_at   REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS agents (
                    agent_id     TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
                    name         TEXT NOT NULL,
                    description  TEXT NOT NULL DEFAULT '',
                    instructions TEXT NOT NULL DEFAULT '',
                    model_id     TEXT,
                    max_steps    INTEGER NOT NULL DEFAULT 40,
                    tool_names_json TEXT NOT NULL DEFAULT '[]',
                    worker_ids_json TEXT NOT NULL DEFAULT '[]',
                    enable_file_tools INTEGER NOT NULL DEFAULT 1,
                    enable_shell      INTEGER NOT NULL DEFAULT 1,
                    enable_memory     INTEGER NOT NULL DEFAULT 0,
                    enable_python     INTEGER NOT NULL DEFAULT 1,
                    enable_web        INTEGER NOT NULL DEFAULT 1,
                    enable_tasks      INTEGER NOT NULL DEFAULT 1,
                    enable_subagents  INTEGER NOT NULL DEFAULT 1,
                    planning_interval INTEGER NOT NULL DEFAULT 4,
                    config_json   TEXT NOT NULL DEFAULT '{}',
                    created_at   REAL NOT NULL,
                    updated_at   REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_agents_workspace ON agents(workspace_id);
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id   TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
                    agent_id     TEXT,
                    title        TEXT NOT NULL DEFAULT '新会话',
                    status       TEXT NOT NULL DEFAULT 'active',   -- active | archived
                    created_at   REAL NOT NULL,
                    updated_at   REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_sessions_workspace ON sessions(workspace_id);
                CREATE TABLE IF NOT EXISTS messages (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id    TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                    seq           INTEGER NOT NULL,
                    role          TEXT NOT NULL,          -- user | assistant | tool | system
                    content       TEXT,
                    tool_calls_json TEXT,
                    tool_call_id  TEXT,
                    run_id        TEXT,
                    status        TEXT NOT NULL DEFAULT 'done', -- streaming|done|error|interrupted
                    token_usage_json TEXT,
                    timing_json   TEXT,
                    error_text    TEXT,
                    created_at    REAL NOT NULL,
                    UNIQUE(session_id, seq)
                );
                CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id);
                CREATE TABLE IF NOT EXISTS plugins (
                    plugin_id    TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
                    kind         TEXT NOT NULL,             -- builtin | mcp
                    name         TEXT NOT NULL,
                    description  TEXT NOT NULL DEFAULT '',
                    config_json  TEXT NOT NULL DEFAULT '{}',
                    enabled      INTEGER NOT NULL DEFAULT 1,
                    status       TEXT NOT NULL DEFAULT 'disconnected',
                    error_text   TEXT,
                    tools_json   TEXT NOT NULL DEFAULT '[]', -- discovered tool descriptors
                    created_at   REAL NOT NULL,
                    updated_at   REAL NOT NULL,
                    UNIQUE(workspace_id, kind, name)
                );
                CREATE TABLE IF NOT EXISTS tool_logs (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    workspace_id  TEXT NOT NULL,
                    session_id    TEXT,
                    execution_id  TEXT,
                    tool_name     TEXT NOT NULL,
                    arguments_json TEXT NOT NULL DEFAULT '{}',
                    status        TEXT NOT NULL,            -- success|failed|denied|timeout
                    duration_ms   REAL,
                    error_text    TEXT,
                    created_at    REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_tool_logs_workspace ON tool_logs(workspace_id);
                CREATE TABLE IF NOT EXISTS workflow_definitions (
                    definition_id TEXT PRIMARY KEY,
                    workspace_id  TEXT NOT NULL REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
                    name          TEXT NOT NULL,
                    description   TEXT NOT NULL DEFAULT '',
                    graph_json    TEXT NOT NULL DEFAULT '{}',
                    variables_json TEXT NOT NULL DEFAULT '[]', -- input parameter schema
                    version       INTEGER NOT NULL DEFAULT 1,
                    created_at    REAL NOT NULL,
                    updated_at    REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_defs_workspace ON workflow_definitions(workspace_id);
                CREATE TABLE IF NOT EXISTS workflow_instances (
                    instance_id   TEXT PRIMARY KEY,
                    definition_id TEXT,
                    workspace_id  TEXT NOT NULL REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
                    name          TEXT NOT NULL,
                    definition_snapshot_json TEXT NOT NULL,   -- FROZEN at creation
                    params_json   TEXT NOT NULL DEFAULT '{}',
                    status        TEXT NOT NULL DEFAULT 'created',
                    created_at    REAL NOT NULL,
                    updated_at    REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_instances_definition ON workflow_instances(definition_id);
                CREATE TABLE IF NOT EXISTS workflow_executions (
                    execution_id  TEXT PRIMARY KEY,
                    instance_id   TEXT NOT NULL REFERENCES workflow_instances(instance_id) ON DELETE CASCADE,
                    workspace_id  TEXT NOT NULL,
                    status        TEXT NOT NULL DEFAULT 'queued',
                    inputs_json   TEXT NOT NULL DEFAULT '{}',
                    outputs_json  TEXT NOT NULL DEFAULT '{}',
                    node_states_json TEXT NOT NULL DEFAULT '{}',
                    error_text    TEXT,
                    timing_json   TEXT NOT NULL DEFAULT '{}',
                    created_at    REAL NOT NULL,
                    updated_at    REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_exec_instance ON workflow_executions(instance_id);
                CREATE TABLE IF NOT EXISTS execution_events (
                    id           INTEGER PRIMARY KEY AUTOINCREMENT,
                    execution_id TEXT NOT NULL REFERENCES workflow_executions(execution_id) ON DELETE CASCADE,
                    seq          INTEGER NOT NULL,
                    event        TEXT NOT NULL,
                    data_json    TEXT NOT NULL DEFAULT '{}',
                    created_at   REAL NOT NULL,
                    UNIQUE(execution_id, seq)
                );
                CREATE TABLE IF NOT EXISTS app_settings (
                    key        TEXT PRIMARY KEY,
                    value_json TEXT,
                    updated_at REAL NOT NULL
                );
                """
            )
            self.conn.commit()
            self._migrate()
            self.is_setup = True

    #: Columns added after the initial schema: added to existing databases
    #: with their DEFAULT so old rows keep their previous behavior (new tool
    #: families off; subagent delegation on).
    _MIGRATION_COLUMNS: list[tuple[str, str, str]] = [
        ("agents", "enable_python", "INTEGER NOT NULL DEFAULT 0"),
        ("agents", "enable_web", "INTEGER NOT NULL DEFAULT 0"),
        ("agents", "enable_tasks", "INTEGER NOT NULL DEFAULT 0"),
        ("agents", "enable_subagents", "INTEGER NOT NULL DEFAULT 1"),
        ("agents", "planning_interval", "INTEGER NOT NULL DEFAULT 0"),
    ]

    def _migrate(self) -> None:
        for table, column, decl in self._MIGRATION_COLUMNS:
            existing = {r["name"] for r in self.conn.execute(f"PRAGMA table_info({table})")}
            if column not in existing:
                self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")
        self._migrate_agent_full_defaults()
        self.conn.commit()

    #: M10.2 "product-grade by default": upgrade EVERY existing agent row to
    #: the full capability set (file tools / python / web / tasks / subagents,
    #: planning every 4 steps). One-shot, guarded by app_settings so a user's
    #: LATER manual opt-outs are never overwritten by a restart.
    _FULL_DEFAULTS_KEY = "agent_full_defaults_v1"

    def _migrate_agent_full_defaults(self) -> None:
        done = self.conn.execute(
            "SELECT value_json FROM app_settings WHERE key=?", (self._FULL_DEFAULTS_KEY,)
        ).fetchone()
        if done is None:
            self.conn.execute(
                """
                UPDATE agents SET
                    enable_file_tools = 1,
                    enable_python     = 1,
                    enable_web        = 1,
                    enable_tasks      = 1,
                    enable_subagents  = 1,
                    planning_interval = CASE WHEN planning_interval = 0 THEN 4 ELSE planning_interval END
                """
            )
            self.conn.execute(
                "INSERT INTO app_settings(key, value_json, updated_at) VALUES(?,?,?)",
                (self._FULL_DEFAULTS_KEY, '{"upgraded": "full capability defaults"}', _now()),
            )
        # v2: shell was missed by v1 (its 0s looked like deliberate opt-outs,
        # but they were artifacts of the old seed/preset defaults — the user's
        # FastAPI run hit exactly this: every shell call denied at ~20ms).
        shell_done = self.conn.execute(
            "SELECT value_json FROM app_settings WHERE key='agent_shell_enable_v2'"
        ).fetchone()
        if shell_done is None:
            self.conn.execute("UPDATE agents SET enable_shell = 1")
            self.conn.execute(
                "INSERT INTO app_settings(key, value_json, updated_at) VALUES(?,?,?)",
                ("agent_shell_enable_v2", '{"upgraded": "enable_shell=1 for all agents"}', _now()),
            )

    def close(self) -> None:
        with self.lock:
            self.conn.close()

    # ------------------------------------------------------------------
    # generic helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _rows(cursor) -> list[dict]:
        return [dict(row) for row in cursor.fetchall()]

    @staticmethod
    def _row(cursor) -> dict | None:
        row = cursor.fetchone()
        return dict(row) if row is not None else None

    #: Fields whose JSON column decodes to a LIST (everything else → dict).
    _LIST_FIELDS = frozenset({"variables", "tools", "tool_names", "worker_ids", "tool_calls"})

    def _decode(self, row: dict | None, json_fields: tuple[str, ...]) -> dict | None:
        if row is None:
            return None
        for field_name in json_fields:
            key = f"{field_name}_json"
            if key in row:
                row[field_name] = _loads(
                    row[key], [] if field_name in self._LIST_FIELDS else {}
                )
                del row[key]
        return row

    # ------------------------------------------------------------------
    # workspaces
    # ------------------------------------------------------------------

    def create_workspace(self, name: str, root_path: str, settings: dict | None = None) -> dict:
        now = _now()
        workspace_id = _uid()
        with self.lock:
            self.conn.execute(
                "INSERT INTO workspaces(workspace_id, name, root_path, settings_json, created_at, updated_at)"
                " VALUES(?,?,?,?,?,?)",
                (workspace_id, name, str(root_path), _dumps(settings or {}), now, now),
            )
            self.conn.commit()
        return self.get_workspace(workspace_id)  # type: ignore[return-value]

    def list_workspaces(self) -> list[dict]:
        with self.lock:
            rows = self._rows(
                self.conn.execute("SELECT * FROM workspaces ORDER BY created_at ASC")
            )
        return [self._decode(r, ("settings",)) for r in rows]  # type: ignore[misc]

    def get_workspace(self, workspace_id: str) -> dict | None:
        with self.lock:
            row = self._row(
                self.conn.execute("SELECT * FROM workspaces WHERE workspace_id=?", (workspace_id,))
            )
        return self._decode(row, ("settings",))

    def update_workspace(
        self, workspace_id: str, name: str | None = None, root_path: str | None = None,
        settings: dict | None = None,
    ) -> dict | None:
        with self.lock:
            current = self._row(
                self.conn.execute("SELECT * FROM workspaces WHERE workspace_id=?", (workspace_id,))
            )
            if current is None:
                return None
            self.conn.execute(
                "UPDATE workspaces SET name=?, root_path=?, settings_json=?, updated_at=?"
                " WHERE workspace_id=?",
                (
                    name if name is not None else current["name"],
                    str(root_path) if root_path is not None else current["root_path"],
                    _dumps(settings) if settings is not None else current["settings_json"],
                    _now(),
                    workspace_id,
                ),
            )
            self.conn.commit()
        return self.get_workspace(workspace_id)

    def delete_workspace(self, workspace_id: str) -> bool:
        with self.lock:
            cur = self.conn.execute("DELETE FROM workspaces WHERE workspace_id=?", (workspace_id,))
            self.conn.commit()
        return cur.rowcount > 0

    # ------------------------------------------------------------------
    # agents
    # ------------------------------------------------------------------

    _AGENT_JSON_FIELDS = ("tool_names", "worker_ids", "config")

    def create_agent(
        self,
        workspace_id: str,
        name: str,
        description: str = "",
        instructions: str = "",
        model_id: str | None = None,
        max_steps: int = 40,
        tool_names: list[str] | None = None,
        worker_ids: list[str] | None = None,
        enable_file_tools: bool = True,
        enable_shell: bool = True,
        enable_memory: bool = False,
        enable_python: bool = True,
        enable_web: bool = True,
        enable_tasks: bool = True,
        enable_subagents: bool = True,
        planning_interval: int = 4,
        config: dict | None = None,
    ) -> dict:
        now = _now()
        agent_id = _uid()
        with self.lock:
            self.conn.execute(
                "INSERT INTO agents(agent_id, workspace_id, name, description, instructions,"
                " model_id, max_steps, tool_names_json, worker_ids_json, enable_file_tools,"
                " enable_shell, enable_memory, enable_python, enable_web, enable_tasks,"
                " enable_subagents, planning_interval, config_json, created_at, updated_at)"
                " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    agent_id, workspace_id, name, description, instructions, model_id,
                    int(max_steps), _dumps(tool_names or []), _dumps(worker_ids or []),
                    int(enable_file_tools), int(enable_shell), int(enable_memory),
                    int(enable_python), int(enable_web), int(enable_tasks),
                    int(enable_subagents), int(planning_interval),
                    _dumps(config or {}), now, now,
                ),
            )
            self.conn.commit()
        return self.get_agent(agent_id)  # type: ignore[return-value]

    def list_agents(self, workspace_id: str) -> list[dict]:
        with self.lock:
            rows = self._rows(
                self.conn.execute(
                    "SELECT * FROM agents WHERE workspace_id=? ORDER BY created_at ASC",
                    (workspace_id,),
                )
            )
        return [self._decode(r, self._AGENT_JSON_FIELDS) for r in rows]  # type: ignore[misc]

    def get_agent(self, agent_id: str) -> dict | None:
        with self.lock:
            row = self._row(self.conn.execute("SELECT * FROM agents WHERE agent_id=?", (agent_id,)))
        return self._decode(row, self._AGENT_JSON_FIELDS)

    def update_agent(self, agent_id: str, **fields) -> dict | None:
        column_map = {
            "name": "name", "description": "description", "instructions": "instructions",
            "model_id": "model_id", "max_steps": "max_steps",
            "tool_names": "tool_names_json", "worker_ids": "worker_ids_json",
            "enable_file_tools": "enable_file_tools", "enable_shell": "enable_shell",
            "enable_memory": "enable_memory", "enable_python": "enable_python",
            "enable_web": "enable_web", "enable_tasks": "enable_tasks",
            "enable_subagents": "enable_subagents", "config": "config_json",
            "planning_interval": "planning_interval",
        }
        _BOOL_FIELDS = (
            "enable_file_tools", "enable_shell", "enable_memory", "enable_python",
            "enable_web", "enable_tasks", "enable_subagents",
        )
        with self.lock:
            current = self._row(self.conn.execute("SELECT * FROM agents WHERE agent_id=?", (agent_id,)))
            if current is None:
                return None
            updates, params = [], []
            for key, column in column_map.items():
                if key not in fields:
                    continue
                value = fields[key]
                if key in self._AGENT_JSON_FIELDS:
                    value = _dumps(value)
                elif key in (*_BOOL_FIELDS, "max_steps", "planning_interval"):
                    value = int(value)
                updates.append(f"{column}=?")
                params.append(value)
            if not updates:
                return self.get_agent(agent_id)
            updates.append("updated_at=?")
            params.extend([_now(), agent_id])
            self.conn.execute(f"UPDATE agents SET {', '.join(updates)} WHERE agent_id=?", params)
            self.conn.commit()
        return self.get_agent(agent_id)

    def delete_agent(self, agent_id: str) -> bool:
        with self.lock:
            cur = self.conn.execute("DELETE FROM agents WHERE agent_id=?", (agent_id,))
            self.conn.commit()
        return cur.rowcount > 0

    # ------------------------------------------------------------------
    # sessions
    # ------------------------------------------------------------------

    def create_session(self, workspace_id: str, agent_id: str | None = None, title: str | None = None) -> dict:
        now = _now()
        session_id = _uid()
        with self.lock:
            self.conn.execute(
                "INSERT INTO sessions(session_id, workspace_id, agent_id, title, status, created_at, updated_at)"
                " VALUES(?,?,?,?,?,?,?)",
                (session_id, workspace_id, agent_id, title or "新会话", "active", now, now),
            )
            self.conn.commit()
        return self.get_session(session_id)  # type: ignore[return-value]

    def list_sessions(self, workspace_id: str, include_archived: bool = False) -> list[dict]:
        sql = "SELECT * FROM sessions WHERE workspace_id=?"
        if not include_archived:
            sql += " AND status='active'"
        sql += " ORDER BY updated_at DESC"
        with self.lock:
            return self._rows(self.conn.execute(sql, (workspace_id,)))

    def get_session(self, session_id: str) -> dict | None:
        with self.lock:
            return self._row(self.conn.execute("SELECT * FROM sessions WHERE session_id=?", (session_id,)))

    def update_session(
        self, session_id: str, title: str | None = None, agent_id: str | None = None,
        status: str | None = None, touch: bool = True,
    ) -> dict | None:
        with self.lock:
            current = self._row(self.conn.execute("SELECT * FROM sessions WHERE session_id=?", (session_id,)))
            if current is None:
                return None
            self.conn.execute(
                "UPDATE sessions SET title=?, agent_id=?, status=?, updated_at=? WHERE session_id=?",
                (
                    title if title is not None else current["title"],
                    agent_id if agent_id is not None else current["agent_id"],
                    status if status is not None else current["status"],
                    _now() if touch else current["updated_at"],
                    session_id,
                ),
            )
            self.conn.commit()
        return self.get_session(session_id)

    def delete_session(self, session_id: str) -> bool:
        with self.lock:
            cur = self.conn.execute("DELETE FROM sessions WHERE session_id=?", (session_id,))
            self.conn.commit()
        return cur.rowcount > 0

    # ------------------------------------------------------------------
    # messages
    # ------------------------------------------------------------------

    _MESSAGE_JSON_FIELDS = ("tool_calls", "token_usage", "timing")

    def append_message(
        self,
        session_id: str,
        role: str,
        content: str | None = None,
        *,
        tool_calls: list | dict | None = None,
        tool_call_id: str | None = None,
        run_id: str | None = None,
        status: str = "done",
        token_usage: dict | None = None,
        timing: dict | None = None,
        error_text: str | None = None,
    ) -> dict:
        with self.lock:
            row = self._row(
                self.conn.execute(
                    "SELECT COALESCE(MAX(seq), 0) AS max_seq FROM messages WHERE session_id=?",
                    (session_id,),
                )
            )
            seq = (row["max_seq"] if row else 0) + 1
            self.conn.execute(
                "INSERT INTO messages(session_id, seq, role, content, tool_calls_json, tool_call_id,"
                " run_id, status, token_usage_json, timing_json, error_text, created_at)"
                " VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    session_id, seq, role, content, _dumps(tool_calls) if tool_calls else None,
                    tool_call_id, run_id, status, _dumps(token_usage) if token_usage else None,
                    _dumps(timing) if timing else None, error_text, _now(),
                ),
            )
            self.conn.commit()
            return self.get_message(session_id, seq)  # type: ignore[return-value]

    def get_message(self, session_id: str, seq: int) -> dict | None:
        with self.lock:
            row = self._row(
                self.conn.execute(
                    "SELECT * FROM messages WHERE session_id=? AND seq=?", (session_id, seq)
                )
            )
        return self._decode(row, self._MESSAGE_JSON_FIELDS)

    def list_messages(self, session_id: str, after_seq: int = 0) -> list[dict]:
        with self.lock:
            rows = self._rows(
                self.conn.execute(
                    "SELECT * FROM messages WHERE session_id=? AND seq>? ORDER BY seq ASC",
                    (session_id, after_seq),
                )
            )
        return [self._decode(r, self._MESSAGE_JSON_FIELDS) for r in rows]  # type: ignore[misc]

    def update_message(self, session_id: str, seq: int, **fields) -> dict | None:
        allowed = {
            "content": "content", "status": "status", "error_text": "error_text",
            "tool_calls": "tool_calls_json", "token_usage": "token_usage_json",
            "timing": "timing_json", "run_id": "run_id",
        }
        with self.lock:
            updates, params = [], []
            for key, column in allowed.items():
                if key not in fields:
                    continue
                value = fields[key]
                if key in ("tool_calls", "token_usage", "timing"):
                    value = _dumps(value) if value is not None else None
                updates.append(f"{column}=?")
                params.append(value)
            if not updates:
                return self.get_message(session_id, seq)
            params.extend([session_id, seq])
            self.conn.execute(
                f"UPDATE messages SET {', '.join(updates)} WHERE session_id=? AND seq=?", params
            )
            self.conn.commit()
        return self.get_message(session_id, seq)

    def delete_messages_from(self, session_id: str, from_seq: int) -> int:
        """Discard a tail (regenerate): everything at or after ``from_seq``."""
        with self.lock:
            cur = self.conn.execute(
                "DELETE FROM messages WHERE session_id=? AND seq>=?", (session_id, from_seq)
            )
            self.conn.commit()
        return cur.rowcount

    # ------------------------------------------------------------------
    # plugins
    # ------------------------------------------------------------------

    _PLUGIN_JSON_FIELDS = ("config", "tools")

    def create_plugin(
        self, workspace_id: str, kind: str, name: str, description: str = "",
        config: dict | None = None, enabled: bool = True,
    ) -> dict:
        now = _now()
        plugin_id = _uid()
        with self.lock:
            self.conn.execute(
                "INSERT INTO plugins(plugin_id, workspace_id, kind, name, description, config_json,"
                " enabled, status, created_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
                (plugin_id, workspace_id, kind, name, description, _dumps(config or {}),
                 int(enabled), "disconnected", now, now),
            )
            self.conn.commit()
        return self.get_plugin(plugin_id)  # type: ignore[return-value]

    def list_plugins(self, workspace_id: str) -> list[dict]:
        with self.lock:
            rows = self._rows(
                self.conn.execute(
                    "SELECT * FROM plugins WHERE workspace_id=? ORDER BY created_at ASC",
                    (workspace_id,),
                )
            )
        return [self._decode(r, self._PLUGIN_JSON_FIELDS) for r in rows]  # type: ignore[misc]

    def get_plugin(self, plugin_id: str) -> dict | None:
        with self.lock:
            row = self._row(self.conn.execute("SELECT * FROM plugins WHERE plugin_id=?", (plugin_id,)))
        return self._decode(row, self._PLUGIN_JSON_FIELDS)

    def update_plugin(self, plugin_id: str, **fields) -> dict | None:
        column_map = {
            "description": "description", "config": "config_json", "enabled": "enabled",
            "status": "status", "error_text": "error_text", "tools": "tools_json",
        }
        with self.lock:
            current = self._row(self.conn.execute("SELECT * FROM plugins WHERE plugin_id=?", (plugin_id,)))
            if current is None:
                return None
            updates, params = [], []
            for key, column in column_map.items():
                if key not in fields:
                    continue
                value = fields[key]
                if key == "config":
                    value = _dumps(value or {})
                elif key == "tools":
                    value = _dumps(value or [])
                elif key == "enabled":
                    value = int(bool(value))
                updates.append(f"{column}=?")
                params.append(value)
            updates.append("updated_at=?")
            params.extend([_now(), plugin_id])
            self.conn.execute(f"UPDATE plugins SET {', '.join(updates)} WHERE plugin_id=?", params)
            self.conn.commit()
        return self.get_plugin(plugin_id)

    def delete_plugin(self, plugin_id: str) -> bool:
        with self.lock:
            cur = self.conn.execute("DELETE FROM plugins WHERE plugin_id=?", (plugin_id,))
            self.conn.commit()
        return cur.rowcount > 0

    # ------------------------------------------------------------------
    # tool logs
    # ------------------------------------------------------------------

    def add_tool_log(
        self, workspace_id: str, tool_name: str, status: str, arguments: dict | None = None,
        *, session_id: str | None = None, execution_id: str | None = None,
        duration_ms: float | None = None, error_text: str | None = None,
    ) -> dict:
        with self.lock:
            cur = self.conn.execute(
                "INSERT INTO tool_logs(workspace_id, session_id, execution_id, tool_name,"
                " arguments_json, status, duration_ms, error_text, created_at)"
                " VALUES(?,?,?,?,?,?,?,?,?)",
                (workspace_id, session_id, execution_id, tool_name, _dumps(arguments or {}),
                 status, duration_ms, error_text, _now()),
            )
            self.conn.commit()
            row = self._row(self.conn.execute("SELECT * FROM tool_logs WHERE id=?", (cur.lastrowid,)))
        decoded = self._decode(row, ("arguments",))  # type: ignore[arg-type]
        return decoded  # type: ignore[return-value]

    def list_tool_logs(
        self, workspace_id: str, *, session_id: str | None = None,
        execution_id: str | None = None, limit: int = 100,
    ) -> list[dict]:
        sql = "SELECT * FROM tool_logs WHERE workspace_id=?"
        params: list[Any] = [workspace_id]
        if session_id:
            sql += " AND session_id=?"
            params.append(session_id)
        if execution_id:
            sql += " AND execution_id=?"
            params.append(execution_id)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(int(limit))
        with self.lock:
            rows = self._rows(self.conn.execute(sql, params))
        return [self._decode(r, ("arguments",)) for r in rows]  # type: ignore[misc]

    # ------------------------------------------------------------------
    # workflow definitions
    # ------------------------------------------------------------------

    _DEF_JSON_FIELDS = ("graph", "variables")

    def create_definition(
        self, workspace_id: str, name: str, description: str = "",
        graph: dict | None = None, variables: list | None = None,
    ) -> dict:
        now = _now()
        definition_id = _uid()
        with self.lock:
            self.conn.execute(
                "INSERT INTO workflow_definitions(definition_id, workspace_id, name, description,"
                " graph_json, variables_json, version, created_at, updated_at)"
                " VALUES(?,?,?,?,?,?,?,?,?)",
                (definition_id, workspace_id, name, description, _dumps(graph or {}),
                 _dumps(variables or []), 1, now, now),
            )
            self.conn.commit()
        return self.get_definition(definition_id)  # type: ignore[return-value]

    def list_definitions(self, workspace_id: str) -> list[dict]:
        with self.lock:
            rows = self._rows(
                self.conn.execute(
                    "SELECT * FROM workflow_definitions WHERE workspace_id=? ORDER BY updated_at DESC",
                    (workspace_id,),
                )
            )
        return [self._decode(r, self._DEF_JSON_FIELDS) for r in rows]  # type: ignore[misc]

    def get_definition(self, definition_id: str) -> dict | None:
        with self.lock:
            row = self._row(
                self.conn.execute(
                    "SELECT * FROM workflow_definitions WHERE definition_id=?", (definition_id,)
                )
            )
        return self._decode(row, self._DEF_JSON_FIELDS)

    def update_definition(
        self, definition_id: str, *, name: str | None = None, description: str | None = None,
        graph: dict | None = None, variables: list | None = None, bump_version: bool = False,
    ) -> dict | None:
        with self.lock:
            current = self._row(
                self.conn.execute(
                    "SELECT * FROM workflow_definitions WHERE definition_id=?", (definition_id,)
                )
            )
            if current is None:
                return None
            version = current["version"] + (1 if bump_version else 0)
            self.conn.execute(
                "UPDATE workflow_definitions SET name=?, description=?, graph_json=?,"
                " variables_json=?, version=?, updated_at=? WHERE definition_id=?",
                (
                    name if name is not None else current["name"],
                    description if description is not None else current["description"],
                    _dumps(graph) if graph is not None else current["graph_json"],
                    _dumps(variables) if variables is not None else current["variables_json"],
                    version, _now(), definition_id,
                ),
            )
            self.conn.commit()
        return self.get_definition(definition_id)

    def delete_definition(self, definition_id: str) -> bool:
        with self.lock:
            cur = self.conn.execute(
                "DELETE FROM workflow_definitions WHERE definition_id=?", (definition_id,)
            )
            self.conn.commit()
        return cur.rowcount > 0

    # ------------------------------------------------------------------
    # workflow instances (frozen definition snapshots)
    # ------------------------------------------------------------------

    _INSTANCE_JSON_FIELDS = ("definition_snapshot", "params")

    def create_instance(
        self, workspace_id: str, definition_snapshot: dict, name: str,
        definition_id: str | None = None, params: dict | None = None,
    ) -> dict:
        now = _now()
        instance_id = _uid()
        with self.lock:
            self.conn.execute(
                "INSERT INTO workflow_instances(instance_id, definition_id, workspace_id, name,"
                " definition_snapshot_json, params_json, status, created_at, updated_at)"
                " VALUES(?,?,?,?,?,?,?,?,?)",
                (instance_id, definition_id, workspace_id, name,
                 _dumps(definition_snapshot), _dumps(params or {}), "created", now, now),
            )
            self.conn.commit()
        return self.get_instance(instance_id)  # type: ignore[return-value]

    def list_instances(self, workspace_id: str, definition_id: str | None = None) -> list[dict]:
        sql = "SELECT * FROM workflow_instances WHERE workspace_id=?"
        params: list[Any] = [workspace_id]
        if definition_id:
            sql += " AND definition_id=?"
            params.append(definition_id)
        sql += " ORDER BY created_at DESC"
        with self.lock:
            rows = self._rows(self.conn.execute(sql, params))
        return [self._decode(r, self._INSTANCE_JSON_FIELDS) for r in rows]  # type: ignore[misc]

    def get_instance(self, instance_id: str) -> dict | None:
        with self.lock:
            row = self._row(
                self.conn.execute(
                    "SELECT * FROM workflow_instances WHERE instance_id=?", (instance_id,)
                )
            )
        return self._decode(row, self._INSTANCE_JSON_FIELDS)

    def update_instance(
        self, instance_id: str, *, name: str | None = None, params: dict | None = None,
        status: str | None = None,
    ) -> dict | None:
        with self.lock:
            current = self._row(
                self.conn.execute(
                    "SELECT * FROM workflow_instances WHERE instance_id=?", (instance_id,)
                )
            )
            if current is None:
                return None
            self.conn.execute(
                "UPDATE workflow_instances SET name=?, params_json=?, status=?, updated_at=?"
                " WHERE instance_id=?",
                (
                    name if name is not None else current["name"],
                    _dumps(params) if params is not None else current["params_json"],
                    status if status is not None else current["status"],
                    _now(), instance_id,
                ),
            )
            self.conn.commit()
        return self.get_instance(instance_id)

    def delete_instance(self, instance_id: str) -> bool:
        with self.lock:
            cur = self.conn.execute(
                "DELETE FROM workflow_instances WHERE instance_id=?", (instance_id,)
            )
            self.conn.commit()
        return cur.rowcount > 0

    # ------------------------------------------------------------------
    # workflow executions + events
    # ------------------------------------------------------------------

    _EXECUTION_JSON_FIELDS = ("inputs", "outputs", "node_states", "timing")

    def create_execution(
        self, instance_id: str, workspace_id: str, inputs: dict | None = None,
        status: str = "queued",
    ) -> dict:
        now = _now()
        execution_id = _uid()
        with self.lock:
            self.conn.execute(
                "INSERT INTO workflow_executions(execution_id, instance_id, workspace_id, status,"
                " inputs_json, created_at, updated_at) VALUES(?,?,?,?,?,?,?)",
                (execution_id, instance_id, workspace_id, status, _dumps(inputs or {}), now, now),
            )
            self.conn.commit()
        return self.get_execution(execution_id)  # type: ignore[return-value]

    def list_executions(self, workspace_id: str, instance_id: str | None = None) -> list[dict]:
        sql = "SELECT * FROM workflow_executions WHERE workspace_id=?"
        params: list[Any] = [workspace_id]
        if instance_id:
            sql += " AND instance_id=?"
            params.append(instance_id)
        sql += " ORDER BY created_at DESC"
        with self.lock:
            rows = self._rows(self.conn.execute(sql, params))
        return [self._decode(r, self._EXECUTION_JSON_FIELDS) for r in rows]  # type: ignore[misc]

    def get_execution(self, execution_id: str) -> dict | None:
        with self.lock:
            row = self._row(
                self.conn.execute(
                    "SELECT * FROM workflow_executions WHERE execution_id=?", (execution_id,)
                )
            )
        return self._decode(row, self._EXECUTION_JSON_FIELDS)

    def update_execution(self, execution_id: str, **fields) -> dict | None:
        column_map = {
            "status": "status", "inputs": "inputs_json", "outputs": "outputs_json",
            "node_states": "node_states_json", "error_text": "error_text", "timing": "timing_json",
        }
        with self.lock:
            current = self._row(
                self.conn.execute(
                    "SELECT * FROM workflow_executions WHERE execution_id=?", (execution_id,)
                )
            )
            if current is None:
                return None
            updates, params = [], []
            for key, column in column_map.items():
                if key not in fields:
                    continue
                value = fields[key]
                if key in self._EXECUTION_JSON_FIELDS:
                    value = _dumps(value or {})
                updates.append(f"{column}=?")
                params.append(value)
            updates.append("updated_at=?")
            params.extend([_now(), execution_id])
            self.conn.execute(
                f"UPDATE workflow_executions SET {', '.join(updates)} WHERE execution_id=?", params
            )
            self.conn.commit()
        return self.get_execution(execution_id)

    # -- execution event log ------------------------------------------------

    def append_execution_event(
        self, execution_id: str, seq: int, event: str, data: dict | None
    ) -> None:
        """Persist BEFORE publish (broker order contract, see events.py)."""
        with self.lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO execution_events(execution_id, seq, event, data_json, created_at)"
                " VALUES(?,?,?,?,?)",
                (execution_id, int(seq), event, _dumps(data or {}), _now()),
            )
            self.conn.commit()

    def list_execution_events(self, execution_id: str, after_seq: int = 0) -> list[dict]:
        with self.lock:
            rows = self._rows(
                self.conn.execute(
                    "SELECT * FROM execution_events WHERE execution_id=? AND seq>? ORDER BY seq ASC",
                    (execution_id, after_seq),
                )
            )
        return [
            {
                "event": r["event"],
                "execution_id": r["execution_id"],
                "seq": r["seq"],
                "ts": r["created_at"],
                "data": _loads(r["data_json"], {}),
            }
            for r in rows
        ]

    # ------------------------------------------------------------------
    # app-level key/value settings (model provider override, …)
    # ------------------------------------------------------------------

    def get_app_setting(self, key: str) -> Any:
        with self.lock:
            row = self._row(
                self.conn.execute("SELECT value_json FROM app_settings WHERE key=?", (key,))
            )
        return _loads(row["value_json"], None) if row else None

    def set_app_setting(self, key: str, value: Any) -> None:
        with self.lock:
            if value is None:
                self.conn.execute("DELETE FROM app_settings WHERE key=?", (key,))
            else:
                self.conn.execute(
                    "INSERT INTO app_settings(key, value_json, updated_at) VALUES(?,?,?)"
                    " ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json,"
                    " updated_at=excluded.updated_at",
                    (key, _dumps(value), _now()),
                )
            self.conn.commit()
