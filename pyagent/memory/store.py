"""Long-term memory store (M7.1): persistent, searchable facts across runs.

Design (agreed before implementation):
- SQLite main storage (thread-safe, same pattern as M4's CheckpointStore:
  check_same_thread=False + lock + idempotent set_up), Markdown export as an
  optional feature — not the storage path (that is letta's product twist; we
  keep SQL for transactions and dedup, and export for humans).
- ``(scope, title)`` is the natural key (letta's block-label semantics):
  adding the same title again UPDATES the existing entry.
- ``read_only`` marks operator-written memories the agent's tools may not
  modify or forget (letta block ``read_only``).
- ``max_chars`` per entry — over-limit writes are rejected with a clear
  message so the model learns to be concise (letta block ``limit``).
- Search is keyword-scored LIKE (CJK-safe: no tokenizer surprises). The
  ``search()`` signature stays stable for a future FTS5/embedding swap (M9).

Storage layout follows the project's persistence conventions: the DB lives at
``<workspace>/.pyagent/memory.db`` (see :meth:`MemoryStore.default_path`).
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SCOPE_PROJECT = "project"
SCOPE_SESSION = "session"


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


def _loads(blob: str | None) -> Any:
    if blob is None:
        return None
    return json.loads(blob)


@dataclass
class MemoryEntry:
    memory_id: str
    scope: str
    title: str
    content: str
    max_chars: int = 2000
    read_only: bool = False
    metadata: dict = field(default_factory=dict)
    created_at: float = 0.0
    updated_at: float = 0.0


class MemoryStore:
    """Long-term memory: persistent, searchable, cross-run facts (M7.1)."""

    def __init__(
        self,
        db_path: str | Path,
        workspace_root: Path | None = None,
        conn: sqlite3.Connection | None = None,
    ):
        self.db_path = Path(db_path) if not isinstance(conn, sqlite3.Connection) else None
        self.workspace_root = Path(workspace_root).resolve() if workspace_root else None
        self.is_setup = False
        self.lock = threading.Lock()
        if conn is not None:
            # Caller-owned connection: must be created with
            # check_same_thread=False if tools write from worker threads.
            self.conn = conn
            self._owns_conn = False
        else:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            self._owns_conn = True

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
                CREATE TABLE IF NOT EXISTS memories (
                    memory_id  TEXT PRIMARY KEY,
                    scope      TEXT NOT NULL,
                    title      TEXT NOT NULL,
                    content    TEXT NOT NULL,
                    max_chars  INTEGER NOT NULL DEFAULT 2000,
                    read_only  INTEGER NOT NULL DEFAULT 0,
                    metadata   TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    UNIQUE(scope, title)
                );
                CREATE INDEX IF NOT EXISTS idx_memories_scope ON memories(scope);
                """
            )
            self.is_setup = True

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    def add(
        self,
        scope: str,
        title: str,
        content: str,
        *,
        read_only: bool = False,
        metadata: dict | None = None,
        max_chars: int = 2000,
    ) -> MemoryEntry:
        """Create or update a memory keyed by ``(scope, title)`` (upsert).

        Updating keeps the original memory_id and created_at. Existing
        read-only memories (operator-written) are rejected.
        """
        if not title.strip():
            raise ValueError("Memory title must be non-empty.")
        if not content.strip():
            raise ValueError("Memory content must be non-empty.")
        if len(content) > max_chars:
            raise ValueError(
                f"Memory content exceeds max_chars ({len(content)} > {max_chars}). "
                "Condense it to the essential fact."
            )
        now = time.time()
        with self.lock:
            existing = self.conn.execute(
                "SELECT memory_id, created_at, read_only FROM memories WHERE scope=? AND title=?",
                (scope, title),
            ).fetchone()
            if existing is not None:
                if existing[2]:
                    raise ValueError(f"Memory '{title}' is read-only (operator-written); it cannot be modified by the agent.")
                self.conn.execute(
                    "UPDATE memories SET content=?, max_chars=?, metadata=?, updated_at=? "
                    "WHERE memory_id=?",
                    (content, max_chars, _dumps(metadata or {}), now, existing[0]),
                )
                self.conn.commit()
                return self.get_by_id(existing[0])

            memory_id = str(uuid.uuid4())
            self.conn.execute(
                "INSERT INTO memories(memory_id, scope, title, content, max_chars, read_only, "
                "metadata, created_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?)",
                (memory_id, scope, title, content, max_chars, int(read_only),
                 _dumps(metadata or {}), now, now),
            )
            self.conn.commit()
            return self.get_by_id(memory_id)

    def update(self, memory_id: str, content: str) -> MemoryEntry:
        """Replace the content of one memory (read-only memories are rejected)."""
        if not content.strip():
            raise ValueError("Memory content must be non-empty.")
        with self.lock:
            row = self.conn.execute(
                "SELECT max_chars, read_only FROM memories WHERE memory_id=?", (memory_id,)
            ).fetchone()
        if row is None:
            raise ValueError(f"No memory with id {memory_id!r}.")
        max_chars, read_only = row
        if read_only:
            raise ValueError("This memory is read-only (operator-written); it cannot be modified by the agent.")
        if len(content) > max_chars:
            raise ValueError(
                f"Memory content exceeds max_chars ({len(content)} > {max_chars}). Condense it."
            )
        with self.lock:
            self.conn.execute(
                "UPDATE memories SET content=?, updated_at=? WHERE memory_id=?",
                (content, time.time(), memory_id),
            )
            self.conn.commit()
        return self.get_by_id(memory_id)

    def forget(self, memory_id: str) -> None:
        """Delete one memory (read-only memories are rejected)."""
        with self.lock:
            row = self.conn.execute(
                "SELECT read_only FROM memories WHERE memory_id=?", (memory_id,)
            ).fetchone()
            if row is None:
                raise ValueError(f"No memory with id {memory_id!r}.")
            if row[0]:
                raise ValueError("This memory is read-only (operator-written); it cannot be forgotten by the agent.")
            self.conn.execute("DELETE FROM memories WHERE memory_id=?", (memory_id,))
            self.conn.commit()

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    def get_by_id(self, memory_id: str) -> MemoryEntry | None:
        row = self.conn.execute(
            "SELECT memory_id, scope, title, content, max_chars, read_only, metadata, "
            "created_at, updated_at FROM memories WHERE memory_id=?",
            (memory_id,),
        ).fetchone()
        return self._row_to_entry(row) if row is not None else None

    def get(self, title: str, scope: str | None = None) -> MemoryEntry | None:
        """Exact-title lookup (the natural key from the letta block-label design)."""
        if scope is not None:
            row = self.conn.execute(
                "SELECT memory_id, scope, title, content, max_chars, read_only, metadata, "
                "created_at, updated_at FROM memories WHERE scope=? AND title=?",
                (scope, title),
            ).fetchone()
            return self._row_to_entry(row) if row is not None else None
        rows = self.conn.execute(
            "SELECT memory_id, scope, title, content, max_chars, read_only, metadata, "
            "created_at, updated_at FROM memories WHERE title=? ORDER BY updated_at DESC",
            (title,),
        ).fetchall()
        return self._row_to_entry(rows[0]) if rows else None

    def search(self, query: str, scope: str | None = None, limit: int = 10) -> list[MemoryEntry]:
        """Keyword search: title hits weigh 3x, content hits 1x, newest first.

        Simple scored LIKE — CJK-safe (no tokenizer dependency), fine at
        hundreds-of-memories scale. Swap for FTS5/embedding behind the same
        signature when scale demands (M9).
        """
        terms = [t.casefold() for t in query.split() if t.strip()]
        if not terms:
            raise ValueError("Search query must contain at least one term.")
        entries = self.list(scope)
        scored = []
        for entry in entries:
            title_cf = entry.title.casefold()
            content_cf = entry.content.casefold()
            score = sum(title_cf.count(t) * 3 + content_cf.count(t) for t in terms)
            if score > 0:
                scored.append((score, entry.updated_at, entry))
        scored.sort(key=lambda pair: (-pair[0], -pair[1]))
        return [entry for _, _, entry in scored[:limit]]

    def list(self, scope: str | None = None) -> list[MemoryEntry]:
        """All memories (newest-updated first), optionally filtered by scope."""
        if scope is not None:
            rows = self.conn.execute(
                "SELECT memory_id, scope, title, content, max_chars, read_only, metadata, "
                "created_at, updated_at FROM memories WHERE scope=? ORDER BY updated_at DESC",
                (scope,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT memory_id, scope, title, content, max_chars, read_only, metadata, "
                "created_at, updated_at FROM memories ORDER BY updated_at DESC"
            ).fetchall()
        return [self._row_to_entry(r) for r in rows]

    # ------------------------------------------------------------------
    # Rendering & export (letta memory-format translation)
    # ------------------------------------------------------------------

    def render_for_context(self, entries: list[MemoryEntry], header: str = "## Long-term memory") -> str:
        """Format entries for injection into the model context (M7.4 hook)."""
        if not entries:
            return ""
        blocks = [header, ""]
        for entry in entries:
            blocks.append(f"### {entry.title}")
            blocks.append(entry.content.strip())
            blocks.append("")
        return "\n".join(blocks).rstrip()

    def export_markdown(self, directory: str | Path) -> list[Path]:
        """Write every memory as one Markdown file (human editing / backup).

        Files are named ``<scope>__<title>.md`` with a small frontmatter head.
        Returns the written paths.
        """
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        for entry in self.list():
            safe_title = re.sub(r"[^\w\-. ]", "_", entry.title).strip() or "untitled"
            path = out_dir / f"{entry.scope}__{safe_title}.md"
            frontmatter = (
                f"---\nmemory_id: {entry.memory_id}\nscope: {entry.scope}\n"
                f"read_only: {entry.read_only}\nupdated_at: {entry.updated_at}\n---\n\n"
            )
            path.write_text(frontmatter + entry.content + "\n", encoding="utf-8")
            written.append(path)
        return written

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def default_path(workspace_root: str | Path) -> Path:
        """Conventional project-scope DB location: <workspace>/.pyagent/memory.db."""
        return Path(workspace_root) / ".pyagent" / "memory.db"

    @staticmethod
    def _row_to_entry(row) -> MemoryEntry:
        return MemoryEntry(
            memory_id=row[0],
            scope=row[1],
            title=row[2],
            content=row[3],
            max_chars=row[4],
            read_only=bool(row[5]),
            metadata=_loads(row[6]) or {},
            created_at=row[7],
            updated_at=row[8],
        )

    def close(self) -> None:
        with self.lock:
            if self._owns_conn:
                self.conn.close()
