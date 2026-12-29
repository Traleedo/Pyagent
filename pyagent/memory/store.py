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
- Search (M9 RAG path): hybrid retrieval — vector cosine against an optional
  embedder (fixed for the store's lifetime, ``MemoryStore(embedder=...)``)
  fused with the original keyword score. No per-entry model marker is stored:
  a vector's dimension equality against the query vector IS its validity
  check, so after switching embedders stale vectors simply drop to
  keyword-only weight until :meth:`MemoryStore.backfill_embeddings` rebuilds
  them. With no embedder — or when any embed call fails — ``search()``
  degrades to exactly the pre-RAG keyword behavior. The keyword score
  (title hits 3x, content 1x, casefold) stays CJK-safe: no tokenizer.
  The ``search()`` signature is unchanged from the keyword-only days.

Storage layout follows the project's persistence conventions: the DB lives at
``<workspace>/.pyagent/memory.db`` (see :meth:`MemoryStore.default_path`).
"""

from __future__ import annotations

import json
import logging
import math
import re
import sqlite3
import struct
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

logger = logging.getLogger(__name__)

SCOPE_PROJECT = "project"
SCOPE_SESSION = "session"

#: Hybrid-search fusion weights: the cosine signal dominates, the keyword
#: score keeps exact (especially CJK) term matches from being crowded out by
#: near-neighbours. ``sat(kw) = kw / (kw + 1)`` squashes the unbounded term
#: count into (0, 1) so the two signals share a scale.
VECTOR_WEIGHT = 0.7
KEYWORD_WEIGHT = 0.3


class Embedder(Protocol):
    """Anything that turns texts into fixed-size vectors.

    The store owns the protocol so memory stays importable without the model
    layer; the concrete implementation is
    :class:`~pyagent.model.embeddings.OpenAIEmbedder`. One ``embed`` call per
    batch; implementations must preserve input order and may raise — the
    store degrades honestly (write survives with NULL vector, search falls
    back to keywords).
    """

    def embed(self, texts: list[str]) -> list[list[float]]: ...


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


def _loads(blob: str | None) -> Any:
    if blob is None:
        return None
    return json.loads(blob)


def _pack_vector(vector: list[float]) -> bytes:
    """float32 little-endian — 4 bytes/dim, decoder needs no stored dim
    (``len(blob) // 4``)."""
    return struct.pack(f"<{len(vector)}f", *vector)


def _saturate(keyword_score: float) -> float:
    """Map the unbounded term-hit count into (0, 1) so it shares a scale
    with cosine similarity in the hybrid fusion."""
    return keyword_score / (keyword_score + 1)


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
        *,
        embedder: Embedder | None = None,
        min_similarity: float = 0.15,
    ):
        self.db_path = Path(db_path) if not isinstance(conn, sqlite3.Connection) else None
        self.workspace_root = Path(workspace_root).resolve() if workspace_root else None
        self.is_setup = False
        self.lock = threading.Lock()
        # Fixed for the store's lifetime by design: no per-entry model marker,
        # dimension equality is the vector-validity check (see search()).
        self.embedder = embedder
        if not 0.0 <= min_similarity < 1.0:
            raise ValueError(f"min_similarity must be in [0, 1), got {min_similarity}.")
        self.min_similarity = min_similarity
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
                    embedding  BLOB,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    UNIQUE(scope, title)
                );
                CREATE INDEX IF NOT EXISTS idx_memories_scope ON memories(scope);
                """
            )
            # Pre-RAG databases lack the vector column; ALTER appends it (all
            # queries name columns explicitly, so position doesn't matter).
            columns = {row[1] for row in self.conn.execute("PRAGMA table_info(memories)")}
            if "embedding" not in columns:
                self.conn.execute("ALTER TABLE memories ADD COLUMN embedding BLOB")
            self.conn.commit()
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
        # Embed outside the lock: a network call must not serialize concurrent
        # writers or block searchers. Best-effort — the write always happens.
        embedding = self._embed_to_blob(title, content)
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
                    "UPDATE memories SET content=?, max_chars=?, metadata=?, embedding=?, "
                    "updated_at=? WHERE memory_id=?",
                    (content, max_chars, _dumps(metadata or {}), embedding, now, existing[0]),
                )
                self.conn.commit()
                return self.get_by_id(existing[0])

            memory_id = str(uuid.uuid4())
            self.conn.execute(
                "INSERT INTO memories(memory_id, scope, title, content, max_chars, read_only, "
                "metadata, embedding, created_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
                (memory_id, scope, title, content, max_chars, int(read_only),
                 _dumps(metadata or {}), embedding, now, now),
            )
            self.conn.commit()
            return self.get_by_id(memory_id)

    def update(self, memory_id: str, content: str) -> MemoryEntry:
        """Replace the content of one memory (read-only memories are rejected)."""
        if not content.strip():
            raise ValueError("Memory content must be non-empty.")
        with self.lock:
            row = self.conn.execute(
                "SELECT title, max_chars, read_only FROM memories WHERE memory_id=?", (memory_id,)
            ).fetchone()
        if row is None:
            raise ValueError(f"No memory with id {memory_id!r}.")
        title, max_chars, read_only = row
        if read_only:
            raise ValueError("This memory is read-only (operator-written); it cannot be modified by the agent.")
        if len(content) > max_chars:
            raise ValueError(
                f"Memory content exceeds max_chars ({len(content)} > {max_chars}). Condense it."
            )
        embedding = self._embed_to_blob(title, content)
        with self.lock:
            self.conn.execute(
                "UPDATE memories SET content=?, embedding=?, updated_at=? WHERE memory_id=?",
                (content, embedding, time.time(), memory_id),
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
        """Hybrid retrieval: vector cosine (0.7) + keyword score (0.3), best first.

        Keyword side: title hits weigh 3x, content hits 1x, casefold — CJK-safe
        (no tokenizer dependency). Vector side needs an embedder; when it is
        absent, or the query embed call fails, the score IS the keyword score
        (byte-for-byte pre-RAG behavior). Entries whose stored vector is
        missing or dimension-mismatched still compete at keyword-only weight;
        a below-threshold cosine with zero keyword hits is noise and dropped.
        Swap the vector side for FTS5/sqlite-vec behind this same signature
        when scale demands.
        """
        terms = [t.casefold() for t in query.split() if t.strip()]
        if not terms:
            raise ValueError("Search query must contain at least one term.")
        entries = self.list(scope)
        query_vector = self._embed_query(query)
        stored_vectors = self._load_vectors([entry.memory_id for entry in entries])
        scored = []
        for entry in entries:
            keyword_score = self._keyword_score(entry, terms)
            if query_vector is None:
                # No embedder (or the embed call failed): the keyword store.
                score = keyword_score
            else:
                cosine = self._cosine(query_vector, self._decode_vector(stored_vectors.get(entry.memory_id)))
                if cosine is None:
                    score = KEYWORD_WEIGHT * _saturate(keyword_score)
                else:
                    if cosine < self.min_similarity and keyword_score == 0:
                        continue
                    score = VECTOR_WEIGHT * cosine + KEYWORD_WEIGHT * _saturate(keyword_score)
            if score > 0:
                scored.append((score, entry.updated_at, entry))
        scored.sort(key=lambda pair: (-pair[0], -pair[1]))
        return [entry for _, _, entry in scored[:limit]]

    def backfill_embeddings(self, scope: str | None = None, batch_size: int = 16) -> int:
        """(Re-)embed entries stored without a usable vector and return the count.

        Covers NULL blobs (pre-embedder history, write-time embed failures)
        and stale-dimension blobs (embedder switched — no model marker is
        stored, so dimension mismatch IS the staleness signal). Operator-level
        action: raises without an embedder instead of silently doing nothing;
        per-batch failures are logged and skipped. Run once after enabling an
        embedder or switching models to rebuild everything.
        """
        if self.embedder is None:
            raise ValueError("backfill_embeddings requires an embedder (MemoryStore(embedder=...)).")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        with self.lock:
            sql = "SELECT memory_id, title, content, embedding FROM memories"
            params: tuple = ()
            if scope is not None:
                sql += " WHERE scope=?"
                params = (scope,)
            rows = self.conn.execute(sql + " ORDER BY updated_at DESC", params).fetchall()
        if not rows:
            return 0
        # The embedder's output dimension is only observable by calling it;
        # one tiny probe call buys the blob-validity check for every row.
        try:
            expected_bytes = 4 * len(self.embedder.embed(["dimension probe"])[0])
        except Exception as e:  # noqa: BLE001 — embedder down: nothing to backfill now
            logger.warning("[memory] backfill probe embed failed: %s: %s", type(e).__name__, e)
            return 0
        pending = [
            (memory_id, title, content)
            for memory_id, title, content, blob in rows
            if blob is None or len(blob) != expected_bytes
        ]
        embedded = 0
        for chunk_start in range(0, len(pending), batch_size):
            chunk = pending[chunk_start : chunk_start + batch_size]
            texts = [f"{title}\n{content}" for _, title, content in chunk]
            try:
                vectors = self.embedder.embed(texts)
            except Exception as e:  # noqa: BLE001 — one bad batch must not stop the backfill
                logger.warning("[memory] backfill batch of %d entries failed: %s: %s",
                               len(chunk), type(e).__name__, e)
                continue
            with self.lock:
                for (memory_id, _, _), vector in zip(chunk, vectors):
                    self.conn.execute(
                        "UPDATE memories SET embedding=? WHERE memory_id=?",
                        (_pack_vector(vector), memory_id),
                    )
                self.conn.commit()
            embedded += len(vectors)
        return embedded

    # ------------------------------------------------------------------
    # Vector helpers (RAG path)
    # ------------------------------------------------------------------

    def _embed_query(self, query: str) -> list[float] | None:
        """Query vector, or ``None`` when there is no embedder or the call
        fails (search then degrades to keywords — never raises)."""
        if self.embedder is None:
            return None
        try:
            vectors = self.embedder.embed([query])
        except Exception as e:  # noqa: BLE001 — degradation is the contract
            logger.debug("[memory] query embedding failed, keyword fallback: %s: %s",
                         type(e).__name__, e)
            return None
        return vectors[0] if vectors else None

    def _embed_to_blob(self, title: str, content: str) -> bytes | None:
        """Best-effort entry embedding at write time; NEVER raises (a write
        must not fail because the embedder did). The title carries strong
        signal, so it goes into the embedded text."""
        if self.embedder is None:
            return None
        try:
            vectors = self.embedder.embed([f"{title}\n{content}"])
        except Exception as e:  # noqa: BLE001
            logger.debug("[memory] write-time embedding skipped: %s: %s", type(e).__name__, e)
            return None
        return _pack_vector(vectors[0]) if vectors else None

    def _load_vectors(self, memory_ids: list[str]) -> dict[str, bytes]:
        """Stored blobs for the candidate set (``list()`` never carries the
        vector — ``MemoryEntry`` stays vector-free by design)."""
        if not memory_ids:
            return {}
        placeholders = ",".join("?" * len(memory_ids))
        rows = self.conn.execute(
            f"SELECT memory_id, embedding FROM memories WHERE memory_id IN ({placeholders})",
            memory_ids,
        ).fetchall()
        return {row[0]: row[1] for row in rows if row[1] is not None}

    @staticmethod
    def _keyword_score(entry: MemoryEntry, terms: list[str]) -> int:
        title_cf = entry.title.casefold()
        content_cf = entry.content.casefold()
        return sum(title_cf.count(t) * 3 + content_cf.count(t) for t in terms)

    @staticmethod
    def _decode_vector(blob: bytes | None) -> list[float] | None:
        if not blob:
            return None
        dim = len(blob) // 4
        if dim == 0 or len(blob) % 4 != 0:
            return None
        return list(struct.unpack(f"<{dim}f", blob))

    @staticmethod
    def _cosine(query_vector: list[float], entry_vector: list[float] | None) -> float | None:
        """Pure-Python cosine (hundreds of memories x ~1k dims is sub-ms);
        ``None`` for missing vectors or dimension mismatch — after an embedder
        switch the stale vectors simply drop to keyword-only weight."""
        if entry_vector is None or len(entry_vector) != len(query_vector):
            return None
        dot = norm_q = norm_e = 0.0
        for q, e in zip(query_vector, entry_vector):
            dot += q * e
            norm_q += q * q
            norm_e += e * e
        if norm_q == 0.0 or norm_e == 0.0:
            return None
        return dot / (math.sqrt(norm_q) * math.sqrt(norm_e))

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
