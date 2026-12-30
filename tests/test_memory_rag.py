"""M9 RAG path tests: MemoryStore with an embedder — hybrid retrieval.

Contract being pinned (see store.py module docstring):
- No embedder (or any embed call failure) → the pre-RAG keyword store, exactly.
- Write-time embedding is best-effort: a write NEVER fails because the
  embedder did; the entry lands with a NULL blob.
- Vector validity = dimension equality with the query vector (no model
  marker stored); stale vectors drop to keyword-only weight.
- backfill_embeddings() rebuilds NULL / stale-dimension blobs in batches.
- Old (pre-RAG) databases migrate via an idempotent ALTER in set_up().
"""

import sqlite3
import struct

import pytest

from pyagent.memory.store import MemoryStore, _pack_vector


class FakeEmbedder:
    """Scripted vectors (exact input text → handcrafted vector) with a
    deterministic hash fallback for unscripted texts; ``fail`` simulates a
    provider outage. Records every call for assertions."""

    def __init__(self, vectors: dict[str, list[float]] | None = None, dim: int = 4):
        self.scripted = dict(vectors or {})
        self.dim = dim
        self.fail = False
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        if self.fail:
            raise RuntimeError("embedder down")
        self.calls.append(list(texts))
        out = []
        for text in texts:
            if text in self.scripted:
                out.append(list(self.scripted[text]))
            else:
                vec = [0.0] * self.dim
                for i, byte in enumerate(text.encode("utf-8")):
                    vec[i % self.dim] += (byte % 7) + 1
                out.append(vec)
        return out


def entry_text(title: str, content: str) -> str:
    """The exact text the store embeds for one entry (title carries signal)."""
    return f"{title}\n{content}"


@pytest.fixture()
def store(tmp_path):
    s = MemoryStore(tmp_path / ".pyagent" / "memory.db", workspace_root=tmp_path)
    s.set_up()
    yield s
    s.close()


def stored_blob(store: MemoryStore, memory_id: str) -> bytes | None:
    return store.conn.execute(
        "SELECT embedding FROM memories WHERE memory_id=?", (memory_id,)
    ).fetchone()[0]


class TestHybridSearch:
    def test_semantic_recall_without_keyword_overlap(self, store, tmp_path):
        """The point of the RAG path: 'how do I run the test suite' recalls a
        Chinese entry that shares zero tokens with the query."""
        embedder = FakeEmbedder(vectors={
            "how do I run the test suite": [1.0, 0.0],
            entry_text("命令速记", "执行回归验收的方式"): [0.9, 0.1],   # cos ≈ 0.994
            entry_text("无关条目", "完全无关的内容"): [0.0, 1.0],        # cos = 0 → below gate
        })
        store.embedder = embedder
        store.add("project", "命令速记", "执行回归验收的方式")
        store.add("project", "无关条目", "完全无关的内容")

        hits = store.search("how do I run the test suite")
        assert [h.title for h in hits] == ["命令速记"]

        # Without the embedder the same query finds nothing (keyword-only).
        bare = MemoryStore(tmp_path / ".pyagent" / "memory.db", workspace_root=tmp_path)
        bare.set_up()
        try:
            assert bare.search("how do I run the test suite") == []
        finally:
            bare.close()

    def test_keyword_plus_vector_beats_vector_only(self, store):
        """Exact term match reinforced by the vector outranks a vector-only hit,
        and the vector-only hit is still recalled (kw = 0, cos above gate)."""
        embedder = FakeEmbedder(vectors={
            "pytest": [1.0, 0.0],
            entry_text("pytest 配置", "conftest 里的 fixture"): [1.0, 0.0],   # cos = 1, kw > 0
            entry_text("构建说明", "先 lint 再打包"): [0.93, 0.36],           # cos ≈ 0.93, kw = 0
        })
        store.embedder = embedder
        store.add("project", "pytest 配置", "conftest 里的 fixture")
        store.add("project", "构建说明", "先 lint 再打包")

        hits = store.search("pytest")
        assert [h.title for h in hits] == ["pytest 配置", "构建说明"]

    def test_no_embedder_matches_keyword_store(self, store):
        """Regression anchor: embedder=None → the pre-RAG keyword ranking."""
        store.add("project", "编码规范", "遵循 PEP8。")
        store.add("project", "其他", "编码规范要求使用 utf-8。")
        hits = store.search("编码规范")
        assert hits[0].title == "编码规范"  # title match (3x) ranks first
        assert len(hits) == 2

    def test_embedder_failure_degrades_to_keywords(self, store, tmp_path):
        """Query embed raises → results identical to a store with no embedder."""
        failing = FakeEmbedder()
        failing.fail = True
        store.embedder = failing
        for title, content in (("编码规范", "遵循 PEP8。"), ("其他", "编码规范要求使用 utf-8。")):
            store.add("project", title, content)

        bare = MemoryStore(tmp_path / ".pyagent" / "memory.db", workspace_root=tmp_path)
        bare.set_up()
        try:
            bare.add("project", "编码规范", "遵循 PEP8。")
            bare.add("project", "其他", "编码规范要求使用 utf-8。")
            assert [h.title for h in store.search("编码规范")] == \
                   [h.title for h in bare.search("编码规范")] == \
                   ["编码规范", "其他"]
        finally:
            bare.close()

    def test_stale_dimension_vector_keeps_keyword_weight(self, store):
        """A blob with a mismatched dimension (embedder switched) must not
        crash nor vanish: keyword hits survive at keyword-only weight,
        keyword-less entries drop below the noise gate."""
        embedder = FakeEmbedder(dim=3, vectors={"测试命令": [1.0, 0.0, 0.0]})
        store.embedder = embedder
        with_kw = store.add("project", "测试命令", "跑 pytest 的方式")
        no_kw = store.add("project", "无关条目", "毫不相干的内容")
        # Hand-write old-embedder blobs: 2 dims vs the current embedder's 3.
        for memory_id in (with_kw.memory_id, no_kw.memory_id):
            store.conn.execute(
                "UPDATE memories SET embedding=? WHERE memory_id=?",
                (struct.pack("<2f", 1.0, 0.0), memory_id),
            )
        store.conn.commit()

        hits = store.search("测试命令")
        assert [h.title for h in hits] == ["测试命令"]  # kw>0 kept, kw=0 gated out

    def test_scope_limit_and_contracts_hold_with_embedder(self, store):
        entries = [(f"memo {i}", f"checkpoint note {i}") for i in range(5)]
        entries.append(("memo other", "checkpoint note other"))
        # One embedder for writes AND the final query, so the stored blobs are
        # exactly the scripted vectors orthogonal to that query. (The hash
        # fallback's all-positive vectors have a high baseline cosine — real
        # embeddings don't — so it must not be on this path.)
        orthogonal = FakeEmbedder(vectors={
            **{entry_text(t, c): [0.0, 1.0, 0.0, 0.0] for t, c in entries},
        })
        store.embedder = orthogonal
        for scope, (title, content) in zip(["project"] * 5 + ["session"], entries):
            store.add(scope, title, content)

        hits = store.search("checkpoint", scope="project", limit=3)
        assert len(hits) == 3 and all(h.scope == "project" for h in hits)
        with pytest.raises(ValueError):
            store.search("   ")
        # All vectors orthogonal to the query + no keyword overlap → gated → [].
        orthogonal.scripted["zzz-nonexistent"] = [1.0, 0.0, 0.0, 0.0]
        assert store.search("zzz-nonexistent") == []


class TestWritePath:
    def test_add_survives_embedder_failure(self, store):
        """A write NEVER fails because the embedder did: entry lands with a
        NULL vector and is still searchable by keyword."""
        embedder = FakeEmbedder()
        store.embedder = embedder
        embedder.fail = True
        entry = store.add("project", "测试命令", "跑 pytest 的方式")
        assert stored_blob(store, entry.memory_id) is None
        embedder.fail = False
        assert [h.title for h in store.search("pytest")] == ["测试命令"]

    def test_embedded_text_is_title_plus_content(self, store):
        embedder = FakeEmbedder()
        store.embedder = embedder
        store.add("project", "test command", "python -m pytest")
        assert embedder.calls and embedder.calls[0] == ["test command\npython -m pytest"]

    def test_update_recomputes_embedding(self, store):
        embedder = FakeEmbedder()
        store.embedder = embedder
        entry = store.add("project", "t", "v1")
        first_calls = len(embedder.calls)
        store.update(entry.memory_id, "v2 with more detail")
        assert len(embedder.calls) == first_calls + 1
        assert stored_blob(store, entry.memory_id) is not None

    def test_min_similarity_validated(self, tmp_path):
        with pytest.raises(ValueError, match="min_similarity"):
            MemoryStore(tmp_path / "m.db", min_similarity=1.5)


class TestBackfill:
    def test_requires_embedder(self, store):
        with pytest.raises(ValueError, match="embedder"):
            store.backfill_embeddings()

    def test_fills_null_and_stale_blobs(self, tmp_path):
        db = tmp_path / ".pyagent" / "memory.db"
        # Phase 1: entries written without an embedder → NULL blobs.
        bare = MemoryStore(db, workspace_root=tmp_path)
        bare.set_up()
        bare.add("project", "alpha", "content alpha")
        bare.add("project", "beta", "content beta")
        bare.close()

        # Phase 2: reopen with an embedder; backfill fills both NULLs.
        embedder = FakeEmbedder(dim=4)
        s = MemoryStore(db, workspace_root=tmp_path, embedder=embedder)
        s.set_up()
        assert s.backfill_embeddings() == 2
        for (blob,) in s.conn.execute("SELECT embedding FROM memories").fetchall():
            assert blob is not None and len(blob) == 4 * 4

        # Phase 3: corrupt one blob to a stale dimension → only it is re-done.
        stale_id = s.list(scope="project")[0].memory_id
        s.conn.execute(
            "UPDATE memories SET embedding=? WHERE memory_id=?",
            (struct.pack("<2f", 1.0, 0.0), stale_id),
        )
        s.conn.commit()
        assert s.backfill_embeddings() == 1
        assert len(stored_blob(s, stale_id)) == 4 * 4
        s.close()


class TestMigration:
    def test_pre_rag_database_gains_embedding_column(self, tmp_path):
        """A database created with the pre-RAG schema must migrate in set_up()
        and keep working (existing row searchable, new writes embeddable)."""
        db = str(tmp_path / "legacy.db")
        conn = sqlite3.connect(db)
        conn.executescript(
            """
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
            """
        )
        conn.execute(
            "INSERT INTO memories(memory_id, scope, title, content, max_chars, read_only, "
            "metadata, created_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?)",
            ("legacy-1", "project", "旧事实", "遗留的关键内容", 2000, 0, "{}", 1.0, 1.0),
        )
        conn.commit()
        conn.close()

        embedder = FakeEmbedder(vectors={
            "遗留": [1.0, 0.0, 0.0, 0.0],
            entry_text("新事实", "新的内容"): [0.0, 1.0, 0.0, 0.0],
        })
        s = MemoryStore(db, embedder=embedder)
        s.set_up()
        columns = {row[1] for row in s.conn.execute("PRAGMA table_info(memories)")}
        assert "embedding" in columns
        s.set_up()  # still idempotent after the migration
        # Legacy row (NULL blob) reachable by keyword; the vector-bearing new
        # entry is orthogonal + keyword-less → gated out.
        assert [h.title for h in s.search("遗留")] == ["旧事实"]
        entry = s.add("project", "新事实", "新的内容")
        assert len(stored_blob(s, entry.memory_id)) == 4 * 4
        s.close()


class TestVectorHelpers:
    def test_pack_decode_roundtrip(self):
        blob = _pack_vector([3.0, 4.0])
        assert len(blob) == 8
        assert MemoryStore._decode_vector(blob) == [3.0, 4.0]
        assert MemoryStore._decode_vector(None) is None
        assert MemoryStore._decode_vector(b"\x01\x02") is None  # not a multiple of 4

    def test_cosine_math(self):
        cos = MemoryStore._cosine
        assert cos([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
        assert cos([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
        assert cos([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(-1.0)
        assert cos([1.0, 0.0], [3.0, 4.0]) == pytest.approx(0.6)
        assert cos([1.0, 0.0], None) is None
        assert cos([1.0, 0.0], [1.0, 0.0, 0.0]) is None  # dimension mismatch
        assert cos([0.0, 0.0], [1.0, 0.0]) is None       # degenerate vector
