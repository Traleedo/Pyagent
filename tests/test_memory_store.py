"""M7.1 acceptance tests: MemoryStore — persistent, searchable, cross-run facts."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest

from pyagent.memory.store import MemoryEntry, MemoryStore


@pytest.fixture()
def store(tmp_path):
    s = MemoryStore(tmp_path / ".pyagent" / "memory.db", workspace_root=tmp_path)
    s.set_up()
    yield s
    s.close()


class TestSchema:
    def test_setup_is_idempotent(self, store):
        store.set_up()  # second call is a no-op
        tables = {r[0] for r in store.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert "memories" in tables

    def test_natural_key_constraint(self, store):
        """(scope, title) is UNIQUE in the schema — the upsert contract's floor."""
        sql = store.conn.execute("SELECT sql FROM sqlite_master WHERE name='memories'").fetchone()[0]
        assert "UNIQUE(scope, title)" in sql

    def test_wal_mode_on_file_db(self, tmp_path):
        import os

        db = os.path.join(str(tmp_path), "wal.db")
        s = MemoryStore(db)
        s.set_up()
        try:
            assert s.conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        finally:
            s.close()


class TestAddGetRoundTrip:
    def test_add_and_get_by_id(self, store):
        entry = store.add("project", "test command", "This project runs tests via python -m pytest.")
        assert entry.memory_id
        assert entry.created_at > 0 and entry.updated_at > 0
        assert store.get_by_id(entry.memory_id) == entry

    def test_get_by_title(self, store):
        store.add("project", "test command", "pytest is the runner.")
        loaded = store.get("test command", scope="project")
        assert loaded is not None
        assert "pytest" in loaded.content

    def test_get_without_scope_returns_newest_match(self, store):
        store.add("project", "deploy", "deploy via script A")
        store.add("session", "deploy", "deploy via script B")
        assert "script B" in store.get("deploy").content  # newer wins

    def test_get_missing_returns_none(self, store):
        assert store.get("ghost", scope="project") is None

    def test_empty_title_or_content_rejected(self, store):
        with pytest.raises(ValueError):
            store.add("project", "  ", "content")
        with pytest.raises(ValueError):
            store.add("project", "title", "   ")

    def test_over_limit_content_rejected_with_guidance(self, store):
        with pytest.raises(ValueError, match="Condense"):
            store.add("project", "big", "x" * 3000)  # default max_chars=2000

    def test_custom_max_chars_enforced(self, store):
        with pytest.raises(ValueError, match="max_chars"):
            store.add("project", "small", "y" * 60, max_chars=50)


class TestUpsert:
    def test_same_scope_title_updates_keeps_identity(self, store):
        first = store.add("project", "root cause", "initial guess")
        updated = store.add("project", "root cause", "confirmed: off-by-one in parser")
        assert updated.memory_id == first.memory_id      # identity preserved
        assert updated.created_at == first.created_at
        assert updated.content == "confirmed: off-by-one in parser"
        assert updated.updated_at >= first.updated_at

    def test_same_title_different_scope_coexists(self, store):
        store.add("project", "runner", "pytest")
        store.add("session", "runner", "not applicable this session")
        assert len(store.list()) == 2
        assert store.get("runner", scope="project").content == "pytest"


class TestSearch:
    def test_keyword_search_chinese_and_english(self, store):
        store.add("project", "浮点修复", "修复了浮点清理逻辑的精度问题")
        store.add("project", "pytest", "tests run via python -m pytest")
        hits = store.search("浮点")
        assert len(hits) == 1 and hits[0].title == "浮点修复"
        hits = store.search("pytest")
        assert len(hits) == 1 and hits[0].title == "pytest"

    def test_title_hits_rank_above_content_hits(self, store):
        store.add("project", "编码规范", "遵循 PEP8。")
        store.add("project", "其他", "编码规范要求使用 utf-8。")
        hits = store.search("编码规范")
        assert hits[0].title == "编码规范"  # title match (3x weight) ranks first

    def test_scope_filter_and_limit(self, store):
        for i in range(5):
            store.add("project", f"memo {i}", f"checkpoint note {i}")
        store.add("session", "memo other", "checkpoint note other")
        hits = store.search("checkpoint", scope="project", limit=3)
        assert len(hits) == 3
        assert all(h.scope == "project" for h in hits)

    def test_empty_query_rejected(self, store):
        with pytest.raises(ValueError):
            store.search("   ")

    def test_no_hits_returns_empty(self, store):
        assert store.search("zzz-nonexistent") == []


class TestUpdateForget:
    def test_update_content(self, store):
        entry = store.add("project", "t", "v1")
        updated = store.update(entry.memory_id, "v2 with more detail")
        assert updated.content == "v2 with more detail"

    def test_update_missing_rejected(self, store):
        with pytest.raises(ValueError, match="No memory"):
            store.update("ghost", "x")

    def test_read_only_memory_protected(self, store):
        entry = store.add("project", "operator note", "do not touch", read_only=True)
        with pytest.raises(ValueError, match="read-only"):
            store.update(entry.memory_id, "hacked")
        with pytest.raises(ValueError, match="read-only"):
            store.forget(entry.memory_id)
        # Re-adding the same title is also blocked (upsert path honors it).
        with pytest.raises(ValueError, match="read-only"):
            store.add("project", "operator note", "hacked via upsert")

    def test_forget_removes_entry(self, store):
        entry = store.add("project", "obsolete", "old fact")
        store.forget(entry.memory_id)
        assert store.get_by_id(entry.memory_id) is None

    def test_forget_missing_rejected(self, store):
        with pytest.raises(ValueError, match="No memory"):
            store.forget("ghost")


class TestListAndRender:
    def test_list_newest_first_and_scope_filter(self, store):
        import time as _t

        store.add("project", "old", "a")
        _t.sleep(0.01)
        store.add("project", "new", "b")
        store.add("session", "sess", "c")
        assert [e.title for e in store.list()] == ["sess", "new", "old"]
        assert [e.title for e in store.list(scope="project")] == ["new", "old"]

    def test_render_for_context_format(self, store):
        store.add("project", "test command", "python -m pytest")
        store.add("project", "encoding", "always utf-8 explicit")
        rendered = store.render_for_context(store.list(scope="project"))
        assert rendered.startswith("## Long-term memory")
        assert "### test command" in rendered
        assert "always utf-8 explicit" in rendered

    def test_render_empty_is_empty_string(self, store):
        assert store.render_for_context([]) == ""

    def test_export_markdown(self, store, tmp_path):
        store.add("project", "编码 规范", "utf-8 everywhere", read_only=True)
        files = store.export_markdown(tmp_path / "export")
        assert len(files) == 1
        text = files[0].read_text(encoding="utf-8")
        assert "memory_id:" in text and "utf-8 everywhere" in text
        assert files[0].name == "project__编码 规范.md"


class TestConcurrency:
    def test_parallel_writes_all_persisted(self, tmp_path):
        """Worker threads write concurrently (check_same_thread=False + lock)."""
        s = MemoryStore(tmp_path / "conc.db")
        s.set_up()
        try:
            def add_one(i):
                return s.add("project", f"memo {i}", f"content {i}")

            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(add_one, range(16)))
            assert len(s.list()) == 16
        finally:
            s.close()

    def test_shared_db_file_two_stores(self, tmp_path):
        """Two store instances on one file (process-restart simulation)."""
        db = str(tmp_path / "shared.db")
        s1 = MemoryStore(db); s1.set_up()
        s1.add("project", "persistent fact", "survives restart")
        s1.close()

        s2 = MemoryStore(db); s2.set_up()
        loaded = s2.get("persistent fact", scope="project")
        assert loaded is not None and "survives restart" in loaded.content
        s2.close()
