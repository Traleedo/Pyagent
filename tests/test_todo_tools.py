"""M10 acceptance tests: task-list (todo) tools + TodoStore persistence."""

import json

import pytest

from pyagent.tool import TodoReadTool, TodoStore, TodoWriteTool


@pytest.fixture()
def store(tmp_path):
    return TodoStore(tmp_path, scope="session-1")


class TestTodoStore:
    def test_write_then_read_roundtrip(self, store):
        items = store.write([
            {"content": "读代码", "status": "completed"},
            {"content": "写补丁", "status": "in_progress"},
            {"content": "跑测试", "status": "pending"},
        ])
        assert len(items) == 3
        assert store.read() == items

    def test_persists_across_instances(self, tmp_path):
        first = TodoStore(tmp_path, scope="s1")
        first.write([{"content": "task", "status": "pending"}])
        second = TodoStore(tmp_path, scope="s1")
        assert second.read()[0]["content"] == "task"

    def test_scopes_are_isolated(self, tmp_path):
        TodoStore(tmp_path, "a").write([{"content": "A", "status": "pending"}])
        TodoStore(tmp_path, "b").write([{"content": "B", "status": "pending"}])
        assert TodoStore(tmp_path, "a").read()[0]["content"] == "A"
        assert TodoStore(tmp_path, "b").read()[0]["content"] == "B"

    def test_scope_sanitized_for_filesystem(self, tmp_path):
        hostile = TodoStore(tmp_path, scope="../../evil")
        # separators must be neutralized so the file stays inside todos/
        assert "/" not in hostile.path.name
        assert "\\" not in hostile.path.name
        assert hostile.path.parent == tmp_path / ".pyagent" / "todos"

    def test_rejects_empty_content(self, store):
        with pytest.raises(ValueError, match="non-empty"):
            store.write([{"content": "  ", "status": "pending"}])

    def test_rejects_unknown_status(self, store):
        with pytest.raises(ValueError, match="unknown status"):
            store.write([{"content": "x", "status": "doing"}])

    def test_rejects_oversized_list(self, store):
        with pytest.raises(ValueError, match="too many"):
            store.write([{"content": f"t{i}", "status": "pending"} for i in range(101)])

    def test_atomic_write_leaves_no_tmp(self, store):
        store.write([{"content": "x", "status": "pending"}])
        assert not list(store.path.parent.glob("*.tmp"))

    def test_corrupt_file_reads_as_empty(self, store):
        store.path.parent.mkdir(parents=True, exist_ok=True)
        store.path.write_text("not json", encoding="utf-8")
        assert store.read() == []

    def test_json_file_is_utf8_chinese(self, store):
        store.write([{"content": "中文任务", "status": "pending"}])
        raw = store.path.read_text(encoding="utf-8")
        assert "中文任务" in json.loads(raw)["items"][0]["content"]


class TestRender:
    def test_checklist_marks(self, store):
        store.write([
            {"content": "done item", "status": "completed"},
            {"content": "active item", "status": "in_progress"},
            {"content": "waiting item", "status": "pending"},
        ])
        out = store.render()
        assert "[x] done item" in out
        assert "[~] active item" in out
        assert "[ ] waiting item" in out
        assert "1/3 done" in out

    def test_empty_render(self, store):
        assert store.render() == "(task list is empty)"

    def test_multiple_in_progress_flagged(self, store):
        store.write([
            {"content": "a", "status": "in_progress"},
            {"content": "b", "status": "in_progress"},
        ])
        assert "exactly one" in store.render()


class TestTools:
    def test_todo_write_returns_rendered_list(self, store):
        out = TodoWriteTool(store).forward([
            {"content": "实现功能", "status": "completed"},
            {"content": "补充测试", "status": "in_progress"},
            {"content": "写文档", "status": "pending"},
        ])
        assert "[x] 实现功能" in out
        assert "[~] 补充测试" in out
        assert "1/3" in out

    def test_todo_read_reflects_state(self, store):
        TodoWriteTool(store).forward([{"content": "唯一任务", "status": "pending"}])
        out = TodoReadTool(store).forward()
        assert "唯一任务" in out

    def test_full_replacement_semantics(self, store):
        writer = TodoWriteTool(store)
        writer.forward([{"content": "旧任务", "status": "pending"}])
        writer.forward([{"content": "新任务", "status": "pending"}])
        items = store.read()
        assert len(items) == 1 and items[0]["content"] == "新任务"

    def test_schema_contract(self):
        writer = TodoWriteTool(TodoStore("/tmp/unused"))
        assert writer.name == "todo_write"
        assert writer.inputs["todos"]["type"] == "array"
        assert TodoReadTool(TodoStore("/tmp/unused")).name == "todo_read"
