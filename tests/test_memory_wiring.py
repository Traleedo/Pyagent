"""M7.4 acceptance tests: memory tools + CodingAgent wiring (injection/extraction/trim)."""

import sqlite3

import pytest

from applications.coding_agent.agent import CodingAgent, build_coding_agent
from pyagent.core.errors import ToolExecutionError
from pyagent.memory import MemoryStore, MemoryAddTool, MemoryForgetTool, MemorySearchTool
from pyagent.model.models import BaseModel
from pyagent.model.schema import ChatMessage, MessageRole


class FakeModel(BaseModel):
    def __init__(self, responses=None):
        super().__init__(model_id="fake-model")
        self.responses = list(responses or [])
        self.calls = 0
        self.last_messages = None

    def generate(self, messages, **kwargs):
        self.calls += 1
        self.last_messages = messages
        if self.responses:
            return self.responses.pop(0)
        return ChatMessage(role=MessageRole.ASSISTANT, content="fallback final answer")


@pytest.fixture()
def workspace(tmp_path):
    ws = tmp_path / "ws"
    (ws / "src").mkdir(parents=True)
    return ws


@pytest.fixture()
def store(tmp_path):
    s = MemoryStore(tmp_path / ".pyagent" / "memory.db", workspace_root=tmp_path)
    s.set_up()
    yield s
    s.close()


class TestMemoryTools:
    def test_add_search_forget_roundtrip(self, store):
        add = MemoryAddTool(store)
        search = MemorySearchTool(store)
        forget = MemoryForgetTool(store)

        assert "Saved" in add(title="test command", content="python -m pytest -q")
        hits = search("pytest")
        assert "test command" in hits
        memory_id = store.get("test command", scope="project").memory_id
        assert "Forgot" in forget(memory_id)
        assert "No matching memories." in search("pytest")

    def test_add_upserts_same_title(self, store):
        add = MemoryAddTool(store)
        add(title="runner", content="v1")
        add(title="runner", content="v2")
        entries = store.list(scope="project")
        assert len(entries) == 1 and entries[0].content == "v2"

    def test_read_only_memory_protection_surfaces_as_tool_error(self, store):
        store.add("project", "operator rule", "never touch .git", read_only=True)
        forget = MemoryForgetTool(store)
        with pytest.raises(ToolExecutionError, match="read-only"):
            forget(store.get("operator rule", scope="project").memory_id)


class TestCodingAgentMemoryWiring:
    def test_factory_registers_memory_tools(self, workspace, store):
        agent = build_coding_agent(workspace, FakeModel(), memory_store=store)
        assert isinstance(agent, CodingAgent)
        assert {"memory_add", "memory_search", "memory_forget"} <= set(agent.tools)

    def test_memories_injected_into_system_prompt(self, workspace, store):
        store.add("project", "test command", "python -m pytest -q")
        agent = build_coding_agent(workspace, FakeModel(), memory_store=store)
        # Fresh render on access — the injected block is in the prompt the
        # model will see this run.
        assert "### test command" in agent.system_prompt
        assert "python -m pytest -q" in agent.system_prompt

    def test_no_memory_store_keeps_prompt_clean(self, workspace):
        agent = build_coding_agent(workspace, FakeModel())
        assert "## Long-term memory" not in agent.system_prompt


class TestAutoExtraction:
    def test_run_extracts_durable_facts(self, workspace, store):
        model = FakeModel(
            [
                ChatMessage(role=MessageRole.ASSISTANT, content="done fixing"),
                ChatMessage(role=MessageRole.ASSISTANT, content="- test command: python -m pytest -q"),
            ]
        )
        agent = build_coding_agent(workspace, model, memory_store=store)
        output = agent.run(task="fix the bug")
        assert output == "done fixing"
        entry = store.get("test command", scope="project")
        assert entry is not None and "python -m pytest -q" in entry.content

    def test_extraction_none_stores_nothing(self, workspace, store):
        model = FakeModel(
            [
                ChatMessage(role=MessageRole.ASSISTANT, content="done"),
                ChatMessage(role=MessageRole.ASSISTANT, content="NONE"),
            ]
        )
        agent = build_coding_agent(workspace, model, memory_store=store)
        agent.run(task="nothing to learn")
        assert store.list(scope="project") == []

    def test_extraction_failure_never_poisons_result(self, workspace, store):
        class ExplodingExtractor(FakeModel):
            def generate(self, messages, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    return ChatMessage(role=MessageRole.ASSISTANT, content="done")
                raise RuntimeError("extraction model down")

        agent = build_coding_agent(workspace, ExplodingExtractor(), memory_store=store)
        assert agent.run(task="still succeeds") == "done"  # best-effort extraction
        assert len(store.list(scope="project")) == 0

    def test_trim_caps_project_memories(self, workspace, store):
        for i in range(4):
            store.add("project", f"memo {i}", f"content {i}")
        model = FakeModel(
            [
                ChatMessage(role=MessageRole.ASSISTANT, content="done"),
                ChatMessage(role=MessageRole.ASSISTANT, content="- fresh lesson: newest wins"),
            ]
        )
        agent = build_coding_agent(workspace, model, memory_store=store, memory_max_entries=3)
        agent.run(task="add one")

        titles = [e.title for e in store.list(scope="project")]
        assert len(titles) == 3
        assert "fresh lesson" in titles          # newest kept
        assert "memo 0" not in titles            # oldest dropped

    def test_auto_extract_disabled(self, workspace, store):
        model = FakeModel(
            [
                ChatMessage(role=MessageRole.ASSISTANT, content="done"),
                ChatMessage(role=MessageRole.ASSISTANT, content="- would be: extracted"),
            ]
        )
        agent = build_coding_agent(
            workspace, model, memory_store=store, auto_extract_memories=False
        )
        agent.run(task="no auto")
        assert store.list(scope="project") == []


class TestBlackboard:
    """M8.3: workers sharing one MemoryStore form a blackboard — facts written
    by worker A are visible to a FRESH worker B (process-boundary simulation)."""

    def test_fact_written_by_worker_a_visible_to_worker_b(self, workspace, tmp_path):
        shared = MemoryStore(tmp_path / "blackboard.db")
        shared.set_up()

        def tool_call(name, arguments, call_id="c1"):
            return ChatMessage(
                role=MessageRole.ASSISTANT,
                content=None,
                tool_calls=[{"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}],
            )

        # Worker A discovers a fact and records it on the blackboard.
        model_a = FakeModel(
            [
                tool_call(
                    "memory_add",
                    {"title": "api shape", "content": "the API returns paginated lists"},
                    call_id="m1",
                ),
                ChatMessage(role=MessageRole.ASSISTANT, content="fact recorded"),
            ]
        )
        agent_a = build_coding_agent(
            workspace, model_a, memory_store=shared,
            tools_whitelist={"memory_add", "memory_search", "memory_forget"},
        )
        agent_a.run(task="record what you learned")

        # Worker B is a FRESH instance over the same store (new process).
        model_b = FakeModel([ChatMessage(role=MessageRole.ASSISTANT, content="acknowledged")])
        agent_b = build_coding_agent(
            workspace, model_b, memory_store=shared,
            tools_whitelist={"memory_add", "memory_search", "memory_forget"},
        )
        injected = agent_b.system_prompt
        assert "### api shape" in injected
        assert "paginated lists" in injected  # B knows it without being told

    def test_tools_whitelist_reduces_worker_surface(self, workspace):
        agent = build_coding_agent(
            workspace, FakeModel(),
            tools_whitelist={"read_file", "grep"},
        )
        assert set(agent.tools) == {"read_file", "grep"}
