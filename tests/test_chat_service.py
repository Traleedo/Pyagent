"""Chat service tests with a scripted FakeModel (no real provider needed).

The FakeModel replays canned tool-call / final-answer behaviors through the
REAL ToolCallingAgent loop and REAL dispatcher, so the event translation under
test is the same code path the UI depends on.
"""

import json
import time

import pytest

from applications.workspace.events import (
    MESSAGE_COMPLETED,
    MESSAGE_DELTA,
    MESSAGE_STARTED,
    RUN_COMPLETED,
    RUN_STARTED,
    STEP_COMPLETED,
    STREAM_CLOSED,
    TOOL_COMPLETED,
    TOOL_FAILED,
    TOOL_STARTED,
    EventBroker,
)
from applications.workspace.services.agent_factory import AgentFactory
from applications.workspace.services.chat_service import ChatError, ChatService
from applications.workspace.services.model_factory import ModelFactory
from applications.workspace.store import WorkspaceStore

from pyagent.model.models import BaseModel
from pyagent.model.schema import (
    ChatMessage,
    ChatMessageStreamDelta,
    ChatMessageToolCallFunction,
    ChatMessageToolCallStreamDelta,
    MessageRole,
)
from pyagent.tool import Tool


# ---------------------------------------------------------------------------
# FakeModel: scripted behaviors per model call
# ---------------------------------------------------------------------------

class FakeModel(BaseModel):
    """Each script item is one model call:
    {"deltas": [...]}          → stream those content chunks, no tool call
    {"tool": (name, args)}     → stream a tool-call fragment (aggregation path)
    {"final": text}            → stream text; no tool call ends the run
    """

    def __init__(self, script: list):
        super().__init__(model_id="fake")
        self.script = list(script)
        self.calls = 0

    def _next(self):
        if self.calls >= len(self.script):
            return {"final": "脚本已耗尽"}
        item = self.script[self.calls]
        self.calls += 1
        return item

    def generate_stream(self, messages, stop_sequences=None, tools_to_call_from=None, **kwargs):
        item = self._next()
        for chunk in item.get("deltas", []):
            yield ChatMessageStreamDelta(content=chunk)
        if "tool" in item:
            name, arguments = item["tool"]
            yield ChatMessageStreamDelta(
                content=None,
                tool_calls=[ChatMessageToolCallStreamDelta(
                    index=0, id=f"call-{self.calls}", type="function",
                    function=ChatMessageToolCallFunction(name=name, arguments=json.dumps(arguments)),
                )],
            )

    def generate(self, messages, stop_sequences=None, tools_to_call_from=None, **kwargs):
        item = self._next()
        return ChatMessage(role=MessageRole.ASSISTANT, content=item.get("final", ""))


class EchoTool(Tool):
    name = "echo"
    description = "Echo back the input text."
    inputs = {"text": {"type": "string", "description": "text to echo"}}
    output_type = "string"

    def forward(self, text):
        return f"echo: {text}"


class BoomTool(Tool):
    name = "boom"
    description = "Always fails."
    inputs = {}
    output_type = "string"

    def forward(self):
        raise ValueError("boom!")


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("PYAGENT_WORKSPACE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PYAGENT_API_KEY", "test-key")  # never used: model is swapped
    root = tmp_path / "root"
    root.mkdir(parents=True)
    store = WorkspaceStore(tmp_path / "workspace.db")
    store.set_up()
    ws = store.create_workspace("w", str(root))
    agent_row = store.create_agent(ws["workspace_id"], name="tester", max_steps=5)
    session = store.create_session(ws["workspace_id"], agent_id=agent_row["agent_id"])

    broker = EventBroker()
    model_holder = {"model": None}

    def make_chat_service(script):
        model = FakeModel(script)
        model_holder["model"] = model
        factory = AgentFactory(model_factory_placeholder := ModelFactory(), load_agent_rows=lambda ids: [])
        original = factory._build

        def patched(agent_row, workspace_row, depth=0):
            agent = original(agent_row, workspace_row, depth)
            agent.model = model
            # swap in the scripted tools directly on the live registry
            from pyagent.tool import ToolRegistry

            registry = ToolRegistry()
            registry.register_tools([EchoTool(), BoomTool()])
            agent.tool_registry = registry
            agent.tools = registry.tools
            agent.tool_dispatcher.registry = registry
            return agent

        factory._build = patched
        return ChatService(store, broker, factory), model

    yield {
        "store": store, "broker": broker, "ws": ws, "agent_row": agent_row,
        "session": session, "make_chat_service": make_chat_service,
    }
    store.close()


def collect_events(broker, session_id, timeout=10, since=0):
    """Drain the replay buffer + queue until STREAM_CLOSED."""
    subscription = broker.subscribe(f"session:{session_id}", since_seq=since)
    events = []
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            event = subscription.queue.get(timeout=0.3)
        except Exception:
            if events and events[-1].event == STREAM_CLOSED:
                break
            continue
        if event is None:
            break
        events.append(event)
        if event.event == STREAM_CLOSED:
            break
    subscription.close()
    return events


def test_simple_chat_flow(env):
    service, _ = env["make_chat_service"]([
        {"deltas": ["你好", "，我是测试助手。"]},  # no tool call → this IS the final answer
    ])
    session_id = env["session"]["session_id"]
    service.chat(session_id, "打个招呼")
    events = collect_events(env["broker"], session_id)

    names = [e.event for e in events]
    assert names[0] == RUN_STARTED
    assert MESSAGE_STARTED in names and MESSAGE_DELTA in names
    assert MESSAGE_COMPLETED in names and RUN_COMPLETED in names
    assert names[-1] == STREAM_CLOSED

    text = "".join(e.data["text"] for e in events if e.event == MESSAGE_DELTA)
    assert text == "你好，我是测试助手。"

    rows = env["store"].list_messages(session_id)
    assert rows[0]["role"] == "user" and rows[0]["content"] == "打个招呼"
    final_rows = [r for r in rows if r["role"] == "assistant" and r["status"] == "done"]
    assert any("测试助手" in r["content"] for r in final_rows)
    assert not [r for r in rows if r["status"] == "streaming"]
    assert not [r for r in rows if r["status"] == "empty"]


def test_tool_call_flow_events(env):
    service, _ = env["make_chat_service"]([
        {"deltas": ["我来调用工具。"], "tool": ("echo", {"text": "hello"})},
        {"deltas": ["工具返回了，任务完成：echo 已执行。"]},  # final answer
    ])
    session_id = env["session"]["session_id"]
    service.chat(session_id, "调用 echo")
    events = collect_events(env["broker"], session_id)

    names = [e.event for e in events]
    assert TOOL_STARTED in names and TOOL_COMPLETED in names
    started = next(e for e in events if e.event == TOOL_STARTED)
    assert started.data["tool_name"] == "echo"
    assert started.data["arguments"] == {"text": "hello"}
    completed = next(e for e in events if e.event == TOOL_COMPLETED)
    assert "echo: hello" in completed.data["result_preview"]
    assert completed.data["duration_ms"] is not None

    rows = env["store"].list_messages(session_id)
    tool_rows = [r for r in rows if r["role"] == "tool"]
    assert len(tool_rows) == 1
    assert "echo: hello" in tool_rows[0]["content"]
    assert tool_rows[0]["tool_calls"][0]["name"] == "echo"
    assert tool_rows[0]["timing"]["duration_ms"] >= 0


def test_tool_failure_marks_failed_and_continues(env):
    service, _ = env["make_chat_service"]([
        {"tool": ("boom", {})},
        {"deltas": ["工具失败了，但我完成了总结。"]},
    ])
    session_id = env["session"]["session_id"]
    service.chat(session_id, "测试失败路径")
    events = collect_events(env["broker"], session_id)

    names = [e.event for e in events]
    assert TOOL_FAILED in names
    failed = next(e for e in events if e.event == TOOL_FAILED)
    assert "boom" in failed.data["error"]
    assert RUN_COMPLETED in names  # the runtime iterates after tool errors
    step_events = [e for e in events if e.event == STEP_COMPLETED]
    assert any(e.data["error"] for e in step_events)


def test_regenerate_replays_history(env):
    service, _ = env["make_chat_service"]([{"deltas": ["第一轮回答。"]}])
    session_id = env["session"]["session_id"]
    service.chat(session_id, "第一轮问题")
    first_events = collect_events(env["broker"], session_id)
    assert len(env["store"].list_messages(session_id)) == 2

    service2, _ = env["make_chat_service"]([{"deltas": ["重新生成的回答。"]}])
    service2.regenerate(session_id)
    second_events = collect_events(env["broker"], session_id,
                                   since=first_events[-1].seq if first_events else 0)
    assert any(e.event == RUN_COMPLETED for e in second_events)

    rows = env["store"].list_messages(session_id)
    assert len(rows) == 2  # tail replaced, user turn kept
    assert rows[-1]["content"] == "重新生成的回答。"

    # Regenerating the FIRST turn: no prior rows to replay; the fresh agent's
    # memory holds only the current run's steps (runtime appends TaskStep +
    # ActionStep; FinalAnswerStep is transient in stream mode).
    handle_agent = service2.agent_factory._agents[env["agent_row"]["agent_id"]]
    roles = [type(step).__name__ for step in handle_agent.memory.steps]
    assert roles == ["TaskStep", "ActionStep"]


def test_turn2_after_restart_replays_history(env):
    """Server restart = fresh agent factory. Turn 2 must still see turn 1."""
    service1, _ = env["make_chat_service"]([{"deltas": ["第一轮回答。"]}])
    session_id = env["session"]["session_id"]
    service1.chat(session_id, "第一轮问题")
    first = collect_events(env["broker"], session_id)

    # "restart": brand-new service + empty factory cache
    service2, _ = env["make_chat_service"]([{"deltas": ["第二轮回答。"]}])
    service2.chat(session_id, "第二轮问题")
    second = collect_events(env["broker"], session_id, since=first[-1].seq if first else 0)
    assert any(e.event == RUN_COMPLETED for e in second)

    handle_agent = service2.agent_factory._agents[env["agent_row"]["agent_id"]]
    roles = [type(step).__name__ for step in handle_agent.memory.steps]
    # turn1 replayed as TaskStep + ActionStep(assistant answer), then turn2's steps
    assert roles[:2] == ["TaskStep", "ActionStep"]
    assert roles.count("TaskStep") == 2

    rows = env["store"].list_messages(session_id)
    assert [r["role"] for r in rows] == ["user", "assistant", "user", "assistant"]


def test_empty_message_rejected(env):
    service, _ = env["make_chat_service"]([])
    with pytest.raises(ChatError):
        service.chat(env["session"]["session_id"], "   ")
