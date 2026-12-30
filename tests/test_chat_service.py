"""Chat service tests with a scripted FakeModel (no real provider needed).

The FakeModel replays canned tool-call / final-answer behaviors through the
REAL ToolCallingAgent loop and REAL dispatcher, so the event translation under
test is the same code path the UI depends on.
"""

import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from applications.workspace.events import (
    AGENT_HANDOFF,
    AGENT_HANDOFF_COMPLETED,
    MESSAGE_COMPLETED,
    MESSAGE_DELTA,
    MESSAGE_STARTED,
    REFLECTION,
    REPORT,
    RUN_COMPLETED,
    RUN_FAILED,
    RUN_INTERRUPTED,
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

from pyagent.memory.memory import ActionStep, FinalAnswerStep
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
        for index, (name, arguments) in enumerate(item.get("tools", [])):  # parallel batch
            yield ChatMessageStreamDelta(
                content=None,
                tool_calls=[ChatMessageToolCallStreamDelta(
                    index=index, id=f"call-{self.calls}-{index}", type="function",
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
    agent_row = store.create_agent(
        ws["workspace_id"], name="tester", max_steps=5, planning_interval=0)
    session = store.create_session(ws["workspace_id"], agent_id=agent_row["agent_id"])

    broker = EventBroker()
    model_holder = {"model": None}

    def make_chat_service(script):
        model = FakeModel(script)
        model_holder["model"] = model
        factory = AgentFactory(model_factory_placeholder := ModelFactory(), load_agent_rows=lambda ids: [])
        original = factory._build

        def patched(agent_row, workspace_row, depth=0, session_id=None):
            agent = original(agent_row, workspace_row, depth, session_id=session_id)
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


def test_parallel_batch_failure_marks_only_its_own_call_failed(env):
    """One failing call inside a parallel batch: its row says "failed" with its
    own error, the successful sibling stays "done" and still reports
    tool_completed (the batch used to fail as a whole and lose the sibling)."""
    service, _ = env["make_chat_service"]([
        {"tools": [("echo", {"text": "keep-me"}), ("boom", {})]},
        {"final": "工具失败了，但我完成了总结。"},
    ])
    session_id = env["session"]["session_id"]
    service.chat(session_id, "并行批次")
    events = collect_events(env["broker"], session_id)

    tool_rows = [r for r in env["store"].list_messages(session_id) if r["role"] == "tool"]
    by_status = {r["status"]: r for r in tool_rows}
    assert set(by_status) == {"done", "failed"}
    assert "echo: keep-me" in by_status["done"]["content"] and by_status["done"]["error_text"] is None
    assert "Error for call" in by_status["failed"]["content"]  # scoped to its own call id
    assert "boom" in by_status["failed"]["error_text"]
    assert by_status["failed"]["tool_calls"][0]["name"] == "boom"

    completed = [e for e in events if e.event == TOOL_COMPLETED]
    failed = [e for e in events if e.event == TOOL_FAILED]
    assert [e.data["tool_name"] for e in completed] == ["echo"]
    assert [e.data["tool_name"] for e in failed] == ["boom"]
    assert failed[0].data["status"] == "failed"
    assert RUN_COMPLETED in [e.event for e in events]


def test_workers_get_ascii_call_names_and_keep_their_display_names(env):
    """A bound worker is handed to the provider as a TOOL, whose name must be
    ASCII — and the presets are Chinese. That combination used to 400 on the
    very first step of every run of the agent."""
    import re

    store = env["store"]
    worker_ids = [
        store.create_agent(env["ws"]["workspace_id"], name=n, planning_interval=0)["agent_id"]
        for n in ("编码专家", "规划师")
    ]
    boss_row = store.create_agent(env["ws"]["workspace_id"], name="assistant",
                                  worker_ids=worker_ids, planning_interval=0)
    rows = {i: store.get_agent(i) for i in worker_ids}
    factory = AgentFactory(ModelFactory(), load_agent_rows=lambda wanted: [rows[i] for i in wanted])

    boss = factory._build(boss_row, env["ws"], session_id=env["session"]["session_id"])

    assert boss.name == "assistant" and boss.display_name == "assistant"
    assert [w.display_name for w in boss.managed_agents.values()] == ["编码专家", "规划师"]
    sent_names = [t.name for t in boss.tools_and_managed_agents]
    assert all(re.fullmatch(r"[A-Za-z0-9_-]+", n) for n in sent_names)
    assert len(set(sent_names)) == len(sent_names)
    assert "(编码专家)" in boss.system_prompt  # the model still sees who is who


def test_worker_call_names_read_as_roles_and_stay_unique(env):
    """The model decides whether to call a team member from its NAME: a preset
    worker is ``coder`` (not ``agent_56957835`` — bound workers were never
    called in a tracked 40-step run), two workers from one preset must not
    replace each other, and no member may shadow a real tool."""
    from applications.workspace.services.agent_factory import _agent_call_name
    from applications.workspace.services.agent_presets import get_preset, preset_create_kwargs, preset_id_of

    store = env["store"]
    ws_id = env["ws"]["workspace_id"]
    coder_a = store.create_agent(ws_id, **preset_create_kwargs(get_preset("coder")))
    reviewer_legacy = store.create_agent(  # created before preset ids were recorded
        ws_id, name="代码审阅者", instructions=get_preset("reviewer")["instructions"])
    coder_b_legacy = store.create_agent(ws_id, name="编码专家",
                                        instructions=get_preset("coder")["instructions"])
    shadow = store.create_agent(ws_id, name="task")  # would shadow the task tool
    plain = store.create_agent(ws_id, name="规划师")  # nothing ASCII to go by
    operator = store.create_agent(ws_id, name="调研·联网", config={"call_name": "webscout"})

    assert _agent_call_name(coder_a) == "coder"
    assert _agent_call_name(operator) == "webscout"
    assert _agent_call_name(plain) == f"agent_{plain['agent_id'][:8]}"
    assert preset_id_of({"name": "x", "instructions": "rewritten by the operator"}) is None

    worker_ids = [row["agent_id"] for row in
                  (coder_a, reviewer_legacy, coder_b_legacy, shadow, plain, operator)]
    boss_row = store.create_agent(ws_id, name="assistant", worker_ids=worker_ids, planning_interval=0)
    rows = {i: store.get_agent(i) for i in worker_ids}
    factory = AgentFactory(ModelFactory(), load_agent_rows=lambda wanted: [rows[i] for i in wanted])
    boss = factory._build(boss_row, env["ws"], session_id=env["session"]["session_id"])
    team = boss.managed_agents

    assert list(team) == ["coder", "reviewer", "coder_2", "task_2", f"agent_{plain['agent_id'][:8]}", "webscout"]
    assert [t.name for t in boss.tools_and_managed_agents].count("task") == 1  # the real task tool
    assert [w.display_name for w in team.values()] == ["编码专家", "代码审阅者", "编码专家", "task", "规划师", "调研·联网"]
    assert team["coder"].session_id.endswith("::coder") and team["coder_2"].session_id.endswith("::coder_2")
    assert "- coder (编码专家)" in boss.system_prompt
    assert "DELEGATED" in boss.system_prompt  # bound members are meant to be used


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
    handle_agent = next(iter(service2.agent_factory._agents.values()))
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

    handle_agent = next(iter(service2.agent_factory._agents.values()))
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


# ---------------------------------------------------------------------------
# M9 integration: stable checkpoint identity, metrics, tracing, resume
# ---------------------------------------------------------------------------

def test_runs_carry_stable_session_id_and_are_listable(env):
    service, _ = env["make_chat_service"]([{"deltas": ["回答。"]}])
    session_id = env["session"]["session_id"]
    service.chat(session_id, "问题")
    collect_events(env["broker"], session_id)

    runs = service.list_runs(session_id)
    assert runs, "checkpoint runs must exist for the chat session"
    assert all(r["session_id"] == session_id for r in runs)  # stable identity
    assert runs[0]["status"] in ("success", "max_steps_error")


def test_metrics_registry_counts_steps_and_tokens(env):
    from pyagent.observability.metrics import MetricsRegistry

    registry = MetricsRegistry()
    service, _ = env["make_chat_service"]([{"deltas": ["回答。"]}])
    # wire the registry through the factory the same way main.py does
    service.agent_factory.metrics_registry = registry
    session_id = env["session"]["session_id"]
    service.chat(session_id, "问题")
    collect_events(env["broker"], session_id)

    counters = registry.snapshot()["counters"]
    assert counters.get("model_steps_total", 0) >= 1


def test_trace_jsonl_written_per_run(env):
    service, _ = env["make_chat_service"]([{"deltas": ["回答。"]}])
    session_id = env["session"]["session_id"]
    result = service.chat(session_id, "问题")
    collect_events(env["broker"], session_id)

    # The trace file is keyed by the FRAMEWORK run id (what the runs list and
    # the UI Trace button use), not the chat-level run id.
    framework_run_id = service.list_runs(session_id)[0]["run_id"]
    assert framework_run_id != result["run_id"]  # chat id ≠ checkpoint run id
    spans = service.read_trace(session_id, framework_run_id[:16])
    kinds = [s["kind"] for s in spans]
    assert "run" in kinds and ("step" in kinds or "answer" in kinds)


def test_resume_paused_run_after_interrupt(env):
    service, _ = env["make_chat_service"]([{"deltas": ["第一部分。"]}])
    session_id = env["session"]["session_id"]
    service.chat(session_id, "长任务")
    first = collect_events(env["broker"], session_id)

    # craft a paused checkpoint run the way an interrupt would (framework save)
    from pyagent.context import View
    from pyagent.core.monitor import Timing
    from pyagent.memory.memory import TaskStep
    from pyagent.state import RunState, RunStatus

    workspace = env["store"].get_workspace(env["ws"]["workspace_id"])
    cp = service.agent_factory.checkpoint_store(workspace["root_path"])
    paused_id = "paused-run-1"
    steps = [TaskStep(task="被打断的任务")]
    cp.save_run(RunState(
        run_id=paused_id, session_id=session_id, task="被打断的任务",
        status=RunStatus.PAUSED, steps_number=1,
        steps=steps,
        context_view=View(steps=list(steps)), viewed_step_count=1,
        token_usage=None, timing=Timing(start_time=0.0), error="interrupted",
    ))
    assert any(r["run_id"] == paused_id for r in service.list_runs(session_id))

    service2, _ = env["make_chat_service"]([{"deltas": ["恢复后的回答。"]}])
    result = service2.resume(session_id)
    events = collect_events(env["broker"], session_id,
                            since=first[-1].seq if first else 0)

    assert any(e.event == "run_completed" and
               e.data.get("resumed_from") == paused_id for e in events)
    assert result["resumed_checkpoint_run"] == paused_id
    rows = env["store"].list_messages(session_id)
    assert any(r["role"] == "assistant" and "恢复后的回答" in (r["content"] or "") for r in rows)


def test_startup_sweep_marks_orphaned_runs_paused(env):
    """A previous process kill leaves RUNNING rows behind; the sweep turns
    them into PAUSED so the UI's 恢复 button reflects reality."""
    service, _ = env["make_chat_service"]([{"deltas": ["回答。"]}])
    root = env["ws"]["root_path"]
    cp = service.agent_factory.checkpoint_store(root)
    orphan_id = "orphan-run-0001"
    cp.conn.execute(
        "INSERT INTO runs(run_id, session_id, task, status, steps_number, context_view,"
        " viewed_step_count, token_usage, timing, error, created_at)"
        " VALUES(?,?,?,?,?,?,?,?,?,?,?)",
        (orphan_id, "some-session", "被进程重启杀掉的运行", "running", 2, "{}", 0, "{}", "{}", None, 0.0),
    )
    cp.conn.commit()

    service.pause_orphaned_runs()

    status = cp.conn.execute("SELECT status FROM runs WHERE run_id=?", (orphan_id,)).fetchone()[0]
    assert status == "paused"


def test_replay_prior_turns_includes_tool_actions(env):
    """Rebuilt agents must remember WHAT they did (files written, commands
    run) — dropping actions made follow-ups restart the whole plan."""
    service, _ = env["make_chat_service"]([{"deltas": ["回答。"]}])
    session_id = env["session"]["session_id"]
    env["store"].append_message(session_id, "user", content="建一个用户服务")
    env["store"].append_message(session_id, "tool",
                                content="Wrote 3880 characters to app/services/user_service.py",
                                tool_calls=[{"name": "write_file", "arguments": {}}],
                                tool_call_id="c1")
    env["store"].append_message(session_id, "assistant", content="已完成 service 层。")
    agent = env["make_chat_service"]([])[0].agent_factory._build(
        env["agent_row"], env["ws"], 0, session_id=session_id)

    service2 = env["make_chat_service"]([])[0]
    service2._replay_prior_turns(agent, session_id, before_seq=999)

    from pyagent.memory.memory import ActionStep, TaskStep
    kinds = [type(s).__name__ for s in agent.memory.steps]
    assert kinds == ["TaskStep", "ActionStep", "ActionStep"]
    obs_step = agent.memory.steps[1]
    assert "write_file" in (obs_step.observations or "")
    assert "Wrote 3880 characters" in (obs_step.observations or "")
    final_step = agent.memory.steps[2]
    assert final_step.is_final_answer and "service 层" in final_step.model_output


# ---------------------------------------------------------------------------
# multi-agent delegation: a worker / sub-agent must actually run, be VISIBLE
# step by step, leave a trace, and never mix its checkpoint runs into the
# parent's. (The bound-worker path used to 400 on the first step and had no
# test at all.)
# ---------------------------------------------------------------------------

def build_service(env, script=None, model=None):
    """A ChatService whose agents keep the factory-built tool set (shell, task,
    bound workers) — only the model is scripted, and ONE script drives every
    agent in the tree in call order."""
    store = env["store"]

    def load_rows(ids):
        rows = [store.get_agent(i) for i in ids]
        return [row for row in rows if row]

    model = model or FakeModel(script)
    factory = AgentFactory(ModelFactory(), load_agent_rows=load_rows)
    original = factory._build

    def patched(agent_row, workspace_row, depth=0, session_id=None, allowed_tools=None):
        agent = original(agent_row, workspace_row, depth, session_id=session_id, allowed_tools=allowed_tools)
        agent.model = model
        return agent

    factory._build = patched
    return ChatService(store, env["broker"], factory)


def _span_text(events):
    return "".join(e.data.get("text") or "" for e in events if e.event == MESSAGE_DELTA)


class _ProviderDiesModel(BaseModel):
    """First call: a real tool call (a step gets checkpointed); then the
    provider dies mid-run — a 400/5xx, a dropped connection, a crashed worker."""

    def __init__(self):
        super().__init__(model_id="fake-model")
        self.calls = 0

    def generate_stream(self, messages, stop_sequences=None, tools_to_call_from=None, **kwargs):
        self.calls += 1
        if self.calls > 1:
            raise RuntimeError("Error code: 502 - provider exploded")
        yield ChatMessageStreamDelta(
            content=None,
            tool_calls=[ChatMessageToolCallStreamDelta(
                index=0, id="call-1", type="function",
                function=ChatMessageToolCallFunction(name="shell", arguments=json.dumps({"command": "cd"})),
            )],
        )

    def generate(self, messages, **kwargs):
        raise AssertionError("stream mode expected")


def test_a_crashed_run_is_paused_with_its_error_not_left_running(env):
    """An exception that killed the run used to leave the checkpoint row
    RUNNING: nothing was running, yet the runs panel read "still going" until
    the next restart's orphan sweep. The row must say PAUSED — with the error
    kept on it — right away, and remain resumable once the cause is fixed."""
    store = env["store"]
    row = store.create_agent(env["ws"]["workspace_id"], name="assistant", planning_interval=0)
    session_id = store.create_session(env["ws"]["workspace_id"], agent_id=row["agent_id"])["session_id"]
    service = build_service(env, model=_ProviderDiesModel())
    service.chat(session_id, "做点事")
    events = collect_events(env["broker"], session_id)

    assert any(e.event == "run_failed" and "provider exploded" in e.data.get("error", "")
               for e in events), [e.event for e in events]
    runs = service.list_runs(session_id)
    assert [r["status"] for r in runs] == ["paused"]  # was: "running", forever
    assert runs[0]["resumable"] is True
    saved = service._checkpoint_store(env["ws"]).get(runs[0]["run_id"])
    assert saved.status.value == "paused"
    assert "provider exploded" in (saved.error or "")


class _InterruptedByStopModel(_ProviderDiesModel):
    """Second call raises the way a stop does (the model proxy's abort)."""

    def generate_stream(self, messages, stop_sequences=None, tools_to_call_from=None, **kwargs):
        self.calls += 1
        if self.calls > 1:
            raise RuntimeError("Agent interrupted.")
        yield ChatMessageStreamDelta(
            content=None,
            tool_calls=[ChatMessageToolCallStreamDelta(
                index=0, id="call-1", type="function",
                function=ChatMessageToolCallFunction(name="shell", arguments=json.dumps({"command": "cd"})),
            )],
        )


def test_failure_handler_survives_a_broken_bookkeeping_step(env, monkeypatch):
    """One failing bookkeeping step used to abort the whole failure handler:
    no terminal event was published and the checkpoint row stayed RUNNING for
    a run that had died (tracked session: an orphan ``running`` row next to the
    run that replaced it). The durable state comes first, the terminal event
    always follows, and a broken step skips instead of stopping the rest."""
    from applications.workspace.services import chat_service as module

    store = env["store"]

    def broken_close_row(self, *args, **kwargs):
        if kwargs.get("force_status"):  # the failure handler's call; normal rows still close
            raise RuntimeError("database is locked")
        return real_close_row(self, *args, **kwargs)

    real_close_row = module._RunState.close_row
    monkeypatch.setattr(module._RunState, "close_row", broken_close_row)
    for model, expected_event, expected_error in (
        (_ProviderDiesModel(), RUN_FAILED, "provider exploded"),
        (_InterruptedByStopModel(), RUN_INTERRUPTED, "interrupted"),
    ):
        row = store.create_agent(env["ws"]["workspace_id"], name="assistant", planning_interval=0)
        session_id = store.create_session(env["ws"]["workspace_id"], agent_id=row["agent_id"])["session_id"]
        build_service(env, model=model).chat(session_id, "做点事")
        events = collect_events(env["broker"], session_id)

        assert [e.event for e in events][-2:] == [expected_event, STREAM_CLOSED]
        runs = service_runs(env, session_id)
        assert [r["status"] for r in runs] == ["paused"]  # never a dangling RUNNING row
        saved = env_service(env)._checkpoint_store(env["ws"]).get(runs[0]["run_id"])
        assert expected_error in (saved.error or "")


def service_runs(env, session_id):
    return env_service(env).list_runs(session_id)


def env_service(env):
    store = env["store"]
    return ChatService(store, env["broker"], AgentFactory(
        ModelFactory(), load_agent_rows=lambda ids: [r for r in (store.get_agent(i) for i in ids) if r]))


def test_regenerate_replays_every_earlier_turn(env):
    """The tail is re-run after the LAST user turn. Its seq used to be taken
    from the FIRST user row, so a regenerated 2nd turn replayed nothing and
    started from empty memory (tracked session: the coordinator re-planned a
    half-finished project as if it had never heard of it)."""
    store = env["store"]
    session_id = env["session"]["session_id"]
    for role, text in (("user", "第一问"), ("assistant", "第一答：项目叫 demo。"), ("user", "第二问")):
        store.append_message(session_id, role, content=text)
    last_user_seq = store.append_message(  # regenerated away below
        session_id, "assistant", content="第二答（待重生成）")["seq"] - 1

    service, _ = env["make_chat_service"]([{"deltas": ["重新生成的回答。"]}])
    replays = []
    original = service._replay_prior_turns
    service._replay_prior_turns = (
        lambda agent, sid, before_seq=0: (replays.append((before_seq, agent)),
                                          original(agent, sid, before_seq=before_seq)))
    service.regenerate(session_id)
    collect_events(env["broker"], session_id)

    before_seq, agent = replays[0]
    assert before_seq == last_user_seq == 3        # the LAST user turn, not the first
    replayed = " ".join(str(getattr(s, "model_output", "") or "") for s in agent.memory.steps)
    assert "demo" in replayed                      # the first turn is still in memory
    assert [r["content"] for r in env["store"].list_messages(session_id)][:4] == [
        "第一问", "第一答：项目叫 demo。", "第二问", "重新生成的回答。"]


def test_announce_only_reply_costs_no_step(env):
    """End to end through the workbench agent: "现在我来调用 echo。" with no
    tool call is re-prompted inside its step instead of ending the step as an
    error (each such reply used to burn one of max_steps)."""
    service, _ = env["make_chat_service"]([
        {"deltas": ["现在我来调用 echo。"]},
        {"tool": ("echo", {"text": "hi"})},
        {"deltas": ["已完成：echo 返回了 hi。"]},
    ])
    session_id = env["session"]["session_id"]
    service.chat(session_id, "调用 echo")
    events = collect_events(env["broker"], session_id)

    steps = [e for e in events if e.event == "step_completed"]
    assert len(steps) == 2                           # tool step + answer (was 3)
    assert not [e for e in steps if e.data.get("error")]
    assert any(e.event == "tool_completed" and e.data.get("tool_name") == "echo" for e in events)
    assert any(e.event == RUN_COMPLETED for e in events)


# ---------------------------------------------------------------------------
# what a delegation hands back to the caller
# ---------------------------------------------------------------------------

class _SpentWorker:
    """A member whose last action step is its budget's last and is not a final
    answer — it was stopped by max_steps, not finished."""

    display_name = "编码专家"
    max_steps = 2
    checkpoint_store = None

    def __init__(self, finished=False):
        from pyagent.core.monitor import Timing

        step = ActionStep(step_number=2, timing=Timing(start_time=0.0),
                          model_output="all done" if finished else "Calling tools: [{'name': 'write_file'…",
                          is_final_answer=finished)
        self.memory = SimpleNamespace(steps=[step])

    def run(self, task, additional_args=None, reset=True, stream=True, return_full_result=True):
        yield FinalAnswerStep("Calling tools: [{'name': 'write_file', …" if not self.memory.steps[0].is_final_answer
                              else "all done")


def test_a_member_that_ran_out_of_steps_is_reported_as_not_finished(tmp_path):
    """The caller used to get only the summary the member was forced to give —
    sometimes literally a "Calling tools: [...]" draft — and read it as a
    report ("the coder is mid-work"), then kept polling instead of re-delegating."""
    from applications.workspace.services.delegation import DelegationRunner

    out = DelegationRunner(tmp_path)(_SpentWorker(), "实现 minigit")
    assert out.startswith(
        "[NOT FINISHED] Team member '编码专家' ran out of its step budget (2 steps); "
        "the text below is only the mid-task summary it was forced to give.")
    assert "smaller task" in out and "Calling tools" in out


def test_a_finished_member_answer_is_returned_unchanged(tmp_path):
    from applications.workspace.services.delegation import DelegationRunner

    assert DelegationRunner(tmp_path)(_SpentWorker(finished=True), "x") == "all done"


def test_worker_delegation_runs_streams_its_steps_and_links_its_trace(env):
    from applications.workspace.services.agent_factory import _agent_call_name
    from pyagent.memory.memory import ActionStep

    store = env["store"]
    worker_id = store.create_agent(env["ws"]["workspace_id"], name="编码专家", planning_interval=0)["agent_id"]
    boss_row = store.create_agent(env["ws"]["workspace_id"], name="assistant",
                                  worker_ids=[worker_id], planning_interval=0)
    session_id = store.create_session(env["ws"]["workspace_id"], agent_id=boss_row["agent_id"])["session_id"]
    call_name = _agent_call_name(store.get_agent(worker_id))
    script = [
        {"tool": (call_name, {"task": "报告当前目录"})},   # the boss delegates
        {"tool": ("shell", {"command": "cd"})},             # worker step: one real tool call
        {"deltas": ["子任务已完成。"]},                       # worker's final answer
        {"deltas": ["全部完成。"]},                           # the boss wraps up
    ]
    service = build_service(env, script)

    service.chat(session_id, "派给编码专家")
    events = collect_events(env["broker"], session_id)
    boss = next(iter(service.agent_factory._agents.values()))
    worker = boss.managed_agents[call_name]
    delegation_run_id = worker.current_run_id

    # The delegation itself: handoff card, then the worker's answer as its result.
    handoff = next(e for e in events if e.event == AGENT_HANDOFF)
    assert handoff.data["tool_name"] == call_name and handoff.data["display_name"] == "编码专家"
    completed = next(e for e in events if e.event == AGENT_HANDOFF_COMPLETED)
    assert "子任务已完成" in completed.data["result_preview"]
    assert completed.data["delegation_run_id"] == delegation_run_id  # links the card to its trace

    # The worker's own tool call is streamed as a NESTED step while it happens.
    started = next(e for e in events if e.event == TOOL_STARTED)
    assert started.data["tool_name"] == "shell" and started.data["owner"] == "编码专家"
    assert started.data["nested"] is True
    nested_done = next(e for e in events if e.event == TOOL_COMPLETED and e.data.get("owner"))
    assert nested_done.data["call_id"] == started.data["call_id"]
    assert _span_text(events) == "全部完成。"  # the worker's own text is not re-streamed

    # Durable rows carry the same labels (history replay == live view).
    rows = env["store"].list_messages(session_id)
    tool_rows = [r for r in rows if r["role"] == "tool"]
    assert len(tool_rows) == 2 and all(r["status"] == "done" for r in tool_rows)
    nested = next(r for r in tool_rows if r["tool_calls"][0]["name"] == "shell")
    assert nested["tool_calls"][0]["owner"] == "编码专家" and nested["tool_call_id"] == started.data["call_id"]
    delegation = next(r for r in tool_rows if r["tool_calls"][0]["name"] == call_name)
    assert delegation["tool_calls"][0]["delegation_run_id"] == delegation_run_id

    # Auditable: one trace file, keyed by the framework run id the card links to.
    root = Path(env["ws"]["root_path"])
    trace = root / ".pyagent" / "traces" / f"{delegation_run_id[:16]}.jsonl"
    assert trace.exists() and "子任务已完成" in trace.read_text(encoding="utf-8")

    # Checkpoint identity: the worker runs in its own namespace, so the
    # session's run list (and resume) only ever sees the boss's own runs; and
    # its run row is terminal (SUCCESS), not a crash-ambiguous RUNNING.
    assert worker.session_id == f"{session_id}::{call_name}"
    cp = service.agent_factory.checkpoint_store(root)
    own_runs = cp.list_runs(session_id=session_id)
    assert own_runs and all(r["session_id"] == session_id for r in own_runs)
    worker_runs = cp.list_runs(session_id=worker.session_id)
    assert [(r["run_id"], r["status"]) for r in worker_runs] == [(delegation_run_id, "success")]

    # The per-delegation trace collector is detached again: the worker instance
    # outlives the delegation and must not keep writing into a finished trace.
    leftovers = [cb for cbs in worker.step_callbacks._callbacks.values() for cb in cbs
                 if getattr(cb, "__name__", "") == "on_step"]
    assert leftovers == []
    assert any(isinstance(s, ActionStep) for s in worker.memory.steps)


def test_task_subagent_runs_in_its_own_checkpoint_namespace(env):
    """``task`` children used to inherit the parent's checkpoint identity, so
    "恢复运行" could resume a sub-agent's subtask as if it were the main task."""
    session_id = env["session"]["session_id"]
    script = [
        {"tool": ("task", {"description": "explore", "prompt": "报告当前目录"})},
        {"tool": ("shell", {"command": "cd"})},   # the child's own step
        {"deltas": ["根目录已报告。"]},               # child's final answer
        {"deltas": ["已完成。"]},                     # parent's final answer
    ]
    service = build_service(env, script)

    service.chat(session_id, "派一个子 agent")
    events = collect_events(env["broker"], session_id)
    assert RUN_COMPLETED in [e.event for e in events]

    cp = service.agent_factory.checkpoint_store(Path(env["ws"]["root_path"]))
    child = next(r for r in cp.list_runs() if r["session_id"] == f"{session_id}::subagent-0")
    assert child["status"] == "success"
    own_runs = service.list_runs(session_id)
    assert own_runs and all(r["session_id"] == session_id for r in own_runs)
    assert child["run_id"] not in [r["run_id"] for r in own_runs]

    # streamed like a worker delegation, and linked to the child's trace
    # (the first tool_started is the parent's own ``task`` call)
    started = next(e for e in events if e.event == TOOL_STARTED and e.data.get("owner"))
    assert started.data["tool_name"] == "shell" and started.data["owner"] == "tester"
    assert started.data["nested"] is True
    completed = next(e for e in events if e.event == TOOL_COMPLETED and e.data.get("owner"))
    assert completed.data["call_id"] == started.data["call_id"]
    task_done = next(e for e in events if e.event == TOOL_COMPLETED and e.data["tool_name"] == "task")
    assert task_done.data["delegation_run_id"] == child["run_id"]
    assert "根目录已报告" in task_done.data["result_preview"]


def test_reflection_and_report_events(env):
    """StepPolicy 反思/汇报步骤 → reflection / progress_report 事件（GUI 卡片数据源）。"""
    from pyagent.runtime.agents import StepPolicy

    service, _ = env["make_chat_service"]([
        {"tools": [("echo", {"text": "a"})]},                          # r1
        {"tools": [("boom", {})]},                                     # r2 出错 → 反思触发
        {"final": '{"on_track": true, "issues": ["boom failed"], "verify_needed": false,'
                  ' "verify_actions": [], "need_replan": false}'},      # r3 反思（元调用）
        {"tools": [("echo", {"text": "b"})]},                          # r3 动作
        {"final": "进度：两步完成，一次报错已恢复"},                        # r4 汇报（元调用）
        {"final": "全部完成"},                                          # r4 草稿 → 交卷反弹
        {"final": '{"on_track": true, "issues": [], "verify_needed": false,'
                  ' "verify_actions": [], "need_replan": false}'},      # r5 反思（元调用）
        {"final": "全部完成"},                                          # r5 最终答案
    ])
    factory = service.agent_factory
    inner = factory._build

    def patched(agent_row, workspace_row, depth=0, session_id=None):
        agent = inner(agent_row, workspace_row, depth, session_id=session_id)
        agent.policy = StepPolicy(reflect=True, reflect_on_errors=1, report_interval=3)
        return agent

    factory._build = patched
    session_id = env["session"]["session_id"]
    service.chat(session_id, "触发反思与汇报")
    events = collect_events(env["broker"], session_id)

    names = [e.event for e in events]
    assert REFLECTION in names and REPORT in names
    report = next(e for e in events if e.event == REPORT)
    assert "进度" in report.data["report"]
    reflections = [e for e in events if e.event == REFLECTION]
    assert len(reflections) == 2
    assert reflections[0].data["reflection"]["on_track"] is True
    assert names[-1] == STREAM_CLOSED
