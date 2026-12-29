"""Workflow service tests: compile/validate, frozen instances, execution of
every node type against real runtime pieces (FakeModel-driven agent, plugin
registry tools), human-input pause, stop + resume."""

import json
import time

import pytest

from applications.workspace.events import (
    NODE_COMPLETED,
    NODE_FAILED,
    NODE_STARTED,
    RUN_INTERRUPTED,
    STREAM_CLOSED,
    WAITING_INPUT,
    WORKFLOW_COMPLETED,
    WORKFLOW_FAILED,
    WORKFLOW_STARTED,
    EventBroker,
    execution_channel,
)
from applications.workspace.services.agent_factory import AgentFactory
from applications.workspace.services.chat_service import ChatService
from applications.workspace.services.model_factory import ModelFactory
from applications.workspace.services.plugin_service import PluginService
from applications.workspace.services.workflow_service import (
    NodeFailure,
    WorkflowError,
    WorkflowService,
    compile_graph,
)
from applications.workspace.store import WorkspaceStore

from pyagent.model.models import BaseModel
from pyagent.model.schema import ChatMessage, ChatMessageStreamDelta, MessageRole
from pyagent.tool import Tool, ToolRegistry


class FakeModel(BaseModel):
    def __init__(self):
        super().__init__(model_id="fake")

    def generate_stream(self, messages, **kwargs):
        yield ChatMessageStreamDelta(content="LLM 直连结果")

    def generate(self, messages, **kwargs):
        return ChatMessage(role=MessageRole.ASSISTANT, content="LLM 直连结果")


class EchoTool(Tool):
    name = "echo"
    description = "echo"
    inputs = {"text": {"type": "string", "description": "text"}}
    output_type = "string"

    def forward(self, text):
        return f"echo: {text}"


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("PYAGENT_WORKSPACE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PYAGENT_API_KEY", "test-key")
    root = tmp_path / "root"
    root.mkdir(parents=True)
    store = WorkspaceStore(tmp_path / "workspace.db")
    store.set_up()
    ws = store.create_workspace("w", str(root))
    broker = EventBroker()

    plugin_service = PluginService(store)
    model_factory = ModelFactory()
    model_factory.get = lambda model_id=None, **kwargs: FakeModel()  # no real provider in tests
    agent_factory = AgentFactory(model_factory, load_agent_rows=lambda ids: [],
                                 plugin_service=plugin_service)
    original = agent_factory._build

    def patched(agent_row, workspace_row, depth=0, session_id=None):
        agent = original(agent_row, workspace_row, depth)
        agent.model = FakeModel()
        registry = ToolRegistry()
        registry.register_tools([EchoTool()])
        agent.tool_registry = registry
        agent.tools = registry.tools
        agent.tool_dispatcher.registry = registry
        return agent

    agent_factory._build = patched

    service = WorkflowService(store, broker, agent_factory=agent_factory,
                              plugin_service=plugin_service)
    # workflow tool nodes resolve through the plugin master registry; give the
    # tests a deterministic tool source (the executor logic under test)
    tool_registry = ToolRegistry()
    tool_registry.register_tools([EchoTool()])
    service.plugin_registry = lambda workspace_id: tool_registry
    yield {"store": store, "ws": ws, "root": root, "broker": broker, "service": service,
           "plugin_service": plugin_service}
    service.shutdown()
    store.close()


def collect(env, execution_id, since=0, timeout=15):
    events = env["store"].list_execution_events(execution_id, after_seq=since)
    return events


def wait_terminal(env, execution_id, timeout=15):
    deadline = time.time() + timeout
    while time.time() < deadline:
        row = env["store"].get_execution(execution_id)
        if row["status"] in ("success", "error", "interrupted"):
            return row
        time.sleep(0.15)
    return env["store"].get_execution(execution_id)


# ---------------------------------------------------------------------------
# compile / validate
# ---------------------------------------------------------------------------

def test_compile_rejects_bad_graphs():
    assert compile_graph({"nodes": []})["errors"]
    dup = compile_graph({"nodes": [
        {"id": "a", "type": "start", "next": ["b"]},
        {"id": "a", "type": "end", "next": []},
    ]})
    assert any("重复" in e for e in dup["errors"])

    dangling = compile_graph({"nodes": [{"id": "s", "type": "start", "next": ["ghost"]}]})
    assert any("ghost" in e for e in dangling["errors"])

    cycle = compile_graph({"nodes": [
        {"id": "s", "type": "start", "next": ["a"]},
        {"id": "a", "type": "tool", "config": {"tool_name": "x"}, "next": ["b"]},
        {"id": "b", "type": "tool", "config": {"tool_name": "x"}, "next": ["a"]},
    ]})
    assert any("环" in e for e in cycle["errors"])

    ok = compile_graph({"nodes": [
        {"id": "s", "type": "start", "next": ["e"]},
        {"id": "e", "type": "end", "next": []},
    ]})
    assert ok["errors"] == []
    assert ok["entry"] == "s"
    assert ok["levels"] == [["s"], ["e"]]


# ---------------------------------------------------------------------------
# execution
# ---------------------------------------------------------------------------

def test_pipeline_with_tool_transform_llm_condition(env):
    service = env["service"]
    ws = env["ws"]
    # make sure the builtin tool plugins are enabled so the tool node resolves
    env["plugin_service"].ensure_seeded(ws["workspace_id"])

    graph = {"nodes": [
        {"id": "start", "type": "start", "next": ["fetch"], "config": {}, "x": 0, "y": 0},
        {"id": "fetch", "type": "tool", "next": ["shape"],
         "config": {"tool_name": "echo", "arguments": {"text": "{{inputs.topic}}"}},
         "x": 0, "y": 0},
        {"id": "shape", "type": "transform", "next": ["ask"],
         "config": {"mappings": {"summary": "结果: {{outputs.fetch}}"}},
         "x": 0, "y": 0},
        {"id": "ask", "type": "llm", "next": ["branch"],
         "config": {"system": "你是总结助手", "prompt": "{{outputs.shape.summary}}"},
         "x": 0, "y": 0},
        {"id": "branch", "type": "condition", "next": ["good", "bad"],
         "config": {"when_path": "outputs.ask", "equals": "LLM 直连结果",
                    "then": "good", "otherwise": "bad"},
         "x": 0, "y": 0},
        {"id": "good", "type": "end", "next": [], "config": {}, "x": 0, "y": 0},
        {"id": "bad", "type": "transform", "next": [],
         "config": {"mappings": {"oops": "意外路径"}}, "x": 0, "y": 0},
    ]}
    definition = env["store"].create_definition(ws["workspace_id"], "demo-pipeline", graph=graph)

    instance = service.create_instance(definition["definition_id"], name="第一次运行")
    # snapshot frozen: edit the definition, instance unchanged
    env["store"].update_definition(definition["definition_id"],
                                   graph={"nodes": [{"id": "changed", "type": "start"}]})
    assert instance["definition_snapshot"]["graph"]["nodes"][0]["id"] == "start"

    run = service.start_run(instance["instance_id"], inputs={"topic": "工作流"})
    execution_id = run["execution_id"]
    row = wait_terminal(env, execution_id)

    assert row["status"] == "success", row["error_text"]
    outputs = row["outputs"]
    assert outputs["fetch"] == "echo: 工作流"          # real EchoTool via dispatcher
    assert "echo: 工作流" in outputs["shape"]["summary"]  # transform template
    assert outputs["ask"] == "LLM 直连结果"            # real model.generate path
    assert outputs["branch"] == "good"                # condition chose 'then'

    events = collect(env, execution_id)
    names = [e["event"] for e in events]
    assert names[0] == WORKFLOW_STARTED
    assert names.count(NODE_STARTED) >= 6 and names.count(NODE_COMPLETED) >= 6
    assert WORKFLOW_COMPLETED in names and names[-1] == "stream_closed"
    assert all(e["seq"] == i + 1 for i, e in enumerate(events))  # dense replayable seq


def test_agent_node_uses_real_runtime(env):
    service = env["service"]
    ws = env["ws"]
    env["plugin_service"].ensure_seeded(ws["workspace_id"])
    graph = {"nodes": [
        {"id": "start", "type": "start", "next": ["worker"], "config": {}, "x": 0, "y": 0},
        {"id": "worker", "type": "agent", "next": ["end"],
         "config": {"task": "总结 {{inputs.text}}", "max_steps": 3}, "x": 0, "y": 0},
        {"id": "end", "type": "end", "next": [], "config": {}, "x": 0, "y": 0},
    ]}
    definition = env["store"].create_definition(ws["workspace_id"], "agent-flow", graph=graph)
    instance = service.create_instance(definition["definition_id"])
    run = service.start_run(instance["instance_id"], inputs={"text": "你好"})
    row = wait_terminal(env, run["execution_id"])
    assert row["status"] == "success", row["error_text"]
    # the agent ran with the REAL runtime loop: its output is the final answer
    assert "LLM 直连结果" in str(row["outputs"]["worker"])


def test_tool_failure_fails_workflow_without_optional(env):
    service = env["service"]
    ws = env["ws"]
    env["plugin_service"].ensure_seeded(ws["workspace_id"])
    graph = {"nodes": [
        {"id": "start", "type": "start", "next": ["boom"], "config": {}, "x": 0, "y": 0},
        {"id": "boom", "type": "tool", "next": [],
         "config": {"tool_name": "no_such_tool", "arguments": {}}, "x": 0, "y": 0},
    ]}
    definition = env["store"].create_definition(ws["workspace_id"], "boom-flow", graph=graph)
    instance = service.create_instance(definition["definition_id"])
    run = service.start_run(instance["instance_id"], inputs={})
    row = wait_terminal(env, run["execution_id"])
    assert row["status"] == "error"
    assert row["error_text"]
    events = collect(env, run["execution_id"])
    assert any(e["event"] == NODE_FAILED for e in events)
    assert any(e["event"] == WORKFLOW_FAILED for e in events)


def test_human_input_pause_and_resume_via_input(env):
    service = env["service"]
    ws = env["ws"]
    graph = {"nodes": [
        {"id": "start", "type": "start", "next": ["ask"], "config": {}, "x": 0, "y": 0},
        {"id": "ask", "type": "human_input", "next": ["end"],
         "config": {"prompt": "请输入审批意见"}, "x": 0, "y": 0},
        {"id": "end", "type": "end", "next": [], "config": {}, "x": 0, "y": 0},
    ]}
    definition = env["store"].create_definition(ws["workspace_id"], "approval", graph=graph)
    instance = service.create_instance(definition["definition_id"])
    run = service.start_run(instance["instance_id"], inputs={})
    execution_id = run["execution_id"]

    deadline = time.time() + 10
    while time.time() < deadline:
        row = env["store"].get_execution(execution_id)
        if row["status"] == "waiting_input":
            break
        time.sleep(0.1)
    assert row["status"] == "waiting_input"
    assert any(e["event"] == WAITING_INPUT for e in collect(env, execution_id))

    service.provide_input(execution_id, "同意发布")
    row = wait_terminal(env, execution_id)
    assert row["status"] == "success"
    assert row["outputs"]["ask"] == "同意发布"


def test_stop_then_resume_skips_completed_nodes(env):
    service = env["service"]
    ws = env["ws"]
    env["plugin_service"].ensure_seeded(ws["workspace_id"])
    graph = {"nodes": [
        {"id": "start", "type": "start", "next": ["slow"], "config": {}, "x": 0, "y": 0},
        {"id": "slow", "type": "tool", "next": ["later"],
         "config": {"tool_name": "echo", "arguments": {"text": "one"}}, "x": 0, "y": 0},
        {"id": "later", "type": "human_input", "next": ["tail"],
         "config": {"prompt": "继续？"}, "x": 0, "y": 0},
        {"id": "tail", "type": "end", "next": [], "config": {}, "x": 0, "y": 0},
    ]}
    definition = env["store"].create_definition(ws["workspace_id"], "resumable", graph=graph)
    instance = service.create_instance(definition["definition_id"])
    run = service.start_run(instance["instance_id"], inputs={})
    execution_id = run["execution_id"]

    deadline = time.time() + 10
    while time.time() < deadline:
        row = env["store"].get_execution(execution_id)
        if row["status"] == "waiting_input":
            break
        time.sleep(0.1)

    # stop while waiting for human input → interrupted, resumable
    service.stop(execution_id)
    row = wait_terminal(env, execution_id)
    assert row["status"] == "interrupted"
    assert "slow" in row["node_states"] and row["node_states"]["slow"] == "success"

    resumed = service.resume(execution_id)
    service.provide_input(execution_id, "继续")
    row = wait_terminal(env, execution_id)
    assert row["status"] == "success", row["error_text"]
    assert row["outputs"]["slow"] == "echo: one"  # completed node NOT re-executed


def test_instance_api_level_snapshot_decoupling(env):
    store = env["store"]
    definition = store.create_definition(
        env["ws"]["workspace_id"], "flow",
        graph={"nodes": [{"id": "s", "type": "start", "next": [], "config": {}, "x": 0, "y": 0}]},
        variables=[{"name": "topic", "required": True, "default": "", "description": "主题"}],
    )
    service = env["service"]
    inst = service.create_instance(definition["definition_id"], params={"topic": "初始"})
    assert inst["definition_snapshot"]["variables"][0]["name"] == "topic"
    store.update_definition(definition["definition_id"], variables=[])
    assert store.get_instance(inst["instance_id"])["definition_snapshot"]["variables"][0]["name"] == "topic"

    with pytest.raises(WorkflowError):
        service.start_run("nonexistent-instance", inputs={})
