"""M8.1 acceptance tests: AgentRegistry + AgentTool (agent-as-tool)."""

import pytest

from pyagent.core.errors import AgentDefinitionError, ToolExecutionError
from pyagent.memory import MemoryStore
from pyagent.model.models import BaseModel
from pyagent.model.schema import ChatMessage, MessageRole
from pyagent.multi_agent import AgentRegistry, AgentTool
from pyagent.runtime.agents import ToolCallingAgent
from pyagent.tool import Tool, ToolRegistry


class FakeModel(BaseModel):
    def __init__(self, responses=None):
        super().__init__(model_id="fake-model")
        self.responses = list(responses or [])
        self.calls = 0

    def generate(self, messages, **kwargs):
        self.calls += 1
        if self.responses:
            return self.responses.pop(0)
        return ChatMessage(role=MessageRole.ASSISTANT, content="worker final answer")


class Calculator(Tool):
    name = "calculator"
    description = "Adds."
    inputs = {
        "a": {"type": "integer", "description": "a"},
        "b": {"type": "integer", "description": "b"},
    }
    output_type = "integer"

    def forward(self, a: int, b: int) -> int:
        return a + b


def make_worker(name: str, responses=None) -> ToolCallingAgent:
    return ToolCallingAgent(
        tools=[Calculator()],
        model=FakeModel(responses),
        name=name,  # explicit identity — agent_name would just be the class name
    )


class TestRegistry:
    def test_register_and_get(self):
        registry = AgentRegistry()
        worker = make_worker("researcher")
        registered = registry.register(worker, description="gathers facts")
        assert registered.name == "researcher"
        assert registry.get("researcher").agent is worker
        assert registry.get_agent("researcher") is worker
        assert registry.names() == ["researcher"]

    def test_duplicate_name_rejected(self):
        registry = AgentRegistry()
        registry.register(make_worker("researcher"))
        with pytest.raises(AgentDefinitionError, match="already registered"):
            registry.register(make_worker("researcher"))

    def test_missing_name_rejected(self):
        # An agent without an explicit name only has agent_name = class name.
        worker = ToolCallingAgent(tools=[Calculator()], model=FakeModel())
        registry = AgentRegistry()
        with pytest.raises(AgentDefinitionError, match="explicit name"):
            registry.register(worker)

    def test_non_agent_rejected(self):
        registry = AgentRegistry()
        with pytest.raises(AgentDefinitionError, match="MultiStepAgent"):
            registry.register("not an agent")

    def test_unknown_worker_rejected(self):
        registry = AgentRegistry()
        with pytest.raises(AgentDefinitionError, match="not registered"):
            registry.get("ghost")


class TestAgentTool:
    def test_worker_final_answer_is_tool_output(self):
        worker = make_worker(
            "researcher",
            [
                tool_call_msg("calculator", {"a": 2, "b": 3}),
                ChatMessage(role=MessageRole.ASSISTANT, content="the sum is 5"),
            ],
        )
        tool = AgentTool(agent=worker)
        output = tool(task="compute 2+3")
        assert output == "the sum is 5"  # the worker's FINAL ANSWER, as a string

    def test_tool_callable_through_base_call_with_sanitize(self):
        """The supervisor path calls tool(**args, sanitize_inputs_outputs=True) —
        the base __call__ must absorb it (no custom __call__ override)."""
        worker = make_worker("researcher", [ChatMessage(role=MessageRole.ASSISTANT, content="ok")])
        tool = AgentTool(agent=worker)
        output = tool(task="hello", sanitize_inputs_outputs=True)
        assert output == "ok"

    def test_inputs_contract_declared(self):
        tool = AgentTool(agent=make_worker("w"))
        assert set(tool.inputs) == {"task", "additional_args"}
        assert tool.output_type == "string"

    def test_worker_crash_becomes_tool_execution_error(self):
        class DeadWorker(ToolCallingAgent):
            pass

        worker = make_worker("dead")
        worker.model = _DeadModel()
        tool = AgentTool(agent=worker)
        with pytest.raises(ToolExecutionError, match="dead"):
            tool(task="anything")  # __call__ wraps the worker crash


class _DeadModel(BaseModel):
    def generate(self, messages, **kwargs):
        raise RuntimeError("worker model down")


def tool_call_msg(name, arguments, call_id="c1"):
    return ChatMessage(
        role=MessageRole.ASSISTANT,
        content=None,
        tool_calls=[{"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}],
    )


class TestSupervisorDispatch:
    def test_supervisor_registry_feeds_dispatch_pipeline(self, tmp_path):
        """End-to-end M8.1: worker tools go through the M2 dispatcher like any
        tool — permissions, timeouts and audit all apply."""
        memory = MemoryStore(tmp_path / "mem.db")
        memory.set_up()
        worker = make_worker(
            "researcher",
            [
                tool_call_msg("calculator", {"a": 1, "b": 2}),
                ChatMessage(role=MessageRole.ASSISTANT, content="3"),
            ],
        )
        registry = AgentRegistry()
        registry.register(worker, description="does arithmetic")

        tools = ToolRegistry()
        for tool in registry.as_tools():
            tools.register(tool)
        dispatcher_tools = ToolRegistry()
        for tool in registry.as_tools():
            dispatcher_tools.register(tool)

        # dispatch the worker tool exactly the way a supervisor loop would
        from pyagent.tool import ToolDispatcher

        dispatcher = ToolDispatcher(dispatcher_tools)
        result = dispatcher.dispatch("researcher", {"task": "compute 1+2"}, call_id="s1")
        assert result.success
        assert result.output == "3"
        memory.close()
