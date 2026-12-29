"""M2 acceptance tests: ToolRegistry / ToolDispatcher / PermissionManager / ToolExecutor.

Contract under test: ``ToolDispatcher.dispatch()`` never raises for tool-side
failures — unknown tools, invalid arguments, permission denials, timeouts and
tool exceptions all come back as a normalized ToolResult. The agent loop maps
failures onto its error model and feeds them back to the model.
"""

import time

import pytest

from pyagent.core.errors import (
    AgentToolCallError,
    AgentToolExecutionError,
    PermissionDeniedError,
    ToolDefinitionError,
)
from pyagent.model.models import BaseModel
from pyagent.model.schema import ChatMessage, MessageRole
from pyagent.runtime.agents import ToolCallingAgent
from pyagent.tool import (
    PermissionDecision,
    PermissionManager,
    Tool,
    ToolDispatcher,
    ToolExecutor,
    ToolRegistry,
    validate_tool_arguments,
)


class Adder(Tool):
    name = "adder"
    description = "Adds two numbers."
    inputs = {
        "a": {"type": "integer", "description": "First number."},
        "b": {"type": "integer", "description": "Second number."},
    }
    output_type = "integer"

    def forward(self, a: int, b: int) -> int:
        return a + b


class SearchTool(Tool):
    name = "search"
    description = "Searches."
    inputs = {
        "query": {"type": "string", "description": "Query."},
        "limit": {"type": "integer", "description": "Max results.", "optional": True},
    }
    output_type = "string"

    def forward(self, query: str, limit: int = 5) -> str:
        return f"{query}:{limit}"


class NoArg(Tool):
    name = "noop"
    description = "Does nothing."
    inputs = {}
    output_type = "string"

    def forward(self) -> str:
        return "nothing"


class ExplodingTool(Tool):
    name = "explode"
    description = "Always fails."
    inputs = {}
    output_type = "string"

    def forward(self):
        raise RuntimeError("boom")


class SlowTool(Tool):
    name = "slow"
    description = "Sleeps before answering."
    inputs = {"seconds": {"type": "number", "description": "How long to sleep."}}
    output_type = "string"

    def forward(self, seconds: float) -> str:
        time.sleep(seconds)
        return "finally"


class FakeModel(BaseModel):
    """Scripted model: returns queued responses, then a plain-text answer."""

    def __init__(self, responses=None):
        super().__init__(model_id="fake-model")
        self.responses = list(responses or [])
        self.calls = 0
        self.last_messages = None

    def generate(self, messages, stop_sequences=None, response_format=None, tools_to_call_from=None, **kwargs):
        self.calls += 1
        self.last_messages = messages
        if self.responses:
            return self.responses.pop(0)
        return ChatMessage(role=MessageRole.ASSISTANT, content="fallback final answer")


def tool_call_msg(name, arguments, call_id="call_1"):
    return ChatMessage(
        role=MessageRole.ASSISTANT,
        content=None,
        tool_calls=[
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}
        ],
    )


class TestToolRegistry:
    def test_register_and_lookup(self):
        registry = ToolRegistry()
        registry.register(Adder())
        assert "adder" in registry
        assert len(registry) == 1
        assert registry.get("adder").name == "adder"
        assert registry.names == ["adder"]

    def test_duplicate_registration_rejected(self):
        registry = ToolRegistry()
        registry.register(Adder())
        with pytest.raises(ToolDefinitionError, match="adder"):
            registry.register(Adder())

    def test_get_unknown_returns_none(self):
        assert ToolRegistry().get("ghost") is None

    def test_tool_schemas_use_openai_function_format(self):
        registry = ToolRegistry()
        registry.register(SearchTool())
        schema = registry.get_tool_schemas()[0]
        assert schema["type"] == "function"
        assert schema["function"]["name"] == "search"
        params = schema["function"]["parameters"]
        assert params["type"] == "object"
        assert params["properties"]["query"]["type"] == "string"
        # Optional inputs must not appear as required.
        assert params["required"] == ["query"]

    def test_registry_schema_matches_model_adapter_conversion(self):
        # The model layer must not import the tool layer, so the OpenAI adapter
        # keeps its own conversion. This test keeps the two implementations honest.
        registry = ToolRegistry()
        registry.register(Adder())
        registry.register(SearchTool())
        tools = sorted([Adder(), SearchTool()], key=lambda t: t.name)
        assert registry.get_tool_schemas() == [BaseModel._convert_tool_to_schema(t) for t in tools]


class TestValidateToolArguments:
    def test_missing_required_argument(self):
        with pytest.raises(ValueError):
            validate_tool_arguments(Adder(), {"a": 1})

    def test_wrong_type(self):
        with pytest.raises(TypeError):
            validate_tool_arguments(Adder(), {"a": 1, "b": "x"})

    def test_no_input_tool_rejects_positional(self):
        with pytest.raises(ValueError):
            validate_tool_arguments(NoArg(), "payload")

    def test_no_input_tool_accepts_empty_dict(self):
        validate_tool_arguments(NoArg(), {})  # must not raise

    def test_optional_argument_may_be_omitted(self):
        """Regression (real-model run): the schema marks optional inputs as
        non-required, so omitting them MUST pass validation — validation and
        schema generation share one definition of "optional"."""
        validate_tool_arguments(SearchTool(), {"query": "x"})  # limit omitted

    def test_optional_still_validated_when_present(self):
        with pytest.raises(TypeError):
            validate_tool_arguments(SearchTool(), {"query": "x", "limit": "many"})


class TestPermissionManager:
    def test_default_allows(self):
        pm = PermissionManager()
        assert pm.check("adder", Adder(), {}) is PermissionDecision.ALLOW

    def test_default_can_be_deny(self):
        pm = PermissionManager(default=PermissionDecision.DENY)
        assert pm.check("adder", Adder(), {}) is PermissionDecision.DENY

    def test_deny_rule(self):
        pm = PermissionManager()
        pm.deny("adder")
        assert pm.check("adder", Adder(), {}) is PermissionDecision.DENY

    def test_first_matching_rule_wins(self):
        pm = PermissionManager()
        pm.deny("adder")
        pm.allow("adder")
        assert pm.check("adder", Adder(), {}) is PermissionDecision.DENY

    def test_callable_matcher_inspects_arguments(self):
        pm = PermissionManager()
        pm.add_rule(
            lambda name, tool, args: name == "slow" and args.get("seconds", 0) > 5,
            PermissionDecision.DENY,
        )
        assert pm.check("slow", SlowTool(), {"seconds": 10}) is PermissionDecision.DENY
        assert pm.check("slow", SlowTool(), {"seconds": 1}) is PermissionDecision.ALLOW

    def test_approval_handler_is_consulted(self):
        asked = []

        def handler(tool_name, tool, arguments):
            asked.append((tool_name, arguments))
            return arguments.get("a", 0) < 10

        pm = PermissionManager(approval_handler=handler)
        pm.require_approval("adder")
        assert pm.request_approval("adder", Adder(), {"a": 1}) is True
        assert pm.request_approval("adder", Adder(), {"a": 99}) is False
        assert asked == [("adder", {"a": 1}), ("adder", {"a": 99})]

    def test_missing_approval_handler_fails_closed(self):
        pm = PermissionManager()  # no handler configured
        pm.require_approval("adder")
        assert pm.request_approval("adder", Adder(), {}) is False


class TestToolExecutor:
    def test_success_result_carries_output_and_metadata(self):
        executor = ToolExecutor()
        result = executor.execute(Adder(), {"a": 2, "b": 3}, call_id="c1")
        assert result.success
        assert result.output == 5
        assert result.error is None
        assert result.timed_out is False
        assert result.tool_name == "adder"
        assert result.call_id == "c1"
        assert result.duration is not None and result.duration >= 0

    def test_tool_exception_normalized_into_result(self):
        executor = ToolExecutor()
        result = executor.execute(ExplodingTool(), {}, call_id="c2")
        assert not result.success
        assert isinstance(result.error, AgentToolExecutionError)
        assert "boom" in str(result.error)

    def test_timeout_is_enforced_and_flagged(self):
        executor = ToolExecutor(timeout=0.05)
        result = executor.execute(SlowTool(), {"seconds": 0.3}, call_id="c3")
        assert not result.success
        assert result.timed_out is True
        assert isinstance(result.error, AgentToolExecutionError)
        assert "timed out" in str(result.error)

    def test_tool_can_declare_its_own_execution_timeout(self):
        """A sub-agent delegation is a whole agent run: it must not die on the
        executor's default just because that default fits quick tools."""
        class PatientTool(SlowTool):
            name = "patient"
            execution_timeout = 5.0

        executor = ToolExecutor(timeout=0.05)  # the default would kill SlowTool
        result = executor.execute(PatientTool(), {"seconds": 0.3}, call_id="c4")
        assert result.success and result.timed_out is False


class TestToolDispatcher:
    def _dispatcher(self, permission_manager=None):
        registry = ToolRegistry()
        registry.register(Adder())
        registry.register(ExplodingTool())
        return ToolDispatcher(registry, permission_manager=permission_manager)

    def test_full_chain_success(self):
        result = self._dispatcher().dispatch("adder", {"a": 2, "b": 5}, call_id="c1")
        assert result.success and result.output == 7

    def test_unknown_tool_is_normalized_not_raised(self):
        result = self._dispatcher().dispatch("ghost", {}, call_id="c2")
        assert not result.success
        assert isinstance(result.error, AgentToolExecutionError)
        assert "ghost" in str(result.error)

    def test_invalid_arguments_map_to_validation_error(self):
        result = self._dispatcher().dispatch("adder", {"a": 1}, call_id="c3")  # missing b
        assert not result.success
        assert isinstance(result.error, AgentToolCallError)

    def test_denied_tool_never_reaches_forward(self):
        executed = []

        class RecordingAdder(Adder):
            def forward(self, a, b):
                executed.append((a, b))
                return a + b

        registry = ToolRegistry()
        registry.register(RecordingAdder())
        pm = PermissionManager()
        pm.deny("adder")
        result = ToolDispatcher(registry, permission_manager=pm).dispatch("adder", {"a": 1, "b": 2}, call_id="c4")
        assert result.denied
        assert not result.success
        assert isinstance(result.error, PermissionDeniedError)
        assert executed == []  # forward was never called

    def test_needs_approval_without_handler_fails_closed(self):
        registry = ToolRegistry()
        registry.register(Adder())
        pm = PermissionManager()
        pm.require_approval("adder")
        result = ToolDispatcher(registry, permission_manager=pm).dispatch("adder", {"a": 1, "b": 2}, call_id="c5")
        assert result.denied and isinstance(result.error, PermissionDeniedError)

    def test_needs_approval_with_handler_executes_when_approved(self):
        asked = []

        def handler(tool_name, tool, arguments):
            asked.append(arguments)
            return True

        registry = ToolRegistry()
        registry.register(Adder())
        pm = PermissionManager(approval_handler=handler)
        pm.require_approval("adder")
        result = ToolDispatcher(registry, permission_manager=pm).dispatch("adder", {"a": 1, "b": 2}, call_id="c6")
        assert result.success and result.output == 3
        assert asked == [{"a": 1, "b": 2}]

    def test_execution_order_is_validate_then_permission(self):
        # Invalid arguments on a denied tool must report a validation error,
        # matching the README runtime flow (validate -> authorize -> execute).
        registry = ToolRegistry()
        registry.register(Adder())
        pm = PermissionManager()
        pm.deny("adder")
        result = ToolDispatcher(registry, permission_manager=pm).dispatch("adder", {"a": 1}, call_id="c7")
        assert not result.denied
        assert isinstance(result.error, AgentToolCallError)


class TestAgentToolRuntimeIntegration:
    """M2.4: the agent loop runs on top of the tool runtime, behavior unchanged."""

    def test_agent_wires_registry_and_dispatcher(self):
        model = FakeModel([ChatMessage(role=MessageRole.ASSISTANT, content="done")])
        agent = ToolCallingAgent(tools=[Adder()], model=model)
        assert "adder" in agent.tool_registry
        assert agent.tool_dispatcher.registry is agent.tool_registry
        assert agent.tool_dispatcher.permissions is agent.permission_manager
        agent.run(task="wiring")

    def test_permission_denial_recorded_and_fed_back_to_model(self):
        model = FakeModel(
            [
                tool_call_msg("adder", {"a": 1, "b": 2}),
                ChatMessage(role=MessageRole.ASSISTANT, content="understood, I will avoid adder"),
            ]
        )
        permissions = PermissionManager()
        permissions.deny("adder")
        agent = ToolCallingAgent(tools=[Adder()], model=model, permission_manager=permissions)

        assert agent.run(task="denied call") == "understood, I will avoid adder"
        errors = [s.error for s in agent.memory.steps if getattr(s, "error", None)]
        assert errors and isinstance(errors[0], PermissionDeniedError)
        # The denial reason must appear in the next model call's input.
        sent = str([m.content for m in model.last_messages])
        assert "Permission denied" in sent

    def test_tool_timeout_recorded_in_loop(self):
        model = FakeModel(
            [
                tool_call_msg("slow", {"seconds": 0.3}),
                ChatMessage(role=MessageRole.ASSISTANT, content="too slow, moving on"),
            ]
        )
        agent = ToolCallingAgent(tools=[SlowTool()], model=model, tool_timeout=0.05)
        assert agent.run(task="timeout") == "too slow, moving on"
        errors = [s.error for s in agent.memory.steps if getattr(s, "error", None)]
        assert errors and isinstance(errors[0], AgentToolExecutionError)
        assert "timed out" in str(errors[0])
