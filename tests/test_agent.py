"""M1 acceptance tests: the bounded agent loop, driven by a scripted fake model (no API calls).

Termination follows Plan B: a model reply without tool calls IS the final answer.
"""

import json

import pytest

from pyagent.core.errors import (
    AgentError,
    AgentGenerationError,
    AgentParsingError,
    AgentToolCallError,
    AgentToolExecutionError,
)
from pyagent.core.monitor import TokenUsage
from pyagent.memory.memory import ActionStep, PlanningStep, TaskStep
from pyagent.model.models import BaseModel
from pyagent.model.schema import ChatMessage, MessageRole
from pyagent.runtime.agents import RunResult, ToolCallingAgent
from pyagent.tool import Tool


class DummyTool(Tool):
    name = "calculator"
    description = "Adds two numbers."
    inputs = {
        "a": {"type": "integer", "description": "First number."},
        "b": {"type": "integer", "description": "Second number."},
    }
    output_type = "integer"

    def forward(self, a: int, b: int) -> int:
        return a + b


class ExplodingTool(Tool):
    name = "explode"
    description = "Always fails."
    inputs = {}
    output_type = "string"

    def forward(self):
        raise RuntimeError("boom")


class FakeModel(BaseModel):
    """Scripted model: returns queued responses, then falls back to a plain-text answer."""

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


def tool_call_msg(name, arguments, call_id="call_1", token_usage=None):
    return ChatMessage(
        role=MessageRole.ASSISTANT,
        content=None,
        tool_calls=[
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}
        ],
        token_usage=token_usage,
    )


class TestPlanBTermination:
    def test_direct_answer_without_tool_calls(self):
        model = FakeModel([ChatMessage(role=MessageRole.ASSISTANT, content="Paris")])
        agent = ToolCallingAgent(tools=[DummyTool()], model=model)
        assert agent.run(task="What is the capital of France?") == "Paris"
        assert model.calls == 1

    def test_tool_then_final_answer(self):
        model = FakeModel(
            [
                tool_call_msg("calculator", {"a": 2, "b": 3}),
                ChatMessage(role=MessageRole.ASSISTANT, content="The result is 5"),
            ]
        )
        agent = ToolCallingAgent(tools=[DummyTool()], model=model)
        output = agent.run(task="Add 2 and 3")
        assert output == "The result is 5"
        assert model.calls == 2
        # The second model call must have seen the tool observation in its input.
        roles = [m.role.value for m in model.last_messages]
        assert "tool-response" in roles

    def test_max_steps_returns_partial_answer(self):
        model = FakeModel([tool_call_msg("calculator", {"a": 1, "b": 1})] * 2)
        agent = ToolCallingAgent(tools=[DummyTool()], model=model, max_steps=2)
        result = agent.run(task="Never finish", return_full_result=True)
        assert isinstance(result, RunResult)
        assert result.state == "max_steps_error"
        assert result.output == "fallback final answer"
        assert model.calls == 3  # 2 loop steps + 1 max-steps recovery call

    def test_tool_error_recorded_and_loop_continues(self):
        model = FakeModel(
            [
                tool_call_msg("explode", {}),
                ChatMessage(role=MessageRole.ASSISTANT, content="recovered"),
            ]
        )
        agent = ToolCallingAgent(tools=[ExplodingTool()], model=model)
        assert agent.run(task="Try then answer") == "recovered"
        errors = [s.error for s in agent.memory.steps if getattr(s, "error", None)]
        assert errors and isinstance(errors[0], AgentToolExecutionError)

    def test_unknown_tool_is_model_behavior_error(self):
        model = FakeModel(
            [
                tool_call_msg("nonexistent_tool", {}),
                ChatMessage(role=MessageRole.ASSISTANT, content="ok"),
            ]
        )
        agent = ToolCallingAgent(tools=[DummyTool()], model=model)
        assert agent.run(task="Call a ghost tool") == "ok"
        errors = [s.error for s in agent.memory.steps if getattr(s, "error", None)]
        assert errors and isinstance(errors[0], AgentToolExecutionError)


class TestAgentConstruction:
    def test_duplicate_tool_names_rejected(self):
        model = FakeModel()
        with pytest.raises(ValueError):
            ToolCallingAgent(tools=[DummyTool(), DummyTool()], model=model)

    def test_system_prompt_lists_tools(self):
        model = FakeModel()
        agent = ToolCallingAgent(tools=[DummyTool()], model=model)
        assert "calculator" in agent.system_prompt
        assert "Adds two numbers." in agent.system_prompt


class TestMalformedToolCalls:
    """Bad tool calls are model behavior errors: recorded on the step, loop keeps going."""

    def _run_and_get_first_error(self, bad_call_msg):
        model = FakeModel([bad_call_msg, ChatMessage(role=MessageRole.ASSISTANT, content="recovered")])
        agent = ToolCallingAgent(tools=[DummyTool()], model=model)
        assert agent.run(task="malformed call") == "recovered"
        errors = [s.error for s in agent.memory.steps if getattr(s, "error", None)]
        assert errors, "expected the malformed call to be recorded as a step error"
        return errors[0]

    def test_wrong_argument_type_is_tool_call_error(self):
        error = self._run_and_get_first_error(tool_call_msg("calculator", {"a": 2, "b": "not-an-int"}))
        assert isinstance(error, AgentToolCallError)

    def test_missing_required_argument_is_tool_call_error(self):
        error = self._run_and_get_first_error(tool_call_msg("calculator", {"a": 2}))
        assert isinstance(error, AgentToolCallError)

    def test_unparseable_string_arguments_is_tool_call_error(self):
        error = self._run_and_get_first_error(tool_call_msg("calculator", "{invalid json"))
        assert isinstance(error, AgentToolCallError)


class TestParallelToolCalls:
    def test_multiple_calls_in_one_message_all_execute_in_call_order(self):
        msg = ChatMessage(
            role=MessageRole.ASSISTANT,
            content=None,
            tool_calls=[
                {"id": "c1", "type": "function", "function": {"name": "calculator", "arguments": {"a": 1, "b": 2}}},
                {"id": "c2", "type": "function", "function": {"name": "calculator", "arguments": {"a": 10, "b": 20}}},
            ],
        )
        model = FakeModel([msg, ChatMessage(role=MessageRole.ASSISTANT, content="3 and 30")])
        agent = ToolCallingAgent(tools=[DummyTool()], model=model)
        assert agent.run(task="add twice") == "3 and 30"

        action_steps = [s for s in agent.memory.steps if isinstance(s, ActionStep)]
        assert len(action_steps[0].tool_calls) == 2
        # Observations keep the original call order even though execution is threaded.
        assert action_steps[0].observations == "3\n30"


class TestModelErrors:
    def test_generation_error_propagates_out_of_run(self):
        class FailingModel(FakeModel):
            def generate(self, *args, **kwargs):
                raise RuntimeError("provider down")

        agent = ToolCallingAgent(tools=[DummyTool()], model=FailingModel())
        with pytest.raises(AgentGenerationError, match="provider down"):
            agent.run(task="boom")

    def test_empty_response_is_parsing_error_then_recovers(self):
        model = FakeModel(
            [
                ChatMessage(role=MessageRole.ASSISTANT, content=None),  # neither content nor tool calls
                ChatMessage(role=MessageRole.ASSISTANT, content="recovered"),
            ]
        )
        agent = ToolCallingAgent(tools=[DummyTool()], model=model)
        assert agent.run(task="silent model") == "recovered"
        errors = [s.error for s in agent.memory.steps if getattr(s, "error", None)]
        assert errors and isinstance(errors[0], AgentParsingError)
        assert model.calls == 2


class TestCancellation:
    def test_interrupt_switch_stops_the_loop(self):
        class InterruptTool(Tool):
            name = "interrupt"
            description = "Flips the agent's interrupt switch."
            inputs = {}
            output_type = "string"

            def forward(self):
                self.agent.interrupt_switch = True
                return "flag set"

        tool = InterruptTool()
        agent = ToolCallingAgent(tools=[tool], model=FakeModel([tool_call_msg("interrupt", {})]))
        tool.agent = agent
        with pytest.raises(AgentError, match="interrupted"):
            agent.run(task="stop after one step")


class TestRunResultDetails:
    def test_token_usage_aggregated_and_full_result_json_serializable(self):
        model = FakeModel(
            [
                tool_call_msg("calculator", {"a": 1, "b": 1}, token_usage=TokenUsage(10, 5)),
                ChatMessage(role=MessageRole.ASSISTANT, content="2", token_usage=TokenUsage(7, 3)),
            ]
        )
        agent = ToolCallingAgent(tools=[DummyTool()], model=model)
        result = agent.run(task="add", return_full_result=True)

        assert isinstance(result, RunResult)
        assert result.state == "success"
        assert result.output == "2"
        assert (result.token_usage.input_tokens, result.token_usage.output_tokens) == (17, 8)
        assert result.token_usage.total_tokens == 25
        assert result.timing.duration is not None and result.timing.duration >= 0
        # Regression: enum roles inside full steps used to recurse infinitely in
        # make_json_serializable (member.__objclass__ -> class.__dict__ -> members -> ...).
        json.dumps(result.dict())


class TestMemoryAndContext:
    def test_reset_false_carries_previous_steps_into_context(self):
        model = FakeModel(
            [
                ChatMessage(role=MessageRole.ASSISTANT, content="first answer"),
                ChatMessage(role=MessageRole.ASSISTANT, content="second answer"),
            ]
        )
        agent = ToolCallingAgent(tools=[DummyTool()], model=model)
        assert agent.run(task="task one") == "first answer"
        assert agent.run(task="task two", reset=False) == "second answer"

        task_steps = [s for s in agent.memory.steps if isinstance(s, TaskStep)]
        assert len(task_steps) == 2
        # The second model call must still see the first task and its answer.
        sent = str([m.content for m in model.last_messages])
        assert "task one" in sent and "first answer" in sent


class TestPlanning:
    def test_planning_interval_inserts_planning_steps(self):
        def plan_msg():
            return ChatMessage(role=MessageRole.ASSISTANT, content="my plan")

        model = FakeModel(
            [
                plan_msg(),  # step 1 planning
                tool_call_msg("calculator", {"a": 1, "b": 1}),  # step 1 action
                plan_msg(),  # step 2 planning (interval=1 -> plan every step)
                ChatMessage(role=MessageRole.ASSISTANT, content="done"),  # step 2 action
            ]
        )
        agent = ToolCallingAgent(tools=[DummyTool()], model=model, planning_interval=1)
        assert agent.run(task="plan then act") == "done"

        planning_steps = [s for s in agent.memory.steps if isinstance(s, PlanningStep)]
        assert len(planning_steps) == 2
        assert model.calls == 4
