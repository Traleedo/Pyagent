"""M1 acceptance tests: the bounded agent loop, driven by a scripted fake model (no API calls).

Termination follows Plan B: a model reply without tool calls IS the final answer.
"""

import json

import pytest

from pyagent.core.errors import (
    AgentError,
    AgentGenerationError,
    AgentMaxStepsError,
    AgentParsingError,
    AgentToolCallError,
    AgentToolExecutionError,
)
from pyagent.core.monitor import TokenUsage
from pyagent.memory.memory import ActionStep, FinalAnswerStep, PlanningStep, TaskStep
from pyagent.model.models import BaseModel
from pyagent.model.schema import ChatMessage, MessageRole
from pyagent.runtime.agents import RunResult, ToolCallingAgent, ToolOutput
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


class CountingTool(Tool):
    name = "counter"
    description = "Adds two numbers and counts its calls."
    inputs = {
        "a": {"type": "integer", "description": "First number."},
        "b": {"type": "integer", "description": "Second number."},
    }
    output_type = "integer"
    calls = 0

    def forward(self, a: int, b: int) -> int:
        type(self).calls += 1
        return a + b


class TestParallelToolFailureIsolation:
    def test_one_failing_call_keeps_its_siblings_results(self):
        """A parallel batch where one call fails used to abort the whole step:
        the successful siblings' observations were dropped (the model had to
        redo them) and the error read as if every pending call had failed."""
        CountingTool.calls = 0
        batch = ChatMessage(
            role=MessageRole.ASSISTANT,
            content=None,
            tool_calls=[
                {"id": "call_ok", "type": "function", "function": {"name": "counter", "arguments": {"a": 2, "b": 3}}},
                {"id": "call_bad", "type": "function", "function": {"name": "explode", "arguments": {}}},
                {"id": "call_ok2", "type": "function", "function": {"name": "counter", "arguments": {"a": 10, "b": 20}}},
            ],
        )
        model = FakeModel([batch, ChatMessage(role=MessageRole.ASSISTANT, content="recovered")])
        agent = ToolCallingAgent(tools=[CountingTool(), ExplodingTool()], model=model)
        elements = list(agent.run(task="Run a batch", stream=True, reset=True))

        step = next(s for s in agent.memory.steps if isinstance(s, ActionStep))
        assert isinstance(step.error, AgentToolExecutionError)  # the step still reports the failure
        assert "5" in step.observations and "30" in step.observations  # siblings' results kept
        assert "Error for call call_bad (explode)" in step.observations  # scoped to its own call id

        outputs = [e for e in elements if isinstance(e, ToolOutput)]
        assert {o.id for o in outputs} == {"call_ok", "call_bad", "call_ok2"}
        assert [o.id for o in outputs if o.error is not None] == ["call_bad"]

        assert CountingTool.calls == 2  # each call executed exactly once
        # The model's NEXT request still contains the successful observations.
        assert "5" in str([m.content for m in model.last_messages])


class TestManagedAgents:
    def test_delegation_actually_runs_the_worker(self):
        """Workers are handed to the model as tools, so the agent class has to
        be callable — the delegation path raised TypeError and had no test."""
        worker = ToolCallingAgent(
            tools=[], name="helper",
            model=FakeModel([ChatMessage(role=MessageRole.ASSISTANT, content="sub-result")]),
        )
        model = FakeModel(
            [
                tool_call_msg("helper", {"task": "summarize X"}),
                ChatMessage(role=MessageRole.ASSISTANT, content="done"),
            ]
        )
        boss = ToolCallingAgent(tools=[], model=model, name="boss", managed_agents=[worker])

        assert boss.run(task="delegate") == "done"
        step = next(s for s in boss.memory.steps if isinstance(s, ActionStep))
        assert "sub-result" in step.observations
        assert worker.task == "summarize X"  # the worker really ran the subtask

    def test_worker_name_is_the_tool_name_the_provider_sees(self):
        boss = ToolCallingAgent(tools=[], model=FakeModel(), name="boss",
                                managed_agents=[ToolCallingAgent(tools=[], model=FakeModel(), name="helper")])
        names = [t.name for t in boss.tools_and_managed_agents]
        assert names == ["helper"]

    def test_non_ascii_worker_name_fails_at_build_not_with_a_provider_400(self):
        worker = ToolCallingAgent(tools=[], model=FakeModel(), name="编码专家")
        with pytest.raises(ValueError, match="编码专家"):
            ToolCallingAgent(tools=[], model=FakeModel(), managed_agents=[worker])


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

    @pytest.mark.parametrize("empty_content", [None, "", "   \n  "])
    def test_empty_reply_is_parsing_error_then_recovers(self, empty_content):
        """Regression (real-model run): a whitespace-only reply used to be
        accepted as Plan B termination, killing the run mid-task. Empty means
        parsing error → fed back → model retries."""
        model = FakeModel(
            [
                ChatMessage(role=MessageRole.ASSISTANT, content=empty_content),
                ChatMessage(role=MessageRole.ASSISTANT, content="recovered"),
            ]
        )
        agent = ToolCallingAgent(tools=[DummyTool()], model=model)
        assert agent.run(task="silent model") == "recovered"
        errors = [s.error for s in agent.memory.steps if getattr(s, "error", None)]
        assert errors and isinstance(errors[0], AgentParsingError)
        assert "empty reply" in str(errors[0])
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


class TestStepCallbacks:
    def test_list_callbacks_fire_for_each_action_step_with_agent(self):
        seen = []

        def cb(step, agent):
            seen.append((type(step).__name__, agent.agent_name))

        model = FakeModel(
            [
                tool_call_msg("calculator", {"a": 1, "b": 2}),
                ChatMessage(role=MessageRole.ASSISTANT, content="done"),
            ]
        )
        agent = ToolCallingAgent(tools=[DummyTool()], model=model, step_callbacks=[cb])
        agent.run(task="callbacks")
        # List-form callbacks attach to ActionStep only: one firing per loop step.
        assert seen == [("ActionStep", "ToolCallingAgent"), ("ActionStep", "ToolCallingAgent")]

    def test_dict_callbacks_dispatch_by_step_type(self):
        events = []
        model = FakeModel(
            [
                ChatMessage(role=MessageRole.ASSISTANT, content="my plan"),  # step 1 planning
                tool_call_msg("calculator", {"a": 1, "b": 1}),  # step 1 action
                ChatMessage(role=MessageRole.ASSISTANT, content="done"),  # step 2 action (final)
            ]
        )
        agent = ToolCallingAgent(
            tools=[DummyTool()],
            model=model,
            planning_interval=2,
            step_callbacks={
                ActionStep: lambda step: events.append("action"),
                PlanningStep: lambda step: events.append("planning"),
            },
        )
        agent.run(task="dispatch")
        assert events == ["planning", "action", "action"]

    def test_single_param_callback_observes_step_error(self):
        errors = []

        def cb(step):
            if getattr(step, "error", None):
                errors.append(type(step.error).__name__)

        model = FakeModel(
            [
                tool_call_msg("explode", {}),
                ChatMessage(role=MessageRole.ASSISTANT, content="recovered"),
            ]
        )
        agent = ToolCallingAgent(tools=[ExplodingTool()], model=model, step_callbacks=[cb])
        assert agent.run(task="errors visible") == "recovered"
        assert errors == ["AgentToolExecutionError"]

    def test_monitor_totals_updated_through_builtin_callback(self):
        model = FakeModel(
            [
                tool_call_msg("calculator", {"a": 1, "b": 2}, token_usage=TokenUsage(4, 2)),
                ChatMessage(role=MessageRole.ASSISTANT, content="3", token_usage=TokenUsage(2, 1)),
            ]
        )
        agent = ToolCallingAgent(tools=[DummyTool()], model=model)
        agent.run(task="tokens")
        usage = agent.monitor.get_total_token_counts()
        assert (usage.input_tokens, usage.output_tokens, usage.total_tokens) == (6, 3, 9)


class TestM1WrapUp:
    """Regressions for the M1 wrap-up fixes."""

    def test_full_steps_exclude_raw_and_survive_cyclic_provider_objects(self):
        class Cyclic:
            def __init__(self):
                self.ref = self  # provider payloads can hold cycles (e.g. httpx clients)

        model = FakeModel(
            [
                tool_call_msg("calculator", {"a": 1, "b": 2}),
                ChatMessage(
                    role=MessageRole.ASSISTANT,
                    content="3",
                    token_usage=TokenUsage(2, 1),
                    raw=Cyclic(),
                ),
            ]
        )
        agent = ToolCallingAgent(tools=[DummyTool()], model=model)
        result = agent.run(task="sum", return_full_result=True)

        assert result.state == "success"
        serialized = json.dumps(result.dict())
        assert "raw" not in serialized

    def test_max_steps_action_step_is_yielded_once_with_error_set(self):
        model = FakeModel([tool_call_msg("calculator", {"a": 1, "b": 1})] * 2)
        agent = ToolCallingAgent(tools=[DummyTool()], model=model, max_steps=2)
        steps = list(agent.run(task="never finish", stream=True))

        action_steps = [s for s in steps if isinstance(s, ActionStep)]
        assert len(action_steps) == 2  # each step is yielded exactly once
        assert isinstance(steps[-1], FinalAnswerStep)
        # The max-steps error must be set before finalize, so callbacks/monitor see it.
        assert isinstance(action_steps[-1].error, AgentMaxStepsError)

    def test_positional_argument_to_no_input_tool_is_validation_error(self):
        model = FakeModel(
            [
                tool_call_msg("explode", "boom"),
                ChatMessage(role=MessageRole.ASSISTANT, content="recovered"),
            ]
        )
        agent = ToolCallingAgent(tools=[ExplodingTool()], model=model)
        assert agent.run(task="no args") == "recovered"
        errors = [s.error for s in agent.memory.steps if getattr(s, "error", None)]
        assert errors and isinstance(errors[0], AgentToolCallError)
