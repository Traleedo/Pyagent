"""StepPolicy tests: the loop's meta decision (action / plan / reflect / report).

Driven by a prompt-routing fake model: planning, reflection and report calls
are recognized by their system prompt and answered from their own scripted
queues, so the action queue stays in sync with the loop rounds.
"""

import json
import sqlite3

from pyagent.core.monitor import Timing
from pyagent.memory.memory import PlanningStep, ReflectionStep, ReportStep
from pyagent.model.models import BaseModel
from pyagent.model.schema import ChatMessage, MessageRole
from pyagent.runtime.agents import StepPolicy, ToolCallingAgent
from pyagent.state import CheckpointStore
from pyagent.tool import Tool
from pyagent.utils import make_json_serializable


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


def _text(message: ChatMessage) -> str:
    if isinstance(message.content, str):
        return message.content
    return "".join(b.get("text", "") for b in (message.content or []) if isinstance(b, dict))


class PolicyFakeModel(BaseModel):
    """Routes by prompt kind; each kind has its own queue and a sane default."""

    def __init__(self, actions=None, reflections=None, reports=None, plans=None):
        super().__init__(model_id="fake-model")
        self.actions = list(actions or [])
        self.reflections = list(reflections or [])
        self.reports = list(reports or [])
        self.plans = list(plans or [])
        self.kinds = []

    def _queue(self, messages):
        for m in messages:
            text = _text(m)
            if "reviewing your own work" in text:
                return self.reflections
            if "progress update" in text:
                return self.reports
            if "world expert at analyzing" in text:
                return self.plans
        return self.actions

    def generate(self, messages, stop_sequences=None, response_format=None, tools_to_call_from=None, **kwargs):
        queue = self._queue(messages)
        kind = {id(self.actions): "action", id(self.reflections): "reflection",
                id(self.reports): "report", id(self.plans): "plan"}[id(queue)]
        self.kinds.append(kind)
        if queue:
            return queue.pop(0)
        if kind == "reflection":
            content = json.dumps({"on_track": True, "issues": [], "verify_needed": False,
                                  "verify_actions": [], "need_replan": False})
        elif kind == "report":
            content = "Progress: work is going fine."
        elif kind == "plan":
            content = "plan text"
        else:
            content = "fallback final answer"
        return ChatMessage(role=MessageRole.ASSISTANT, content=content)


def tool_call_msg(name, arguments, call_id="call_1"):
    return ChatMessage(
        role=MessageRole.ASSISTANT,
        content=None,
        tool_calls=[{"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}],
    )


def passing_check(answer, memory, agent=None):
    return True


class TestPlanningCap:
    def test_planning_schedule_preserved(self):
        model = PolicyFakeModel(actions=[
            tool_call_msg("calculator", {"a": 1, "b": 1}),
            tool_call_msg("calculator", {"a": 2, "b": 2}),
            tool_call_msg("calculator", {"a": 3, "b": 3}),
            ChatMessage(role=MessageRole.ASSISTANT, content="done"),
        ])
        agent = ToolCallingAgent(tools=[DummyTool()], model=model, planning_interval=2)
        assert agent.run(task="cap") == "done"
        plans = [s for s in agent.memory.steps if isinstance(s, PlanningStep)]
        assert len(plans) == 2  # rounds 1 and 3: the interval is a max gap, same as before
        assert model.kinds == ["plan", "action", "action", "plan", "action", "action"]

    def test_no_interval_means_no_planning(self):
        model = PolicyFakeModel(actions=[ChatMessage(role=MessageRole.ASSISTANT, content="done")])
        agent = ToolCallingAgent(tools=[DummyTool()], model=model)
        assert agent.run(task="x") == "done"
        assert model.kinds == ["action"]


class TestReflectionTriggers:
    def test_error_streak_triggers_reflection(self):
        model = PolicyFakeModel(actions=[
            tool_call_msg("explode", {}),
            tool_call_msg("explode", {}, call_id="call_2"),
            ChatMessage(role=MessageRole.ASSISTANT, content="recovered"),
        ])
        agent = ToolCallingAgent(
            tools=[ExplodingTool()], model=model, step_policy=StepPolicy(reflect=True)
        )
        assert agent.run(task="fail twice then answer") == "recovered"
        assert model.kinds == ["action", "action", "reflection", "action"]
        reflections = [s for s in agent.memory.steps if isinstance(s, ReflectionStep)]
        assert len(reflections) == 1
        assert isinstance(reflections[0].reflection, dict)
        assert reflections[0].reflection["on_track"] is True

    def test_duplicate_call_triggers_reflection(self):
        model = PolicyFakeModel(actions=[
            tool_call_msg("calculator", {"a": 1, "b": 1}),
            tool_call_msg("calculator", {"a": 1, "b": 1}, call_id="call_2"),
            ChatMessage(role=MessageRole.ASSISTANT, content="done"),
        ])
        agent = ToolCallingAgent(
            tools=[DummyTool()], model=model, step_policy=StepPolicy(reflect=True)
        )
        assert agent.run(task="repeat then answer") == "done"
        assert model.kinds == ["action", "action", "reflection", "action"]

    def test_need_replan_forces_a_planning_step(self):
        model = PolicyFakeModel(
            actions=[
                tool_call_msg("explode", {}),
                tool_call_msg("explode", {}, call_id="call_2"),
                tool_call_msg("explode", {}, call_id="call_3"),
                ChatMessage(role=MessageRole.ASSISTANT, content="done"),
            ],
            reflections=[
                ChatMessage(role=MessageRole.ASSISTANT, content=json.dumps({
                    "on_track": False, "issues": ["stuck"], "verify_needed": False,
                    "verify_actions": [], "need_replan": True})),
            ],
        )
        agent = ToolCallingAgent(
            tools=[ExplodingTool()], model=model,
            planning_interval=3, step_policy=StepPolicy(reflect=True),
        )
        assert agent.run(task="stuck then replan") == "done"
        assert model.kinds == ["plan", "action", "action", "reflection", "action", "plan", "action"]

    def test_reflection_budget_is_respected(self):
        model = PolicyFakeModel(actions=[tool_call_msg("explode", {})] * 6)
        agent = ToolCallingAgent(
            tools=[ExplodingTool()], model=model, max_steps=6,
            step_policy=StepPolicy(reflect=True, max_reflections=1),
        )
        agent.run(task="never recovers", return_full_result=True)
        assert model.kinds.count("reflection") == 1
        assert model.kinds[2] == "reflection"  # fires once, then stays off

    def test_default_policy_does_not_reflect(self):
        model = PolicyFakeModel(actions=[
            tool_call_msg("explode", {}),
            tool_call_msg("explode", {}, call_id="call_2"),
            ChatMessage(role=MessageRole.ASSISTANT, content="recovered"),
        ])
        agent = ToolCallingAgent(tools=[ExplodingTool()], model=model)
        assert agent.policy.reflect is False
        assert agent.run(task="legacy behavior") == "recovered"
        assert model.kinds == ["action", "action", "action"]


class TestPrefinalReflection:
    def test_final_answer_bounced_once_for_reflection(self):
        model = PolicyFakeModel(actions=[
            ChatMessage(role=MessageRole.ASSISTANT, content="Paris is the capital"),
            ChatMessage(role=MessageRole.ASSISTANT, content="Paris is the capital"),
        ])
        agent = ToolCallingAgent(
            tools=[DummyTool()], model=model,
            final_answer_checks=[passing_check], step_policy=StepPolicy(reflect=True),
        )
        assert agent.run(task="What is the capital of France?") == "Paris is the capital"
        assert model.kinds == ["action", "reflection", "action"]
        bounced = agent.memory.steps[1]
        assert "Final answer withheld" in (bounced.observations or "")

    def test_no_bounce_without_checks(self):
        model = PolicyFakeModel(actions=[ChatMessage(role=MessageRole.ASSISTANT, content="Paris")])
        agent = ToolCallingAgent(tools=[DummyTool()], model=model, step_policy=StepPolicy(reflect=True))
        assert agent.run(task="capital?") == "Paris"
        assert model.kinds == ["action"]


class TestReporting:
    def test_report_reaches_reporter_and_skips_model_context(self):
        sent = []
        model = PolicyFakeModel(actions=[
            tool_call_msg("calculator", {"a": 1, "b": 1}),
            tool_call_msg("calculator", {"a": 2, "b": 2}, call_id="call_2"),
            ChatMessage(role=MessageRole.ASSISTANT, content="done"),
        ])
        agent = ToolCallingAgent(
            tools=[DummyTool()], model=model,
            step_policy=StepPolicy(report_interval=2), reporter=sent.append,
        )
        assert agent.run(task="report midway") == "done"
        assert model.kinds == ["action", "action", "report", "action"]
        assert len(sent) == 1 and sent[0] == "Progress: work is going fine."
        reports = [s for s in agent.memory.steps if isinstance(s, ReportStep)]
        assert len(reports) == 1
        assert reports[0].to_messages() == []
        assert reports[0].to_messages(summary_mode=True) == []

    def test_report_fires_without_reporter(self):
        model = PolicyFakeModel(actions=[
            tool_call_msg("calculator", {"a": 1, "b": 1}),
            tool_call_msg("calculator", {"a": 2, "b": 2}, call_id="call_2"),
            ChatMessage(role=MessageRole.ASSISTANT, content="done"),
        ])
        agent = ToolCallingAgent(tools=[DummyTool()], model=model, step_policy=StepPolicy(report_interval=2))
        assert agent.run(task="no transport, still reports") == "done"
        assert model.kinds == ["action", "action", "report", "action"]
        assert [s for s in agent.memory.steps if isinstance(s, ReportStep)]


class TestPersistenceAndContext:
    def test_new_steps_survive_checkpoint_roundtrip(self, tmp_path):
        conn = sqlite3.connect(str(tmp_path / "cp.db"), check_same_thread=False)
        store = CheckpointStore(conn)
        store.set_up()
        model = PolicyFakeModel(actions=[
            tool_call_msg("explode", {}),
            tool_call_msg("explode", {}, call_id="call_2"),
            ChatMessage(role=MessageRole.ASSISTANT, content="recovered"),
        ])
        agent = ToolCallingAgent(
            tools=[ExplodingTool()], model=model,
            checkpoint_store=store, step_policy=StepPolicy(reflect=True),
        )
        agent.run(task="persist reflection")
        steps = store.load_steps(agent.current_run_id, rehydrate=True)
        reflections = [s for s in steps if isinstance(s, ReflectionStep)]
        assert len(reflections) == 1
        assert isinstance(reflections[0].model_output_message, ChatMessage)
        assert reflections[0].reflection["on_track"] is True

    def test_reflection_message_is_compact_and_serializable(self):
        step = ReflectionStep(
            model_input_messages=[ChatMessage(role=MessageRole.USER, content="x")],
            model_output_message=ChatMessage(role=MessageRole.ASSISTANT, content='{"on_track": true}'),
            reflection={"on_track": True, "issues": ["bad result"], "verify_needed": True,
                        "verify_actions": [{"tool": "calculator", "arguments": {"a": 1, "b": 1}, "why": "check"}],
                        "need_replan": False},
            timing=Timing(start_time=0.0),
        )
        messages = step.to_messages()
        assert len(messages) == 1
        text = _text(messages[0])
        assert "on_track=True" in text and "suggested checks" in text
        assert step.to_messages(summary_mode=True) == []
        assert json.dumps(make_json_serializable(step.dict()))

    def test_unparseable_reflection_is_kept_as_raw_text(self):
        model = PolicyFakeModel(
            actions=[
                tool_call_msg("explode", {}),
                tool_call_msg("explode", {}, call_id="call_2"),
                ChatMessage(role=MessageRole.ASSISTANT, content="recovered"),
            ],
            reflections=[ChatMessage(role=MessageRole.ASSISTANT, content="I feel fine, no JSON today.")],
        )
        agent = ToolCallingAgent(
            tools=[ExplodingTool()], model=model, step_policy=StepPolicy(reflect=True)
        )
        assert agent.run(task="sloppy reflection") == "recovered"
        reflection = next(s for s in agent.memory.steps if isinstance(s, ReflectionStep))
        assert reflection.reflection == "I feel fine, no JSON today."
