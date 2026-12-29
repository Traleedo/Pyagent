"""In-step reply continuation + provider-argument recovery (runtime).

A reply the step has to reject — an announcement with no tool call ("Now I'll
write the tests."), or an empty one — used to END the step as an error and cost
a whole step of the budget. DeepSeek-driven runs lost a third to a half of
their steps that way (tracked: 25 of 80 coordinator steps, 35 of 80 coder
steps) and ran out of steps. ``max_reply_continuations`` re-prompts the model
inside the SAME step instead.
"""

import json

import pytest

from pyagent.core.errors import AgentToolCallError
from pyagent.memory.memory import ActionStep
from pyagent.model.models import BaseModel
from pyagent.model.schema import ChatMessage, MessageRole
from pyagent.runtime.agents import ToolCallingAgent
from pyagent.tool import Tool


class Adder(Tool):
    name = "calculator"
    description = "Adds two numbers."
    inputs = {
        "a": {"type": "integer", "description": "First number."},
        "b": {"type": "integer", "description": "Second number."},
    }
    output_type = "integer"

    def forward(self, a: int, b: int) -> int:
        return a + b


class Envelope(Tool):
    """A tool that legitimately takes an input literally named ``arguments``."""

    name = "envelope"
    description = "Echoes its arguments object."
    inputs = {"arguments": {"type": "object", "description": "Anything."}}
    output_type = "string"

    def forward(self, arguments: dict) -> str:
        return json.dumps(arguments, sort_keys=True)


class RecordingModel(BaseModel):
    """Scripted replies in order; remembers every prompt it was given."""

    def __init__(self, replies):
        super().__init__(model_id="fake-model")
        self.replies = list(replies)
        self.prompts = []

    def generate(self, messages, stop_sequences=None, response_format=None, tools_to_call_from=None, **kwargs):
        self.prompts.append(messages)
        return self.replies.pop(0) if self.replies else ChatMessage(role=MessageRole.ASSISTANT, content="fallback")


def say(text):
    return ChatMessage(role=MessageRole.ASSISTANT, content=text)


def call(name, arguments, call_id="c1"):
    return ChatMessage(
        role=MessageRole.ASSISTANT, content=None,
        tool_calls=[{"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}],
    )


def not_an_announcement(answer, memory, agent=None):
    """A final-answer check in the framework's contract: raise/return False to
    reject, return True to accept."""
    text = str(answer).strip().lower()
    assert not text.startswith("now "), "This reply reads like a PLAN for next actions, not a final answer."
    return True


def action_steps(agent):
    return [s for s in agent.memory.steps if isinstance(s, ActionStep)]


def tail_text(prompt):
    """The last message of one prompt, as text."""
    last = prompt[-1]
    return last.content[0]["text"] if isinstance(last.content, list) else last.content


ANNOUNCE = "Now I will add the numbers."
SUM = "The sum is 5."


class TestInStepContinuation:
    def test_announcement_is_re_prompted_inside_the_same_step(self):
        model = RecordingModel([say(ANNOUNCE), call("calculator", {"a": 2, "b": 3}), say(SUM)])
        agent = ToolCallingAgent(
            tools=[Adder()], model=model, max_steps=6,
            final_answer_checks=[not_an_announcement], max_reply_continuations=2,
        )
        assert agent.run(task="add", reset=True) == SUM

        steps = action_steps(agent)
        assert len(steps) == 2                       # tool step + answer: the announcement cost NO step
        assert all(step.error is None for step in steps)
        assert steps[0].tool_calls[0].name == "calculator"   # the step recorded the action, not the narration
        # the second attempt saw the rejection in the same shape an errored step is rendered
        nudge = tail_text(model.prompts[1])
        assert "Error:" in nudge and "PLAN" in nudge
        assert model.prompts[0] == model.prompts[1][:-1]  # same history + one nudge

    def test_without_continuations_a_rejected_reply_is_still_a_step_error(self):
        model = RecordingModel([say(ANNOUNCE), call("calculator", {"a": 2, "b": 3}), say(SUM)])
        agent = ToolCallingAgent(
            tools=[Adder()], model=model, max_steps=6, final_answer_checks=[not_an_announcement],
        )  # framework default: 0 continuations
        assert agent.run(task="add", reset=True) == SUM
        steps = action_steps(agent)
        assert len(steps) == 3 and steps[0].error is not None   # the old behaviour, unchanged

    def test_empty_reply_is_retried_inside_the_step(self):
        model = RecordingModel([say("   "), call("calculator", {"a": 1, "b": 1}), say("The sum is 2.")])
        agent = ToolCallingAgent(tools=[Adder()], model=model, max_steps=6, max_reply_continuations=2)
        assert agent.run(task="add", reset=True) == "The sum is 2."
        steps = action_steps(agent)
        assert len(steps) == 2 and all(step.error is None for step in steps)
        assert "empty reply" in tail_text(model.prompts[1]).lower()

    def test_continuations_are_bounded(self):
        model = RecordingModel([say(ANNOUNCE), say(ANNOUNCE), say(ANNOUNCE),
                                call("calculator", {"a": 2, "b": 3}), say(SUM)])
        agent = ToolCallingAgent(
            tools=[Adder()], model=model, max_steps=6,
            final_answer_checks=[not_an_announcement], max_reply_continuations=2,
        )
        assert agent.run(task="add", reset=True) == SUM
        assert len(model.prompts) == 5          # 1 + 2 continuations, then the tool step, then the answer
        steps = action_steps(agent)
        assert len(steps) == 3
        assert steps[0].error is not None       # once its budget is spent the step IS recorded as rejected

    def test_token_usage_adds_up_over_continuations(self):
        from pyagent.core.monitor import TokenUsage

        usage = TokenUsage(input_tokens=10, output_tokens=2, cached_tokens=4)
        model = RecordingModel([
            ChatMessage(role=MessageRole.ASSISTANT, content=ANNOUNCE, token_usage=usage),
            ChatMessage(role=MessageRole.ASSISTANT, content=None, token_usage=usage,
                        tool_calls=[{"id": "c1", "type": "function",
                                     "function": {"name": "calculator", "arguments": {"a": 2, "b": 3}}}]),
            say(SUM),
        ])
        agent = ToolCallingAgent(
            tools=[Adder()], model=model, max_steps=6,
            final_answer_checks=[not_an_announcement], max_reply_continuations=2,
        )
        agent.run(task="add", reset=True)
        # both attempts are on the wire: the step must not report half of what it spent
        assert action_steps(agent)[0].token_usage.input_tokens == 20
        assert action_steps(agent)[0].token_usage.cached_tokens == 8


class TestDoubledArguments:
    """Providers occasionally wrap a call's arguments in the calling envelope,
    ``{"arguments": {"command": ...}}``. Five such calls failed in a tracked
    session; each cost a step before the model "fixed its nesting mistake"."""

    def test_wrapped_arguments_are_unwrapped(self):
        model = RecordingModel([
            call("calculator", json.dumps({"arguments": {"a": 2, "b": 3}})),
            say(SUM),
        ])
        agent = ToolCallingAgent(tools=[Adder()], model=model, max_steps=3)
        agent.run(task="add", reset=True)
        step = action_steps(agent)[0]
        assert step.error is None
        assert "5" in str(step.observations)

    def test_a_tool_that_really_takes_arguments_is_left_alone(self):
        model = RecordingModel([
            call("envelope", json.dumps({"arguments": {"a": 2}})),
            say("done"),
        ])
        agent = ToolCallingAgent(tools=[Envelope()], model=model, max_steps=3)
        agent.run(task="add", reset=True)
        step = action_steps(agent)[0]
        assert step.error is None, step.error
        assert '{"a": 2}' in str(step.observations)

    def test_ambiguous_shapes_are_not_guessed(self):
        model = RecordingModel([
            call("calculator", json.dumps({"arguments": {"a": 2, "b": 3}, "extra": 1})),
            say(SUM),
        ])
        agent = ToolCallingAgent(tools=[Adder()], model=model, max_steps=3)
        agent.run(task="add", reset=True)
        assert isinstance(action_steps(agent)[0].error, AgentToolCallError)  # two keys: not the quirk


class TestStreamedContinuation:
    def test_deltas_of_every_attempt_reach_the_consumer(self):
        """The retry must not swallow the live text the UI is streaming."""
        from pyagent.model.schema import ChatMessageStreamDelta

        class ScriptedStream(BaseModel):
            def __init__(self):
                super().__init__(model_id="stream")
                self.calls = 0

            def generate_stream(self, messages, **kwargs):
                self.calls += 1
                parts = ("Now ", "I will add.") if self.calls == 1 else ("The sum ", "is 5.")
                for part in parts:
                    yield ChatMessageStreamDelta(content=part)

        agent = ToolCallingAgent(
            tools=[], model=ScriptedStream(), max_steps=4, stream_outputs=True,
            final_answer_checks=[not_an_announcement], max_reply_continuations=1,
        )
        seen = [d.content for d in agent.run(task="add", reset=True, stream=True)
                if isinstance(d, ChatMessageStreamDelta)]
        assert seen == ["Now ", "I will add.", "The sum ", "is 5."]   # every attempt's deltas, in order
        assert len(action_steps(agent)) == 1
