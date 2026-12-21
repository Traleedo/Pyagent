"""M3 acceptance tests: context view, token estimation, condensers, agent wiring.

The core M3 invariant: memory is the database, the View is the projection —
the model sees the (possibly condensed) view, while memory keeps everything.
"""

import pytest

from pyagent.context import (
    CHARS_PER_TOKEN,
    Condensation,
    CondensationRequirement,
    LLMSummarizingCondenser,
    Reason,
    RecentStepsCondenser,
    View,
    estimate_tokens,
    view_token_count,
    view_to_messages,
)
from pyagent.context.base import SUMMARY_HEADER, step_to_text
from pyagent.core.errors import NoCondensationAvailableException
from pyagent.core.monitor import Timing
from pyagent.memory.memory import ActionStep, TaskStep
from pyagent.model.models import BaseModel
from pyagent.model.schema import ChatMessage, MessageRole
from pyagent.runtime.agents import ToolCallingAgent
from pyagent.tool import Tool


def make_action(step_number: int, observations: str) -> ActionStep:
    return ActionStep(
        step_number=step_number,
        timing=Timing(start_time=0.0, end_time=0.1),
        observations=observations,
    )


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


class SummaryFakeModel(BaseModel):
    """Dedicated summarization model: always returns SUMMARY_TEXT, records input."""

    def __init__(self):
        super().__init__(model_id="summarizer")
        self.calls = 0
        self.last_messages = None

    def generate(self, messages, **kwargs):
        self.calls += 1
        self.last_messages = messages
        return ChatMessage(role=MessageRole.ASSISTANT, content="SUMMARY_TEXT")


def tool_call_msg(name, arguments, call_id="call_1"):
    return ChatMessage(
        role=MessageRole.ASSISTANT,
        content=None,
        tool_calls=[
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}
        ],
    )


class TestView:
    def test_renders_steps_in_order(self):
        view = View(steps=[TaskStep(task="my task"), make_action(1, "obs one")])
        messages = view_to_messages(view)
        texts = [str(m.content) for m in messages]
        assert any("New task" in t and "my task" in t for t in texts)
        assert any("obs one" in t for t in texts)

    def test_summary_inserted_at_offset(self):
        view = View(
            steps=[make_action(1, "obs1"), make_action(2, "obs2"), make_action(3, "obs3")],
            summary="the summary",
            summary_offset=1,
        )
        messages = view_to_messages(view)
        texts = [str(m.content) for m in messages]
        summary_positions = [i for i, t in enumerate(texts) if SUMMARY_HEADER in t]
        assert summary_positions == [1]  # between obs1 and obs2
        assert "the summary" in texts[1]

    def test_summary_appended_when_offset_reaches_end(self):
        view = View(steps=[make_action(1, "obs1")], summary="s", summary_offset=5)
        messages = view_to_messages(view)
        assert SUMMARY_HEADER in str(messages[-1].content)

    def test_step_to_text_renders_action_compactly(self):
        step = make_action(3, "obs text")
        text = step_to_text(step)
        assert "Step 3" in text and "obs text" in text


class TestTokenEstimation:
    def test_estimate_tokens(self):
        assert estimate_tokens(None) == 0
        assert estimate_tokens("") == 0
        assert estimate_tokens("a" * CHARS_PER_TOKEN) == 1
        assert estimate_tokens("a" * (2 * CHARS_PER_TOKEN - 1)) == 2  # ceil

    def test_view_token_count_grows_with_content(self):
        small = View(steps=[make_action(1, "x")])
        large = View(steps=[make_action(1, "x" * 400)])
        assert view_token_count(large) > view_token_count(small)
        assert view_token_count(small) > 0


class TestRecentStepsCondenser:
    def test_keeps_only_recent_steps(self):
        view = View(steps=[make_action(i, f"obs{i}") for i in range(5)])
        condensed = RecentStepsCondenser(keep_last=2).condense(view)
        assert len(condensed) == 2
        assert condensed.steps[0].observations == "obs3"
        assert condensed.steps[1].observations == "obs4"
        assert condensed.condensation.forgotten_step_indices == {0, 1, 2}

    def test_small_view_returned_unchanged(self):
        view = View(steps=[make_action(1, "a")])
        condensed = RecentStepsCondenser(keep_last=2).condense(view)
        assert condensed is view

    def test_keep_first_preserves_head(self):
        view = View(steps=[TaskStep(task="task")] + [make_action(i, f"obs{i}") for i in range(4)])
        condensed = RecentStepsCondenser(keep_last=1, keep_first=1).condense(view)
        assert isinstance(condensed.steps[0], TaskStep)
        assert condensed.steps[-1].observations == "obs3"
        assert len(condensed) == 2


class TestLLMSummarizingCondenser:
    def _view(self, n_steps: int) -> View:
        return View(steps=[TaskStep(task="the task")] + [make_action(i, f"obs{i}") for i in range(1, n_steps)])

    def test_events_threshold_triggers_summarizing_condensation(self):
        summarizer = SummaryFakeModel()
        condenser = LLMSummarizingCondenser(model=summarizer, max_size=4, keep_first=1)
        view = self._view(5)  # 1 task + 4 actions > max_size

        condensed = condenser.condense(view)

        # keep_recent = max(4//2 - 1, 1) = 1 -> [task, last action] + summary
        assert len(condensed) == 2
        assert isinstance(condensed.steps[0], TaskStep)
        assert condensed.steps[-1].observations == "obs4"
        assert condensed.summary == "SUMMARY_TEXT"
        assert condensed.condensation.forgotten_step_indices == {1, 2, 3}
        assert summarizer.calls == 1

    def test_summary_prompt_contains_step_text_and_rules(self):
        summarizer = SummaryFakeModel()
        condenser = LLMSummarizingCondenser(model=summarizer, max_size=4, keep_first=1)
        condenser.condense(self._view(5))

        system, user = summarizer.last_messages[0], summarizer.last_messages[1]
        assert "TASK_TRACKING" in str(system.content)  # rules from summary_system.j2
        user_text = str(user.content)
        assert "<EVENT>" in user_text  # step template wraps each step
        assert "obs2" in user_text  # step_to_text rendering
        assert "the task" not in user_text  # keep_first=1 keeps the task OUT of the summary

    def test_prior_summary_rolls_into_next_condensation(self):
        summarizer = SummaryFakeModel()
        condenser = LLMSummarizingCondenser(model=summarizer, max_size=4, keep_first=1)
        view = self._view(5)
        view.summary = "OLD_SUMMARY"
        condenser.condense(view)
        assert "OLD_SUMMARY" in str(summarizer.last_messages[-1].content)

    def test_small_view_no_condensation_no_llm_call(self):
        summarizer = SummaryFakeModel()
        condenser = LLMSummarizingCondenser(model=summarizer, max_size=10, keep_first=1)
        result = condenser.condense(self._view(2))
        assert result is self._view(2) or len(result) == 2
        assert summarizer.calls == 0

    def test_events_pressure_is_soft_tokens_is_hard(self):
        condenser = LLMSummarizingCondenser(model=SummaryFakeModel(), max_size=4, keep_first=1)
        view = self._view(5)
        assert condenser.condensation_requirement(view) == CondensationRequirement.SOFT

        tight = LLMSummarizingCondenser(model=SummaryFakeModel(), max_tokens=1, keep_first=1)
        assert tight.condensation_requirement(view) == CondensationRequirement.HARD
        assert Reason.TOKENS in tight.get_condensation_reasons(view)

    def test_hard_requirement_raises_when_nothing_can_be_forgotten(self):
        # Token pressure (HARD) on a view too small to condense -> NoCondensation.
        condenser = LLMSummarizingCondenser(model=SummaryFakeModel(), max_tokens=1, keep_first=1)
        with pytest.raises(NoCondensationAvailableException):
            condenser.condense(self._view(2))

    def test_minimum_progress_guard(self):
        condenser = LLMSummarizingCondenser(
            model=SummaryFakeModel(), max_size=4, keep_first=1, minimum_progress=0.9
        )
        # SOFT pressure would swallow this in condense(); test the decision directly.
        with pytest.raises(NoCondensationAvailableException):
            condenser.get_condensation(self._view(5))  # would forget 3/5 = 60% < 90%


class TestAgentContextWiring:
    def test_recent_steps_condenser_bounds_agent_context(self):
        model = FakeModel(
            [
                tool_call_msg("calculator", {"a": 1, "b": 1}),
                tool_call_msg("calculator", {"a": 2, "b": 2}),
                tool_call_msg("calculator", {"a": 3, "b": 3}),
                ChatMessage(role=MessageRole.ASSISTANT, content="done"),
            ]
        )
        agent = ToolCallingAgent(
            tools=[Adder()],
            model=model,
            condenser=RecentStepsCondenser(keep_last=2),
        )
        assert agent.run(task="add thrice") == "done"

        # The 4th model call saw only the last 2 steps: the task text is gone,
        # the oldest observation (2) is gone, the two recent ones (4, 6) remain.
        sent = str([m.content for m in model.last_messages])
        assert "New task" not in sent
        assert "4" in sent and "6" in sent
        # Memory still holds everything (task + 3 tool steps + final-answer
        # step) — the view is a projection, not the store.
        assert len(agent.memory.steps) == 5

    def test_llm_summarizing_condenser_in_agent_loop(self):
        agent_model = FakeModel(
            [
                tool_call_msg("calculator", {"a": 1, "b": 1}),
                tool_call_msg("calculator", {"a": 2, "b": 2}),
                tool_call_msg("calculator", {"a": 3, "b": 3}),
                ChatMessage(role=MessageRole.ASSISTANT, content="done"),
            ]
        )
        summarizer = SummaryFakeModel()
        agent = ToolCallingAgent(
            tools=[Adder()],
            model=agent_model,
            condenser=LLMSummarizingCondenser(model=summarizer, max_size=3, keep_first=1),
        )
        assert agent.run(task="add thrice") == "done"

        # 4th call: memory view [task, a1, a2, a3] (len 4 > 3) -> condensed to
        # [task, a3] + summary, so the model saw the summary in its input.
        sent = str([m.content for m in agent_model.last_messages])
        assert "SUMMARY_TEXT" in sent
        assert SUMMARY_HEADER in sent
        assert "New task" in sent  # keep_first=1 keeps the task step
        assert summarizer.calls >= 1

    def test_no_condenser_keeps_full_history(self):
        model = FakeModel(
            [
                tool_call_msg("calculator", {"a": 1, "b": 1}),
                ChatMessage(role=MessageRole.ASSISTANT, content="done"),
            ]
        )
        agent = ToolCallingAgent(tools=[Adder()], model=model)
        assert agent.run(task="add once") == "done"
        sent = str([m.content for m in model.last_messages])
        assert "New task" in sent  # untouched default path
