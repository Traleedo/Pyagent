"""M3 acceptance tests: context view, token estimation, condensers, agent wiring.

The core M3 invariant: memory is the database, the View is the projection —
the model sees the (possibly condensed) view, while memory keeps everything.
"""

import pytest

from pyagent.context import (
    CHARS_PER_TOKEN,
    Condensation,
    CondensationRequirement,
    ContextBuilder,
    LLMSummarizer,
    LLMSummarizingCondenser,
    MaskingCondenser,
    ObservationTrimmer,
    Reason,
    RecentStepsCondenser,
    TokenAwareMaskingCondenser,
    TokenBudget,
    View,
    content_text,
    estimate_tokens,
    estimate_tokens_cjk_aware,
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


# ---------------------------------------------------------------------------
# M3 four-piece set: TokenBudget / ObservationTrimmer(+Masking) / LLMSummarizer
# / ContextBuilder
# ---------------------------------------------------------------------------


class BigOutputTool(Tool):
    name = "big_output"
    description = "Returns a huge string."
    inputs = {}
    output_type = "string"

    def forward(self) -> str:
        return "A" * 10000


def big_action(step_number: int, text: str) -> ActionStep:
    return ActionStep(
        step_number=step_number,
        timing=Timing(start_time=0.0, end_time=0.1),
        observations=text,
    )


class TestTokenBudget:
    def test_effective_input_limit_reserves_output(self):
        budget = TokenBudget(input_limit=10_000, output_reserve=1024)
        assert budget.effective_input_limit() == 10_000 - 1024

    def test_headroom_and_exceeds(self):
        budget = TokenBudget(input_limit=100, output_reserve=0)
        messages = [ChatMessage(role=MessageRole.USER, content="x" * 400)]
        # 400 chars / 4 + 4 overhead = 104 tokens > 100
        assert budget.exceeds(messages)
        assert budget.headroom(messages) == 100 - 104
        short = [ChatMessage(role=MessageRole.USER, content="hi")]
        assert not budget.exceeds(short)
        assert budget.headroom(short) > 0

    def test_unlimited_budget_never_exceeds(self):
        budget = TokenBudget()
        huge = [ChatMessage(role=MessageRole.USER, content="x" * 10**7)]
        assert not budget.exceeds(huge)
        assert budget.headroom(huge) is None

    def test_validation(self):
        with pytest.raises(ValueError):
            TokenBudget(input_limit=0)
        with pytest.raises(ValueError):
            TokenBudget(input_limit=100, output_reserve=100)

    def test_pluggable_counter(self):
        budget = TokenBudget(input_limit=10, output_reserve=0, counter=lambda msgs: 999)
        assert budget.used([]) == 999


class TestObservationTrimmer:
    def test_short_text_untouched(self):
        trimmer = ObservationTrimmer(max_chars=100, keep_head=40, keep_tail=40)
        assert trimmer.trim_text("short") == "short"
        assert trimmer.trim_text(None) is None

    def test_long_text_keeps_head_and_tail(self):
        trimmer = ObservationTrimmer(max_chars=100, keep_head=40, keep_tail=40)
        text = "H" * 40 + "M" * 1000 + "T" * 40
        trimmed = trimmer.trim_text(text)
        assert len(trimmed) < 200  # bounded, far below the original 1080
        assert trimmed.startswith("H" * 40)
        assert trimmed.endswith("T" * 40)
        assert "characters omitted" in trimmed
        assert "1000 characters omitted" in trimmed  # exactly the middle

    def test_trim_view_is_non_mutating(self):
        trimmer = ObservationTrimmer(max_chars=50, keep_head=20, keep_tail=20)
        original = big_action(1, "x" * 500)
        view = View(steps=[original])
        trimmed_view = trimmer.trim_view(view)
        # Original step and view untouched: memory is the database.
        assert len(original.observations) == 500
        assert len(view.steps[0].observations) == 500
        assert len(trimmed_view.steps[0].observations) < 100
        assert trimmed_view.steps[0] is not original

    def test_trim_view_passes_other_steps_through(self):
        trimmer = ObservationTrimmer(max_chars=50, keep_head=20, keep_tail=20)
        task = TaskStep(task="do things")
        action = big_action(1, "y" * 500)
        out = trimmer.trim_view(View(steps=[task, action]))
        assert out.steps[0] is task  # non-ActionStep shared, not copied
        assert out.steps[1] is not action

    def test_trim_messages_truncates_tool_responses_only(self):
        trimmer = ObservationTrimmer(max_chars=50, keep_head=20, keep_tail=20)
        messages = [
            ChatMessage(role=MessageRole.USER, content="x" * 500),  # untouched
            ChatMessage(role=MessageRole.TOOL_RESPONSE, content=[{"type": "text", "text": "y" * 500}]),
        ]
        out = trimmer.trim_messages(messages)
        assert out[0] is messages[0]
        assert len(content_text(out[1].content)) < 100
        assert "characters omitted" in content_text(out[1].content)

    def test_validation(self):
        with pytest.raises(ValueError):
            ObservationTrimmer(max_chars=0)
        with pytest.raises(ValueError):
            ObservationTrimmer(max_chars=100, keep_head=60, keep_tail=60)


class TestMaskingCondenser:
    def _view(self, n: int) -> View:
        return View(steps=[big_action(i + 1, f"obs{i + 1} long " * 50) for i in range(n)])

    def test_masks_old_observations_keeps_recent(self):
        condenser = MaskingCondenser(keep_recent=2)
        view = self._view(4)
        out = condenser.condense(view)
        assert len(out) == 4  # structure preserved: no steps dropped
        assert out.steps[0].observations.startswith("[observation omitted")
        assert out.steps[1].observations.startswith("[observation omitted")
        assert "obs3" in out.steps[2].observations  # recent window untouched
        assert "obs4" in out.steps[3].observations

    def test_non_mutating(self):
        view = self._view(4)
        MaskingCondenser(keep_recent=1).condense(view)
        assert view.steps[0].observations.startswith("obs1")

    def test_idempotent_on_rolling_view(self):
        condenser = MaskingCondenser(keep_recent=1)
        view = condenser.condense(self._view(3))
        again = condenser.condense(view)  # re-condensing the rolling view
        # The masked placeholder is not re-masked and stays stable.
        assert again.steps[0].observations == view.steps[0].observations
        assert again.steps[1].observations == view.steps[1].observations

    def test_small_view_returned_unchanged(self):
        view = self._view(2)
        assert MaskingCondenser(keep_recent=2).condense(view) is view


class TestTokenAwareMaskingCondenser:
    """Budget-driven masking: the whole history stays visible until the request
    outgrows the budget, then the OLDEST observations go first. (The fixed
    keep-recent window above made workspace agents amnesic — they re-read the
    same files in circles — which is the regression this class pins down.)"""

    def _view(self, n: int, size: int = 1000) -> View:
        return View(steps=[make_action(i + 1, f"obs{i + 1} ".ljust(size, "x")) for i in range(n)])

    def test_history_stays_visible_while_it_fits(self):
        view = self._view(12)
        out = TokenAwareMaskingCondenser(max_tokens=10_000, keep_recent=2).condense(view)
        assert out is view  # nothing masked, not even step 1 of 12
        assert all(step.observations.startswith("obs") for step in out.steps)

    def test_masks_oldest_first_and_only_as_much_as_needed(self):
        view = self._view(6)  # ~1.5k estimated tokens
        condenser = TokenAwareMaskingCondenser(max_tokens=1_400, keep_recent=2)
        out = condenser.condense(view)
        assert len(out) == 6  # structure preserved: no steps dropped
        assert out.steps[0].observations.startswith("[observation omitted")
        assert out.steps[1].observations.startswith("obs2")  # fits again after ONE mask
        assert "obs6" in out.steps[5].observations

    def test_keeps_masking_until_under_budget(self):
        condenser = TokenAwareMaskingCondenser(max_tokens=1_000, keep_recent=2)
        out = condenser.condense(self._view(6))
        masked = [s.observations.startswith("[observation omitted") for s in out.steps]
        assert masked == [True, True, True, False, False, False]

    def test_recent_observations_are_protected(self):
        # Over budget, but only the protected window carries observations: nothing to do.
        view = self._view(4)
        assert TokenAwareMaskingCondenser(max_tokens=10, keep_recent=4).condense(view) is view

    def test_non_mutating_and_idempotent(self):
        view = self._view(6)
        condenser = TokenAwareMaskingCondenser(max_tokens=1_000, keep_recent=2)
        out = condenser.condense(view)
        assert view.steps[0].observations.startswith("obs1")  # memory untouched
        assert condenser.condense(out) is out  # under budget now → stable, no re-mask

    def test_rolling_view_masks_more_as_it_grows(self):
        condenser = TokenAwareMaskingCondenser(max_tokens=1_400, keep_recent=2)
        view = condenser.condense(self._view(6))
        assert sum(s.observations.startswith("[observation omitted") for s in view.steps) == 1
        view.steps.extend([make_action(7, "obs7 " + "x" * 995)])  # new step → over budget again
        view = condenser.condense(view)
        masked = [s.observations.startswith("[observation omitted") for s in view.steps]
        assert masked == [True, True, False, False, False, False, False]

    def test_no_limit_means_no_masking(self):
        view = self._view(6)
        assert TokenAwareMaskingCondenser(keep_recent=1).condense(view) is view  # no max_tokens, no budget

    def test_attached_token_budget_drives_the_limit(self):
        condenser = TokenAwareMaskingCondenser(keep_recent=2)
        condenser.budget = TokenBudget(input_limit=800, output_reserve=100)  # effective 700
        out = condenser.condense(self._view(6))
        masked = [s.observations.startswith("[observation omitted") for s in out.steps]
        assert masked == [True, True, True, True, False, False]

    def test_sizes_are_measured_after_trimming(self):
        # A giant observation the trimmer would cut does not count as giant.
        trimmer = ObservationTrimmer(max_chars=100, keep_head=40, keep_tail=40)
        view = View(steps=[make_action(1, "giant ".ljust(50_000, "y")), make_action(2, "small")])
        out = TokenAwareMaskingCondenser(max_tokens=500, keep_recent=1, trimmer=trimmer).condense(view)
        assert out is view

    def test_validation(self):
        with pytest.raises(ValueError):
            TokenAwareMaskingCondenser(max_tokens=0)
        with pytest.raises(ValueError):
            TokenAwareMaskingCondenser(keep_recent=0)

    def test_cjk_aware_estimate_is_heavier_than_chars_per_4(self):
        # 400 CJK characters are ~267 tokens, not the 100 a chars/4 estimate reports.
        assert estimate_tokens_cjk_aware("中文内容" * 100) == 267
        assert estimate_tokens("中文内容" * 100) == 100
        latin = "abcd" * 100
        assert estimate_tokens_cjk_aware(latin) == estimate_tokens(latin) == 100
        assert estimate_tokens_cjk_aware("") == 0


class TestLLMSummarizer:
    def test_summarize_builds_prompt_with_steps_and_prior_summary(self):
        model = SummaryFakeModel()
        summarizer = LLMSummarizer(model)
        steps = [big_action(1, "obs one"), big_action(2, "obs two")]
        result = summarizer.summarize(steps, prior_summary="PRIOR")
        assert result == "SUMMARY_TEXT"
        sent = str(model.last_messages)
        assert "obs one" in sent and "obs two" in sent
        assert "Previous summary:" in sent and "PRIOR" in sent
        # The structured tracking rules from the system prompt are present.
        assert "TASK_TRACKING" in sent

    def test_empty_output_raises_no_condensation(self):
        class EmptyModel(BaseModel):
            def generate(self, messages, **kwargs):
                return ChatMessage(role=MessageRole.ASSISTANT, content="  ")

        with pytest.raises(NoCondensationAvailableException):
            LLMSummarizer(EmptyModel(model_id="empty")).summarize([big_action(1, "x")])

    def test_model_failure_raises_no_condensation(self):
        class FailingModel(BaseModel):
            def generate(self, messages, **kwargs):
                raise RuntimeError("boom")

        with pytest.raises(NoCondensationAvailableException):
            LLMSummarizer(FailingModel(model_id="fail")).summarize([big_action(1, "x")])


class TestContextBuilder:
    def _memory(self, steps) -> "AgentMemory":
        from pyagent.memory.memory import AgentMemory

        memory = AgentMemory("You are a test agent.")
        memory.steps = list(steps)
        return memory

    def test_build_without_parts_renders_full_history(self):
        builder = ContextBuilder()
        memory = self._memory([TaskStep(task="the task"), big_action(1, "obs1")])
        messages = builder.build(memory)
        assert messages[0].role == MessageRole.SYSTEM
        sent = str([m.content for m in messages])
        assert "the task" in sent and "obs1" in sent

    def test_build_with_trimmer_bounds_observations_not_memory(self):
        trimmer = ObservationTrimmer(max_chars=80, keep_head=30, keep_tail=30)
        builder = ContextBuilder(trimmer=trimmer)
        memory = self._memory([big_action(1, "z" * 1000)])
        messages = builder.build(memory)
        assert "characters omitted" in str(messages)
        assert len(memory.steps[0].observations) == 1000  # database untouched

    def test_sync_is_incremental_and_reset_clears_state(self):
        calls = []

        class CountingCondenser(RecentStepsCondenser):
            def condense(self, view, agent_llm=None):
                calls.append(len(view))
                return super().condense(view, agent_llm)

        builder = ContextBuilder(condenser=CountingCondenser(keep_last=10))
        memory = self._memory([big_action(1, "a"), big_action(2, "b")])
        builder.build(memory)
        builder.build(memory)  # no new steps -> sync appends nothing
        assert calls == [2, 2]  # but the condenser is still consulted each build
        builder.reset()
        assert len(builder.view) == 0
        memory.steps.append(big_action(3, "c"))
        builder.build(memory)
        assert calls[-1] == 3  # reset view re-syncs from scratch

    def test_budget_exceeded_warns_but_returns_messages(self):
        budget = TokenBudget(input_limit=10, output_reserve=0)
        builder = ContextBuilder(budget=budget)
        memory = self._memory([big_action(1, "w" * 400)])
        messages = builder.build(memory)  # must not raise / not drop content
        assert "www" in str(messages)
        assert builder.headroom(messages) < 0


class TestAgentContextEngineWiring:
    def test_observation_trimmer_bounds_what_the_model_sees(self):
        model = FakeModel(
            [
                tool_call_msg("big_output", {}),
                ChatMessage(role=MessageRole.ASSISTANT, content="done"),
            ]
        )
        agent = ToolCallingAgent(
            tools=[BigOutputTool()],
            model=model,
            observation_trimmer=ObservationTrimmer(max_chars=200, keep_head=80, keep_tail=80),
        )
        assert agent.run(task="get big output") == "done"
        sent = str([m.content for m in model.last_messages])
        assert "characters omitted" in sent  # the model saw a trimmed observation
        # ...and the request stayed bounded (10k chars of A's never sent whole)
        assert "A" * 300 not in sent
        # Memory keeps the full output: the view is a projection, not the store.
        tool_step = next(s for s in agent.memory.steps if getattr(s, "observations", None))
        assert len(tool_step.observations) == 10_000

    def test_masking_condenser_in_agent_loop(self):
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
            condenser=MaskingCondenser(keep_recent=2),
        )
        assert agent.run(task="add thrice") == "done"
        sent = str([m.content for m in model.last_messages])
        assert "observation omitted" in sent  # the oldest observation was masked
        assert "4" in sent and "6" in sent  # recent observations stay visible
        # Memory still holds the real observations.
        first_tool_step = next(s for s in agent.memory.steps if getattr(s, "observations", None))
        assert first_tool_step.observations.strip() == "2"

    def test_budget_is_wired_into_condenser_as_hard_pressure(self):
        condenser = LLMSummarizingCondenser(model=SummaryFakeModel(), max_size=240)
        budget = TokenBudget(input_limit=50, output_reserve=10)
        agent = ToolCallingAgent(
            tools=[Adder()],
            model=FakeModel(),
            condenser=condenser,
            token_budget=budget,
        )
        assert agent._context_builder.budget is budget
        assert condenser.budget is budget
        # Token pressure from the budget alone (max_size=240 so EVENTS can't
        # fire) is a HARD requirement.
        view = View(steps=[big_action(i + 1, "pressure " * 100) for i in range(3)])
        assert condenser.condensation_requirement(view) == CondensationRequirement.HARD
