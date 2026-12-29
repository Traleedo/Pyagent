"""M9.1 observability tests: metrics registry, live step tracing, replay
tracing from the event-sourced store, and cached-token extraction."""

import json
import sqlite3
from types import SimpleNamespace

import pytest

from pyagent.context.base import View
from pyagent.core.monitor import Timing, TokenUsage
from pyagent.memory.memory import ActionStep, FinalAnswerStep, PlanningStep
from pyagent.model.models import BaseModel, _cached_tokens_from_usage
from pyagent.model.schema import ChatMessage, MessageRole
from pyagent.observability import (
    InMemoryTraceSink,
    JsonlTraceSink,
    MetricsRegistry,
    StepMetricsCollector,
    StepTraceCollector,
    attach_tracing,
    detach_tracing,
    export_run_trace,
)
from pyagent.runtime.agents import ToolCall, ToolCallingAgent
from pyagent.state.checkpoint import CheckpointStore
from pyagent.state.state import RunState, RunStatus, SessionState, ToolExecutionState, ToolExecutionStatus
from pyagent.tool import Tool

# ------------------------------------------------------------------------- #
# MetricsRegistry
# ------------------------------------------------------------------------- #


def test_metrics_registry_labeled_counters_and_text():
    registry = MetricsRegistry()
    registry.incr("tool_calls_total", labels={"tool": "calculator"})
    registry.incr("tool_calls_total", labels={"tool": "calculator"})
    registry.incr("tool_calls_total", labels={"tool": "search"})
    registry.incr("run_started_total")

    snapshot = registry.snapshot()
    assert snapshot["counters"] == {
        "run_started_total": 1,
        'tool_calls_total{tool="calculator"}': 2,
        'tool_calls_total{tool="search"}': 1,
    }
    text = registry.render_text()
    assert "pyagent_run_started_total 1" in text
    assert 'pyagent_tool_calls_total{tool="calculator"} 2' in text


def test_metrics_registry_duration_summary():
    registry = MetricsRegistry()
    registry.observe_duration("model_step_duration_seconds", 1.0)
    registry.observe_duration("model_step_duration_seconds", 3.0)
    stats = registry.snapshot()["durations"]["model_step_duration_seconds"]
    assert stats["count"] == 2
    assert stats["total"] == pytest.approx(4.0)
    assert stats["min"] == 1.0 and stats["max"] == 3.0 and stats["mean"] == 2.0


def test_step_metrics_collector_counts():
    registry = MetricsRegistry()
    collector = StepMetricsCollector(registry)

    action_step = _fake_action_step(
        0,
        tool_names=["calculator"],
        tokens=TokenUsage(input_tokens=100, output_tokens=10, cached_tokens=40),
    )
    action_step.timing = Timing(start_time=0.0, end_time=1.5)
    planning_step = PlanningStep(
        model_input_messages=[],
        model_output_message=ChatMessage(role=MessageRole.ASSISTANT, content="plan"),
        plan="p",
        timing=Timing(start_time=2.0, end_time=2.5),
        token_usage=TokenUsage(input_tokens=50, output_tokens=5),
    )
    error_step = _fake_action_step(1, error=ValueError("x"))
    error_step.timing = Timing(start_time=3.0, end_time=3.2)
    collector.on_step(action_step)
    collector.on_step(planning_step)
    collector.on_step(error_step)

    counters = registry.snapshot()["counters"]
    assert counters["model_steps_total"] == 2
    assert counters["planning_steps_total"] == 1
    assert counters["step_errors_total"] == 1
    assert counters['tool_calls_total{tool="calculator"}'] == 1
    assert counters["model_tokens_input_total"] == 150
    assert counters["model_tokens_output_total"] == 15
    assert counters["model_tokens_cached_total"] == 40  # the prompt-caching argument's data
    assert registry.snapshot()["durations"]["model_step_duration_seconds"]["count"] == 2


# ------------------------------------------------------------------------- #
# Live tracing: step callbacks -> spans
# ------------------------------------------------------------------------- #


class DummyTool:
    """Minimal duck-typed tool for the callback path (name attr is all we read)."""

    def __init__(self):
        self.name = "calculator"


def _fake_action_step(index, tool_names=(), tokens=None, error=None):
    timing = Timing(start_time=100.0 + index, end_time=101.0 + index)
    return ActionStep(
        step_number=index,
        timing=timing,
        model_input_messages=[],
        tool_calls=[ToolCall(name=n, arguments={}, id=f"c{index}") for n in tool_names],
        error=error,
        observations=None if error else "obs",
        token_usage=tokens,
    )


def test_attach_tracing_live_run_span_sequence():
    class ScriptedModel(BaseModel):
        def __init__(self):
            super().__init__(model_id="fake-model")
            self.called = False

        def generate(self, messages, **kwargs):
            if not self.called:
                self.called = True
                return ChatMessage(
                    role=MessageRole.ASSISTANT,
                    content=None,
                    tool_calls=[
                        {"id": "c1", "type": "function", "function": {"name": "dummy", "arguments": {}}}
                    ],
                    token_usage=TokenUsage(input_tokens=10, output_tokens=2),
                )
            return ChatMessage(role=MessageRole.ASSISTANT, content="done")

    class DummyRegisteredTool(Tool):
        name = "dummy"
        description = "Does nothing."
        inputs = {}
        output_type = "string"

        def forward(self):
            return "ok"

    sink = InMemoryTraceSink()
    agent = ToolCallingAgent(tools=[DummyRegisteredTool()], model=ScriptedModel())
    collector = attach_tracing(agent, sink, task="add two numbers")
    output = agent.run(task="add two numbers")
    assert output == "done"
    collector.finish(status="ok")

    kinds = [s.kind for s in sink.spans]
    # Two ActionSteps (tool-call turn + final-answer turn), then the answer
    # span; the run span is emitted last, closed by collector.finish().
    assert kinds == ["step", "step", "answer", "run"]
    run_span = sink.spans[-1]
    assert run_span.status == "ok"
    assert run_span.duration is not None and run_span.duration > 0
    assert run_span.attributes["task"] == "add two numbers"
    step_span = sink.spans[0]
    assert step_span.parent_span_id == run_span.span_id
    assert step_span.attributes["tool_calls"] == 1
    assert step_span.attributes["tokens"]["input_tokens"] == 10


def test_finished_collector_is_inert_and_can_be_detached():
    """Agents are cached across runs (chat turns, repeated delegations to one
    worker). A collector left hooked after its run used to keep appending
    later steps to its already-renamed trace file."""
    class PlainModel(BaseModel):
        def generate(self, messages, **kwargs):
            return ChatMessage(role=MessageRole.ASSISTANT, content="done")

    agent = ToolCallingAgent(tools=[], model=PlainModel())

    # Still hooked but finished: nothing more may be written through it.
    first_sink = InMemoryTraceSink()
    first = attach_tracing(agent, first_sink, task="first")
    agent.run(task="first")
    first.finish(status="ok")
    closed_at = len(first_sink.spans)
    agent.run(task="second")
    assert len(first_sink.spans) == closed_at

    # Detached: the next run gets exactly its own spans, once.
    detach_tracing(agent, first)
    second_sink = InMemoryTraceSink()
    second = attach_tracing(agent, second_sink, task="third")
    agent.run(task="third")
    second.finish(status="ok")
    detach_tracing(agent, second)
    assert [s.kind for s in second_sink.spans] == ["step", "answer", "run"]
    hooked = [cb for cbs in agent.step_callbacks._callbacks.values() for cb in cbs]
    assert not [cb for cb in hooked if getattr(cb, "__name__", "") == "on_step"]


def test_finish_is_idempotent_and_requires_start():
    sink = InMemoryTraceSink()
    collector = StepTraceCollector(sink, task="t")
    with pytest.raises(RuntimeError):
        collector.finish()
    import time

    collector.start(time.time())
    first = collector.finish(status="ok")
    again = collector.finish(status="error")
    assert first is again and first.status == "ok"
    assert len([s for s in sink.spans if s.kind == "run"]) == 1


# ------------------------------------------------------------------------- #
# Replay tracing: event-sourced store -> JSONL spans
# ------------------------------------------------------------------------- #


@pytest.fixture
def store_with_run(tmp_path):
    store = CheckpointStore(sqlite3.connect(str(tmp_path / "cp.db"), check_same_thread=False))
    store.set_up()
    session = SessionState(
        session_id="sess1", created_at=1.0, context={}, last_run_id="run1", metadata={}
    )
    run = RunState(
        run_id="run1",
        session_id="sess1",
        task="add numbers",
        status=RunStatus.SUCCESS,
        steps_number=1,
        steps=[],
        context_view=View(steps=[]),
        viewed_step_count=0,
        token_usage=TokenUsage(input_tokens=90, output_tokens=9),
        timing=Timing(start_time=10.0, end_time=14.0),
        error=None,
    )
    store.put(session, run)
    step = _fake_action_step(0, tool_names=["calculator"], tokens=TokenUsage(input_tokens=30, output_tokens=3))
    store.append_step("run1", "sess1", 0, step)
    store.save_tool_execution(
        ToolExecutionState(
            call_id="c1",
            run_id="run1",
            tool_name="calculator",
            arguments={"a": 1, "b": 2},
            status=ToolExecutionStatus.SUCCEEDED,
            result=None,
            timing=Timing(start_time=100.0, end_time=100.5),
        )
    )
    yield store
    store.close()


def test_export_run_trace_replay_from_store(store_with_run, tmp_path):
    path = tmp_path / "trace.jsonl"
    spans = export_run_trace(store_with_run, "run1", path)

    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [s.kind for s in spans] == ["run", "step", "tool"]

    run_span, step_span, tool_span = spans
    assert run_span.status == "ok"
    assert run_span.attributes["token_usage"]["total_tokens"] == 99
    assert step_span.parent_span_id == run_span.span_id
    assert step_span.attributes["tokens"]["cached_tokens"] == 0
    assert tool_span.parent_span_id == step_span.span_id  # parented by interval containment
    assert tool_span.status == "ok"
    assert tool_span.name == "calculator"
    # JSONL file mirrors the returned spans exactly (one JSON object per line)
    assert len(lines) == 3
    assert lines[0]["span_id"] == run_span.span_id
    assert lines[2]["attributes"]["status"] == "succeeded"


def test_export_run_trace_unknown_run(store_with_run, tmp_path):
    with pytest.raises(KeyError):
        export_run_trace(store_with_run, "nope", tmp_path / "x.jsonl")


def test_tool_status_mapping():
    from pyagent.observability.tracing import _tool_status

    assert _tool_status(ToolExecutionStatus.TIMEOUT) == "timeout"
    assert _tool_status(ToolExecutionStatus.FAILED) == "error"
    assert _tool_status(ToolExecutionStatus.DENIED) == "error"
    assert _tool_status(ToolExecutionStatus.SUCCEEDED) == "ok"


# ------------------------------------------------------------------------- #
# Cached-token extraction (model layer)
# ------------------------------------------------------------------------- #


def test_cached_tokens_openai_style():
    usage = SimpleNamespace(prompt_tokens_details=SimpleNamespace(cached_tokens=128))
    assert _cached_tokens_from_usage(usage) == 128


def test_cached_tokens_deepseek_style():
    usage = SimpleNamespace(prompt_cache_hit_tokens=64)
    assert _cached_tokens_from_usage(usage) == 64


def test_cached_tokens_missing_reports_zero():
    assert _cached_tokens_from_usage(SimpleNamespace(prompt_tokens=10, completion_tokens=2)) == 0
    assert _cached_tokens_from_usage(None) == 0


def test_token_usage_dict_includes_cached():
    usage = TokenUsage(input_tokens=10, output_tokens=5)
    assert usage.dict() == {
        "input_tokens": 10,
        "output_tokens": 5,
        "cached_tokens": 0,
        "total_tokens": 15,
    }
    assert usage.cached_tokens == 0  # default: providers without reporting stay valid


def test_final_answer_step_span_in_live_collector():
    sink = InMemoryTraceSink()
    collector = StepTraceCollector(sink, trace_id="t123", task="t")
    import time

    collector.start(time.time())
    # a real step precedes the answer — the answer span anchors to its end
    action = ActionStep(
        step_number=1,
        timing=Timing(start_time=5.0, end_time=5.1),
        model_output="working",
        is_final_answer=False,
    )
    collector.on_step(action)
    answer = FinalAnswerStep(output="42 — 这是最终答案")
    collector.on_step(answer)
    assert [s.kind for s in sink.spans] == ["step", "answer"]
    span = sink.spans[1]
    assert span.trace_id == "t123"
    # M10.3: no more empty zero-duration answer spans — they carry the answer
    # text and real timings (previously start=end=0.0, attributes={})
    assert span.attributes["answer"] == "42 — 这是最终答案"
    assert span.attributes["answer_chars"] > 0
    assert span.start_time == 5.1 and span.end_time >= 5.1
    assert span.duration is not None and span.duration >= 0


def test_action_step_span_carries_error_text():
    """The step span must record WHY it errored (has_error alone made trace
    diagnosis impossible — the actual message was lost)."""
    from pyagent.core.errors import AgentToolExecutionError

    sink = InMemoryTraceSink()
    collector = StepTraceCollector(sink, trace_id="t", task=None)
    error = AgentToolExecutionError("tool 'shell' timed out after 60s", None)
    step = ActionStep(
        step_number=1,
        timing=Timing(start_time=1.0, end_time=2.0),
        error=error,
    )
    collector.on_step(step)
    span = sink.spans[0]
    assert span.status == "error"
    assert span.attributes["has_error"] is True
    assert "timed out after 60s" in span.attributes["error"]


def test_planning_step_span_kind():
    sink = InMemoryTraceSink()
    collector = StepTraceCollector(sink, trace_id="t", task=None)
    step = PlanningStep(
        model_input_messages=[],
        model_output_message=ChatMessage(role=MessageRole.ASSISTANT, content="plan"),
        plan="plan it",
        timing=Timing(start_time=1.0, end_time=2.0),
        token_usage=TokenUsage(input_tokens=7, output_tokens=1),
    )
    collector.on_step(step)
    span = sink.spans[0]
    assert span.kind == "planning"
    assert span.attributes["tokens"]["input_tokens"] == 7
