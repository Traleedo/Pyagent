"""Tracing: spans for runs, steps, and tool executions.

Two collection paths behind one span model:

1. **Live** — ``attach_tracing(agent, sink)`` registers step callbacks, so
   every finalized ActionStep / PlanningStep / FinalAnswerStep becomes a
   span. Zero changes to the agent loop.
2. **Replay** — ``export_run_trace(store, run_id, path)`` rebuilds the same
   span shapes from the event-sourced CheckpointStore (runs -> steps ->
   tool executions), including tool spans with their persisted status and
   timing. Works for any past run, no runtime coupling.

Spans are flat records with an optional ``parent_span_id`` — good enough
to reconstruct hierarchy (run > step > tool) without shipping a graph
library.
"""

from __future__ import annotations

import json
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..memory.memory import ActionStep, FinalAnswerStep, PlanningStep
from ..state.state import ToolExecutionStatus

if TYPE_CHECKING:
    from ..runtime.agents import MultiStepAgent
    from ..state.checkpoint import CheckpointStore

# Step classes whose callbacks we register (FinalAnswerStep closes the run).
_TRACED_STEP_CLASSES = (ActionStep, PlanningStep, FinalAnswerStep)


def _tokens_dict(token_usage) -> dict | None:
    """Normalize a step's token usage (live: TokenUsage, replayed: dict)."""
    if token_usage is None:
        return None
    return token_usage.dict() if hasattr(token_usage, "dict") else dict(token_usage)


@dataclass
class Span:
    """One timed operation in a run's trace."""

    name: str
    kind: str  # "run" | "step" | "planning" | "answer" | "tool"
    trace_id: str
    span_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    parent_span_id: str | None = None
    start_time: float = 0.0
    end_time: float = 0.0
    status: str = "ok"  # "ok" | "error" | "timeout"
    attributes: dict[str, Any] = field(default_factory=dict)

    @property
    def duration(self) -> float | None:
        if self.end_time and self.end_time >= self.start_time:
            return self.end_time - self.start_time
        return None

    def dict(self) -> dict:
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "name": self.name,
            "kind": self.kind,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration": self.duration,
            "status": self.status,
            "attributes": self.attributes,
        }


class TraceSink:
    """Where finished spans go. Subclass and override ``emit``."""

    def emit(self, span: Span) -> None:
        raise NotImplementedError


class InMemoryTraceSink(TraceSink):
    """Collects spans in a list — the test seam and the simplest backend."""

    def __init__(self) -> None:
        self.spans: list[Span] = []

    def emit(self, span: Span) -> None:
        self.spans.append(span)


class JsonlTraceSink(TraceSink):
    """Appends one JSON object per span to a file. Thread-safe."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = threading.Lock()

    def emit(self, span: Span) -> None:
        line = json.dumps(span.dict(), ensure_ascii=False)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")


# ---------------------------------------------------------------------- #
# Live collection: step callbacks -> spans
# ---------------------------------------------------------------------- #


class StepTraceCollector:
    """Builds step spans from the agent's ``step_callbacks`` hook.

    Usage::

        sink = JsonlTraceSink("trace.jsonl")
        collector = attach_tracing(agent, sink)
        output = agent.run(task)
        collector.finish(status="ok")   # closes the run span
    """

    def __init__(self, sink: TraceSink, trace_id: str | None = None, task: str | None = None):
        self.sink = sink
        self.trace_id = trace_id or uuid.uuid4().hex[:16]
        self.task = task
        self._run_span: Span | None = None
        self._last_step_span: Span | None = None
        self._step_count = 0
        self._run_closed = False
        self._lock = threading.Lock()

    # -- lifecycle -------------------------------------------------------- #

    def start(self, start_time: float) -> Span:
        with self._lock:
            if self._run_span is not None:
                return self._run_span
            self._run_span = Span(
                name=f"run: {self.task[:64]}" if self.task else "run",
                kind="run",
                trace_id=self.trace_id,
                start_time=start_time,
                end_time=start_time,  # closed by finish()
                attributes={"task": self.task},
            )
            return self._run_span

    def finish(self, status: str = "ok", end_time: float | None = None) -> Span:
        import time

        with self._lock:
            if self._run_span is None:
                raise RuntimeError("finish() called before start().")
            if self._run_closed:
                return self._run_span
            self._run_closed = True
            self._run_span.end_time = end_time if end_time is not None else time.time()
            self._run_span.status = status
            self.sink.emit(self._run_span)
            return self._run_span

    # -- step callbacks (signature: callback(step, agent=agent)) ---------- #

    def on_step(self, step: ActionStep | PlanningStep | FinalAnswerStep, agent=None) -> None:
        if self._run_closed:
            return  # a finished collector is inert (it may still be hooked until detached)
        timing = getattr(step, "timing", None)
        start = getattr(timing, "start_time", 0.0) or 0.0
        end = getattr(timing, "end_time", None) or start

        with self._lock:
            parent_id = self._run_span.span_id if self._run_span else None
            if isinstance(step, FinalAnswerStep):
                # FinalAnswerStep is transient (no timing of its own): anchor
                # the span to the last real step and carry the ANSWER TEXT —
                # an empty zero-duration span reads like a failure.
                import time as _time

                now = _time.time()
                answer_text = step.output if isinstance(step.output, str) else str(step.output or "")
                span = Span(
                    name="final answer",
                    kind="answer",
                    trace_id=self.trace_id,
                    parent_span_id=parent_id,
                    start_time=self._last_step_span.end_time if self._last_step_span else now,
                    end_time=now,
                    attributes={
                        "answer_chars": len(answer_text),
                        "answer": answer_text[:400],
                    },
                )
                self._emit_span_locked(span)
                return

            token_usage = getattr(step, "token_usage", None)
            error = getattr(step, "error", None)
            error_text = (
                f"{type(error).__name__}: {error}"[:300] if error is not None else None
            )
            if isinstance(step, PlanningStep):
                span = Span(
                    name=f"planning: {getattr(step, 'plan', '') or ''}".strip()[:72],
                    kind="planning",
                    trace_id=self.trace_id,
                    parent_span_id=parent_id,
                    start_time=start,
                    end_time=end,
                    status="error" if error else "ok",
                    attributes={
                        "tokens": _tokens_dict(token_usage),
                        **({"error": error_text} if error_text else {}),
                    },
                )
            else:  # ActionStep
                self._step_count += 1
                observations = getattr(step, "observations", None) or ""
                span = Span(
                    name=f"step {self._step_count}",
                    kind="step",
                    trace_id=self.trace_id,
                    parent_span_id=parent_id,
                    start_time=start,
                    end_time=end,
                    status="error" if error else "ok",
                    attributes={
                        "tool_calls": len(getattr(step, "tool_calls", None) or []),
                        "has_error": error is not None,
                        **({"error": error_text} if error_text else {}),
                        "observation_chars": len(observations),
                        "tokens": _tokens_dict(token_usage),
                    },
                )
            self._last_step_span = span
            self._emit_span_locked(span)

    def _emit_span_locked(self, span: Span) -> None:
        # Emit under the lock so span ordering stays deterministic.
        self.sink.emit(span)


def attach_tracing(
    agent: "MultiStepAgent",
    sink: TraceSink,
    trace_id: str | None = None,
    task: str | None = None,
) -> StepTraceCollector:
    """Register a collector on the agent's step callbacks and start its run span.

    The caller closes the run span via ``collector.finish(status=...)`` after
    the run — explicit, like every state transition in this runtime.
    """
    import time

    collector = StepTraceCollector(sink, trace_id=trace_id, task=task)
    collector.start(time.time())
    for step_cls in _TRACED_STEP_CLASSES:
        agent.step_callbacks.register(step_cls, collector.on_step)
    return collector


def detach_tracing(agent: "MultiStepAgent", collector: "StepTraceCollector | None") -> None:
    """Unhook a collector after its run.

    Agents are cached across runs (chat turns, repeated delegations to one
    worker): without detaching, every earlier collector stays registered and
    keeps writing later steps into its already-renamed trace file."""
    if collector is None:
        return
    for step_cls in _TRACED_STEP_CLASSES:
        agent.step_callbacks.unregister(step_cls, collector.on_step)


# ---------------------------------------------------------------------- #
# Replay: event-sourced store -> spans (works for any past run)
# ---------------------------------------------------------------------- #


def export_run_trace(store: "CheckpointStore", run_id: str, path: str | Path) -> list[Span]:
    """Rebuild a run's trace from the persisted event stream into a JSONL file.

    Hierarchy: run span > step spans (in step_index order) > tool spans
    (parented to the step whose interval contains the tool's start time).
    Returns the spans in emission order as well.
    """
    sink = JsonlTraceSink(path)
    run = store.get(run_id)
    if run is None:
        raise KeyError(f"Run '{run_id}' not found; cannot export a trace.")
    run_span = Span(
        name=f"run: {(run.task or '')[:64]}",
        kind="run",
        trace_id=run_id,
        span_id=f"{run_id}:run",
        start_time=run.timing.start_time or 0.0,
        end_time=run.timing.end_time or (run.timing.start_time or 0.0),
        status="ok" if run.status.value == "success" else run.status.value,
        attributes={
            "task": run.task,
            "steps_number": run.steps_number,
            "token_usage": _tokens_dict(run.token_usage),
        },
    )
    sink.emit(run_span)

    spans: list[Span] = [run_span]
    step_spans: list[Span] = []
    for index, step in enumerate(store.load_steps(run_id, rehydrate=True)):
        timing = getattr(step, "timing", None)
        start = getattr(timing, "start_time", 0.0) or 0.0
        end = getattr(timing, "end_time", None) or start
        token_usage = getattr(step, "token_usage", None)
        error = getattr(step, "error", None)
        if isinstance(step, FinalAnswerStep):
            kind, name = "answer", "final answer"
        elif isinstance(step, PlanningStep):
            kind, name = "planning", f"planning step {index + 1}"
        else:
            kind, name = "step", f"step {index + 1}"
        span = Span(
            name=name,
            kind=kind,
            trace_id=run_id,
            span_id=f"{run_id}:step:{index}",
            parent_span_id=run_span.span_id,
            start_time=start,
            end_time=end,
            status="error" if error else "ok",
            attributes={"tokens": _tokens_dict(token_usage)},
        )
        sink.emit(span)
        spans.append(span)
        step_spans.append(span)

    for tool_state in store.load_tool_executions(run_id):
        timing = tool_state.timing
        start = timing.start_time or 0.0
        end = timing.end_time or start
        parent_id = run_span.span_id
        for step_span in step_spans:
            if step_span.start_time <= start <= (step_span.end_time or start):
                parent_id = step_span.span_id
                break
        span = Span(
            name=tool_state.tool_name,
            kind="tool",
            trace_id=run_id,
            span_id=f"{run_id}:tool:{tool_state.call_id or uuid.uuid4().hex[:8]}",
            parent_span_id=parent_id,
            start_time=start,
            end_time=end,
            status=_tool_status(tool_state.status),
            attributes={"call_id": tool_state.call_id, "status": tool_state.status.value},
        )
        sink.emit(span)
        spans.append(span)
    return spans


def _tool_status(status: ToolExecutionStatus) -> str:
    if status in (ToolExecutionStatus.TIMEOUT,):
        return "timeout"
    if status in (ToolExecutionStatus.FAILED, ToolExecutionStatus.DENIED):
        return "error"
    return "ok"
