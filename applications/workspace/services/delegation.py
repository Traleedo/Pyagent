"""Delegation runner: how a worker or a ``task`` sub-agent executes ONE
delegated task inside the workbench.

The framework reaches a child agent through two paths — ``managed_agents``
(a bound worker, called like a tool) and the ``task`` tool (an ephemeral
child). Both used to run the child synchronously and invisibly: the UI showed
one "running" card for minutes, nothing was traced, and 停止 never reached the
child. Both now go through this runner, so every delegation is:

- STREAMED — each tool call the child makes is forwarded to the parent's
  session channel (the reporter ChatService installs as ``_delegation_progress``);
- TRACED — one JSONL trace per delegation, renamed to the child's framework
  run id so the delegation card can link to it;
- INTERRUPTIBLE — aborted as soon as the parent agent is interrupted
  (``interrupt_parent``, see workspace_agent);
- CHECKPOINTED — the run row ends SUCCESS / ERROR / PAUSED, never a
  crash-ambiguous RUNNING (``run(stream=True)`` returns before the framework
  writes its terminal checkpoint; the chat consumer fills the same gap for
  the main agent);
- BOUNDED — by the child's own step budget and tool timeouts.
"""

from __future__ import annotations

import uuid
from pathlib import Path

from pyagent.core.errors import AgentMaxStepsError
from pyagent.memory.memory import ActionStep, FinalAnswerStep
from pyagent.state import RunStatus

from .workspace_agent import _interrupted


class DelegationRunner:
    """Runs one delegated task on ``agent``; installed as ``agent._delegation_runner``."""

    def __init__(self, traces_dir: Path, file_prefix: str = "delegation"):
        self.traces_dir = Path(traces_dir)
        self.file_prefix = file_prefix

    def __call__(self, agent, task: str, additional_args: dict | None = None) -> str:
        from pyagent.observability.tracing import JsonlTraceSink, attach_tracing, detach_tracing

        trace_path = self.traces_dir / f"{self.file_prefix}-{uuid.uuid4().hex[:12]}.jsonl"
        try:
            collector = attach_tracing(
                agent, JsonlTraceSink(trace_path), task=f"[{agent.display_name}] {task[:200]}",
            )
        except Exception:
            collector = None  # tracing must never block a delegation

        # A persistent worker is delegated to again and again: each task starts
        # with a clean checklist so an earlier delegation's open items can never
        # read as "work remains" for this one.
        todo_store = getattr(agent, "_workspace_todo_store", None)
        if todo_store is not None:
            try:
                if todo_store.read():
                    todo_store.write([])
            except Exception:
                pass
        reporter = getattr(agent, "_delegation_progress", None)
        sink = reporter.for_agent(agent) if reporter is not None else None

        final = None
        failed = False
        try:
            for element in agent.run(task=task, additional_args=additional_args, reset=True,
                                     stream=True, return_full_result=True):
                if isinstance(element, FinalAnswerStep):
                    final = element.output
                if sink is not None:
                    try:
                        sink(element)
                    except Exception:
                        pass  # a UI-side failure must not break the delegated work
            answer = final if isinstance(final, str) else ("" if final is None else str(final))
        except Exception as error:
            failed = True
            _finalize_run(agent, error=f"{type(error).__name__}: {error}")
            raise
        else:
            if _finalize_run(agent) is RunStatus.MAX_STEPS_ERROR:
                # The member was stopped by its own budget: what it "answered"
                # is the summary it was forced to give — sometimes literally a
                # "Calling tools: [...]" draft. The caller must not read that
                # as a report (tracked: "the coder is mid-work", then the
                # coordinator kept polling instead of re-delegating).
                answer = (
                    f"[NOT FINISHED] Team member '{agent.display_name}' ran out of its step budget "
                    f"({agent.max_steps} steps); the text below is only the mid-task summary it was "
                    "forced to give. Whatever it wrote to the workspace is still there — check the "
                    "current state, then delegate what remains as a smaller task.\n\n" + answer
                )
            return answer
        finally:
            # finish FIRST (the sink holds the original path), then rename the
            # whole file to the child's framework run id; then unhook — the
            # worker instance outlives this delegation.
            if collector is not None:
                try:
                    collector.finish(status="error" if failed else "ok")
                except Exception:
                    pass
            detach_tracing(agent, collector)
            framework_id = getattr(agent, "current_run_id", None)
            if framework_id:
                try:
                    if trace_path.exists():
                        trace_path.rename(trace_path.with_name(f"{framework_id[:16]}.jsonl"))
                except OSError:
                    pass


def _finalize_run(agent, *, error: str | None = None) -> RunStatus | None:
    """Write the delegated run's terminal checkpoint row; returns its status
    (the status is decided even when no store is attached)."""
    from pyagent.state import RunStatus

    if error is not None:
        # An interrupted child already checkpointed itself as PAUSED —
        # pause is terminal intent and must not be overwritten by ERROR.
        try:
            if _can_checkpoint(agent) and not _interrupted(agent):
                agent._checkpoint_terminal(RunStatus.ERROR, error=error)
        except Exception:
            pass  # a checkpoint failure must not mask the delegated work's result
        return None

    steps = getattr(agent.memory, "steps", None) or []
    last = steps[-1] if steps else None
    # The framework flags AgentMaxStepsError on the last step — unless that
    # step already carried a (bounced-reply) error, so read the budget off
    # the step number as well.
    exhausted = isinstance(getattr(last, "error", None), AgentMaxStepsError) or (
        isinstance(last, ActionStep) and not last.is_final_answer
        and getattr(last, "step_number", None) == int(getattr(agent, "max_steps", 0) or 0)
    )
    terminal = RunStatus.MAX_STEPS_ERROR if exhausted else RunStatus.SUCCESS
    try:
        if _can_checkpoint(agent):
            agent._checkpoint_terminal(terminal)
    except Exception:
        pass  # a checkpoint failure must not mask the delegated work's result
    return terminal


def _can_checkpoint(agent) -> bool:
    return getattr(agent, "checkpoint_store", None) is not None and getattr(agent, "current_run_id", None) is not None
