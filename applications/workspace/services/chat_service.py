"""Chat service: session runs, runtime-generator → event translation.

One background thread per run consumes ``agent.run(task, stream=True)``,
translating real runtime yields into the unified event protocol (events.py)
while persisting durable rows (messages/tool logs). Nothing here is simulated
— every event's data comes from the corresponding runtime object.

Yield → event mapping (see MultiStepAgent._run_stream / ToolCallingAgent):
    ChatMessageStreamDelta → message_started / message_delta
    ToolCall               → tool_started (agent_handoff when the name is a
                              managed worker)
    ToolOutput             → tool_completed / agent_handoff_completed
    PlanningStep           → planning_step
    ReflectionStep         → reflection (structured self-check from StepPolicy)
    ReportStep             → progress_report (user-facing update, never in context)
    ActionStep             → step_completed (error field when the step failed;
                              tool errors surface as step errors in the runtime,
                              so pending calls are marked failed with it)
    FinalAnswerStep        → message_completed + run_completed
    AgentError (raise)     → run_failed, or execution_interrupted when the
                             interrupt_switch was set (checkpoint → PAUSED,
                             resumable)

Durable rows: the user turn; per text segment one assistant row (streaming →
done); per tool call one tool row (status + duration + result preview). A page
reload replays history from these rows alone.

History replay: a live agent holds conversation state in RAM. After restart —
or on regenerate — the workspace rebuilds a fresh agent and re-injects prior
turns as TaskStep + FinalAnswerStep pairs, giving the model condensed
conversation context (actions of past turns are intentionally not replayed).
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from pyagent.memory.memory import FinalAnswerStep, TaskStep  # noqa: F401 (FinalAnswerStep: yield type)
from pyagent.memory.memory import ReflectionStep, ReportStep
from pyagent.model.schema import ChatMessageStreamDelta
from pyagent.runtime.agents import ActionOutput, ActionStep, PlanningStep, ToolCall, ToolOutput

from ..events import (
    AGENT_HANDOFF,
    AGENT_HANDOFF_COMPLETED,
    Event,
    EventBroker,
    MESSAGE_COMPLETED,
    MESSAGE_DELTA,
    MESSAGE_STARTED,
    PLANNING_STEP,
    REFLECTION,
    REPORT,
    RUN_COMPLETED,
    RUN_FAILED,
    RUN_STARTED,
    RUN_INTERRUPTED,
    STEP_COMPLETED,
    STREAM_CLOSED,
    TOOL_COMPLETED,
    TOOL_FAILED,
    TOOL_STARTED,
    session_channel,
)
from ..store import WorkspaceStore
from .agent_factory import AgentFactory

_TITLE_MAX = 40
_PERSIST_INTERVAL = 0.5
_RESULT_PREVIEW = 2000

#: Capability-checkbox → builtin plugin tool names (kept in sync with
#: agent_factory's map; shared semantics, duplicated to avoid an import cycle).
_FILE_TOOL_NAMES = {"read_file", "write_file", "edit_file", "list_dir", "glob", "grep", "apply_patch"}
_MEMORY_TOOL_NAMES = {"memory_add", "memory_search", "memory_forget"}
_PYTHON_TOOL_NAMES = {"python_exec"}
_WEB_TOOL_NAMES = {"web_fetch", "web_search"}
_TASK_TOOL_NAMES = {"todo_write", "todo_read"}


def _effective_tool_names(agent_row: dict) -> set[str]:
    wanted = set(agent_row.get("tool_names") or [])
    if agent_row.get("enable_file_tools"):
        wanted |= _FILE_TOOL_NAMES
    if agent_row.get("enable_memory"):
        wanted |= _MEMORY_TOOL_NAMES
    if agent_row.get("enable_python"):
        wanted |= _PYTHON_TOOL_NAMES
    if agent_row.get("enable_web"):
        wanted |= _WEB_TOOL_NAMES
    if agent_row.get("enable_tasks"):
        wanted |= _TASK_TOOL_NAMES
    return wanted


def _classify_tool_status(error_text: str) -> str:
    text = (error_text or "").lower()
    if "permission denied" in text:
        return "denied"
    if "timed out" in text or "timeout" in text:
        return "timeout"
    return "failed"


def _tool_call_record(name: str, arguments, display_name: str | None = None) -> dict:
    """Durable tool-call descriptor. A worker agent's display name rides along
    so history replay shows the same label the live card did."""
    record = {"name": name, "arguments": arguments or {}}
    if display_name and display_name != name:
        record["display_name"] = display_name
    return record


class _DelegationReporter:
    """Factory of per-delegation sinks. ChatService installs one on every
    worker / sub-agent a session's agent can delegate to; the DelegationRunner
    asks it for a sink at the start of each delegated run."""

    def __init__(self, service: "ChatService", session_id: str, workspace_id: str | None):
        self.service = service
        self.session_id = session_id
        self.workspace_id = workspace_id

    def for_agent(self, agent) -> "_DelegationSink":
        # Fresh sink per delegation: a persistent worker is delegated to again
        # and again, and each task keeps its own pending-call bookkeeping.
        owner = getattr(agent, "display_name", None) or getattr(agent, "name", None) or "worker"
        return _DelegationSink(self.service, self.session_id, self.workspace_id, owner=owner)


class _DelegationSink:
    """Forwards ONE delegated run's tool calls onto the parent's session
    channel as nested rows + events, so a worker is visible while it works
    instead of being a single "running" card for minutes."""

    def __init__(self, service: "ChatService", session_id: str, workspace_id: str | None, owner: str):
        self.service = service
        self.session_id = session_id
        self.owner = owner
        self.state = _RunState(service.store, service.broker, session_id,
                               run_id=uuid.uuid4().hex, workspace_id=workspace_id)
        self.prefix = uuid.uuid4().hex[:6]  # ids must not collide with the parent's own calls

    def __call__(self, element) -> None:
        if isinstance(element, ToolCall):
            call_id = f"{self.prefix}:{element.id}"
            self.state.pending_calls[call_id] = {
                "name": element.name, "arguments": element.arguments, "start": time.time(),
            }
            self.service._publish(self.session_id, Event(event=TOOL_STARTED, session_id=self.session_id, data={
                "call_id": call_id, "tool_name": element.name, "arguments": element.arguments,
                "owner": self.owner, "nested": True, "handoff": False,
            }))
        elif isinstance(element, ToolOutput):
            call_id = f"{self.prefix}:{element.id}"
            pending = self.state.pending_calls.pop(call_id, None)
            if pending is None:
                return
            self.service._publish(self.session_id, self.service._record_tool_output(
                self.session_id, self.state, call_id, pending, element, owner=self.owner))


class RunConflictError(RuntimeError):
    """Another run is already active on the session."""


class ChatError(RuntimeError):
    pass


@dataclass
class RunHandle:
    run_id: str
    session_id: str
    agent: object
    thread: threading.Thread
    started_at: float = field(default_factory=time.time)
    collector: object = None  # M9 StepTraceCollector (run span lifecycle)
    trace_id: str | None = None
    trace_path: str | None = None  # JSONL file written during the run


class ChatService:
    def __init__(self, store: WorkspaceStore, broker: EventBroker, agent_factory: AgentFactory,
                 plugin_service=None, interaction_hub=None):
        self.store = store
        self.broker = broker
        self.agent_factory = agent_factory
        self.plugin_service = plugin_service
        self.interaction_hub = interaction_hub
        self._lock = threading.Lock()
        self._runs: dict[str, RunHandle] = {}

    # ------------------------------------------------------------------
    # hot tool registration: plugin registry changed → patch live agents
    # ------------------------------------------------------------------

    def hot_refresh_tools(self, workspace_id: str) -> None:
        """Register newly available bound tools into agents that are currently
        running (their ToolRegistry is a live view; the framework allows
        post-construction registration)."""
        if self.plugin_service is None:
            return
        workspace = self.store.get_workspace(workspace_id)
        if workspace is None:
            return
        with self._lock:
            handles = list(self._runs.values())
        for handle in handles:
            session = self.store.get_session(handle.session_id)
            if session is None or session["workspace_id"] != workspace_id:
                continue
            agent_row = self.store.get_agent(session["agent_id"]) if session.get("agent_id") else None
            if agent_row is None:
                continue
            wanted = _effective_tool_names(agent_row)
            agent = handle.agent
            master = self.plugin_service.master_registry(workspace_id, workspace["root_path"])
            for name in sorted(wanted):
                if name not in agent.tool_registry:
                    tool = master.get(name)
                    if tool is not None:
                        try:
                            agent.tool_registry.register(tool)
                            agent.tools = agent.tool_registry.tools
                        except Exception:
                            pass

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------

    def chat(self, session_id: str, text: str) -> dict:
        return self._start_run(session_id, text)

    def regenerate(self, session_id: str) -> dict:
        """Discard the tail after the last user turn and re-run it. The user
        row stays in place; only assistant/tool rows after it are replaced."""
        rows = self.store.list_messages(session_id)
        last_user = next((r for r in reversed(rows) if r["role"] == "user"), None)
        if last_user is None:
            raise ChatError("没有可重新生成的用户消息")
        removed = self.store.delete_messages_from(session_id, last_user["seq"] + 1)
        agent_id = self._agent_id_for(session_id)
        if agent_id:
            self.agent_factory.invalidate(agent_id)
        return self._start_run(session_id, last_user["content"] or "",
                               replay_history=True, removed=removed, skip_user_row=True)

    def stop(self, session_id: str) -> dict:
        handle = self._runs.get(session_id)
        if handle is None or not handle.thread.is_alive():
            return {"stopped": False, "reason": "no active run"}
        # A run blocked on a pending approval/question card would otherwise
        # wait out the full timeout — resolve everything negatively so the
        # interrupt lands immediately (fail closed, same as the approver).
        hub = self.interaction_hub
        if hub is not None:
            for req in hub.pending(session_id):
                if req["kind"] == "approval":
                    hub.respond(session_id, req["request_id"], approved=False)
                else:
                    hub.respond(session_id, req["request_id"], answer="")
        handle.agent.interrupt_switch = True
        return {"stopped": True, "run_id": handle.run_id}

    def active_run(self, session_id: str) -> dict | None:
        handle = self._runs.get(session_id)
        if handle is not None and handle.thread.is_alive():
            return {"run_id": handle.run_id, "started_at": handle.started_at}
        return None

    # ------------------------------------------------------------------
    # lifecycle: restarts must never look like a run vanished mid-air
    # ------------------------------------------------------------------

    def pause_orphaned_runs(self) -> None:
        """Startup sweep: runs left RUNNING by a previous process kill become
        PAUSED — the honest state (interrupted, resumable) instead of a
        crash-ambiguous row the UI reads as "still going"."""
        for workspace in self.store.list_workspaces():
            try:
                cp = self.agent_factory.checkpoint_store(workspace["root_path"])
            except Exception:
                continue
            try:
                for run in cp.list_runs():
                    if run.get("status") == "running" and run.get("run_id"):
                        cp.conn.execute(
                            "UPDATE runs SET status='paused' WHERE run_id=?",
                            (run["run_id"],),
                        )
                        cp.conn.commit()
            except Exception:
                continue  # one broken workspace must not block the sweep

    def shutdown_active_runs(self) -> None:
        """Lifespan shutdown: give every LIVE run a PAUSED checkpoint before
        the process exits, so a restart kills the thread but not the
        resumability semantics."""
        with self._lock:
            handles = list(self._runs.values())
        for handle in handles:
            agent = handle.agent
            try:
                agent.interrupt_switch = True
                if (getattr(agent, "checkpoint_store", None) is not None
                        and getattr(agent, "current_run_id", None)):
                    agent._checkpoint_interrupted()
            except Exception:
                pass  # best effort — the process is going down either way

    # ------------------------------------------------------------------
    # checkpoint runs: listing + resume (framework CheckpointStore, M9)
    # ------------------------------------------------------------------

    def _checkpoint_store(self, workspace: dict):
        return self.agent_factory.checkpoint_store(workspace["root_path"])

    def list_runs(self, session_id: str) -> list[dict]:
        """Framework checkpoint run summaries for this chat session."""
        session = self.store.get_session(session_id)
        if session is None:
            raise ChatError("会话不存在")
        workspace = self.store.get_workspace(session["workspace_id"])
        if workspace is None:
            return []
        try:
            runs = self._checkpoint_store(workspace).list_runs(session_id=session_id)
        except Exception:
            return []
        for run in runs:
            run["resumable"] = run["status"] in ("paused", "running")
        return runs

    def read_trace(self, session_id: str, trace_id: str) -> list[dict]:
        """Read a run's JSONL trace (M9 spans), oldest first."""
        session = self.store.get_session(session_id)
        if session is None:
            raise ChatError("会话不存在")
        workspace = self.store.get_workspace(session["workspace_id"])
        if workspace is None:
            return []
        path = Path(workspace["root_path"]) / ".pyagent" / "traces" / f"{trace_id}.jsonl"
        if not path.exists():
            raise ChatError(f"trace 不存在: {trace_id}")
        spans = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    spans.append(json.loads(line))
                except ValueError:
                    continue
        return spans

    def resume(self, session_id: str) -> dict:
        """Resume the session's latest paused/interrupted checkpoint run.

        The agent instance is keyed by the stable session id, so resume works
        even after a server restart (the framework rehydrates memory + context
        view from the checkpoint event stream and skips completed tool calls).
        """
        session = self.store.get_session(session_id)
        if session is None:
            raise ChatError("会话不存在")
        if not session.get("agent_id"):
            raise ChatError("会话未绑定 Agent")
        with self._lock:
            handle = self._runs.get(session_id)
            if handle is not None and handle.thread.is_alive():
                raise RunConflictError("该会话正在运行中，请先停止")

        workspace = self.store.get_workspace(session["workspace_id"])
        agent_row = self.store.get_agent(session["agent_id"])
        try:
            agent = self.agent_factory.get_agent(agent_row, workspace, session_id=session_id)
        except RuntimeError as e:
            raise ChatError(str(e)) from e
        self._wire_delegations(session_id, session["workspace_id"], agent)

        runs = self._checkpoint_store(workspace).list_runs(session_id=session_id)
        target = next((r for r in runs if r["status"] in ("paused", "running")), None)
        if target is None:
            raise ChatError("没有可恢复的暂停运行")

        run_id = uuid.uuid4().hex
        handle = RunHandle(run_id=run_id, session_id=session_id, agent=agent, thread=None)
        self._attach_tracing(handle, workspace, task=target.get("task") or "resumed run")
        handle.thread = threading.Thread(
            target=self._consume,
            args=(session_id, session["workspace_id"], agent, run_id,
                  target.get("task") or "", 0, False),
            kwargs={
                "collector": handle.collector,
                "trace_path": handle.trace_path,
                "build_generator": (
                    lambda checkpoint_run_id=target["run_id"]:
                    agent.resume(checkpoint_run_id, stream=True)
                ),
                "resumed_from": target["run_id"],
            },
            name=f"chat-resume-{session_id[:8]}",
            daemon=True)
        with self._lock:
            self._runs[session_id] = handle

        self._publish(session_id, Event(event=RUN_STARTED, session_id=session_id, data={
            "run_id": run_id, "task": target.get("task") or "", "resumed_from": target["run_id"],
        }))
        handle.thread.start()
        return {"run_id": run_id, "resumed_checkpoint_run": target["run_id"]}

    # ------------------------------------------------------------------

    def _agent_id_for(self, session_id: str) -> str | None:
        session = self.store.get_session(session_id)
        return session.get("agent_id") if session else None

    def _start_run(self, session_id: str, text: str, replay_history: bool = False,
                   removed: int = 0, skip_user_row: bool = False) -> dict:
        text = (text or "").strip()
        if not text:
            raise ChatError("消息不能为空")
        session = self.store.get_session(session_id)
        if session is None:
            raise ChatError("会话不存在")
        if not session.get("agent_id"):
            raise ChatError("会话未绑定 Agent，请先在右侧面板或 Agents 页选择")
        with self._lock:
            handle = self._runs.get(session_id)
            if handle is not None and handle.thread.is_alive():
                raise RunConflictError("该会话正在运行中，请先停止")

        workspace = self.store.get_workspace(session["workspace_id"])
        agent_row = self.store.get_agent(session["agent_id"])
        agent_was_cached = self.agent_factory.has_cached(session["agent_id"], session_id)
        workspace_id = session["workspace_id"]
        try:
            # session_id keys a per-session instance AND is the framework
            # checkpoint identity → runs stay resumable across restarts.
            agent = self.agent_factory.get_agent(agent_row, workspace, session_id=session_id)
        except RuntimeError as e:  # missing API key etc.
            raise ChatError(str(e)) from e
        self._wire_delegations(session_id, workspace_id, agent)
        # A freshly built instance has empty memory: replay durable history so
        # multi-turn context survives server restarts. Regenerate always
        # replays (its instance was just invalidated).
        need_replay = skip_user_row or not agent_was_cached

        if skip_user_row:
            # regenerate: the original user row is kept; find the LAST one's
            # seq. (The first user row used to be taken, so in a multi-turn
            # chat a regenerated 2nd turn replayed nothing before it and
            # started from empty memory.)
            user_seq = next(
                (r["seq"] for r in reversed(self.store.list_messages(session_id)) if r["role"] == "user"), None
            )
            if user_seq is None:
                raise ChatError("用户消息缺失")
            user_seq_value = user_seq
        else:
            user_row = self.store.append_message(session_id, "user", content=text)
            user_seq_value = user_row["seq"]

        # Auto-title from the first real task.
        if session["title"] == "新会话":
            self.store.update_session(session_id, title=text[:_TITLE_MAX], touch=True)

        run_id = uuid.uuid4().hex
        handle = RunHandle(run_id=run_id, session_id=session_id, agent=agent,
                           thread=None)  # created after tracing attach
        self._attach_tracing(handle, workspace, task=text)
        handle.thread = threading.Thread(
            target=self._consume,
            args=(session_id, workspace_id, agent, run_id, text,
                  user_seq_value, need_replay),
            kwargs={"collector": handle.collector, "trace_path": handle.trace_path},
            name=f"chat-{session_id[:8]}",
            daemon=True)
        with self._lock:
            self._runs[session_id] = handle

        self._publish(session_id, Event(event=RUN_STARTED, session_id=session_id, data={
            "run_id": run_id, "task": text, "user_seq": user_seq_value,
        }))
        handle.thread.start()
        return {"run_id": run_id, "user_seq": user_seq_value}

    def _attach_tracing(self, handle: RunHandle, workspace: dict | None, task: str) -> None:
        """M9 tracing: one JSONL trace per run under <root>/.pyagent/traces/.
        The collector's run span is closed in the consumer's finish path. The
        file is written under a chat-scoped temp id and renamed to the
        FRAMEWORK run id when the run ends (see _consume/_align_trace_name) —
        the runs list keys traces by the framework id, and a mismatch makes
        every Trace button 404."""
        if workspace is None:
            return
        try:
            from pathlib import Path

            from pyagent.observability.tracing import JsonlTraceSink, attach_tracing

            traces_dir = Path(workspace["root_path"]) / ".pyagent" / "traces"
            handle.trace_id = handle.run_id[:16]
            handle.trace_path = str(traces_dir / f"{handle.trace_id}.jsonl")
            handle.collector = attach_tracing(
                handle.agent, JsonlTraceSink(Path(handle.trace_path)),
                trace_id=handle.trace_id, task=task,
            )
        except Exception:
            handle.collector = None  # tracing must never block a run

    # ------------------------------------------------------------------
    # the consumer loop (runtime generator → events + durable rows)
    # ------------------------------------------------------------------

    def _consume(self, session_id: str, workspace_id: str, agent, run_id: str, task: str,
                 user_seq: int, replay_history: bool, collector=None,
                 build_generator=None, resumed_from: str | None = None,
                 trace_path: str | None = None) -> None:
        state = _RunState(self.store, self.broker, session_id, run_id, workspace_id)
        finished = False

        def finish(final_event: Event) -> None:
            nonlocal finished
            self._publish(session_id, final_event)
            self._publish(session_id, Event(
                event=STREAM_CLOSED, session_id=session_id,
                data={"run_id": run_id, "closed_by": final_event.event}))
            finished = True

        try:
            if replay_history:
                self._replay_prior_turns(agent, session_id, before_seq=user_seq)

            if build_generator is None:
                build_generator = lambda: agent.run(task=task, stream=True, reset=False)  # noqa: E731
            for element in build_generator():
                self._handle_element(session_id, agent, state, element)
            state.close_row()
            # Framework gap the consumer must fill: run(stream=True) returns
            # before the terminal checkpoint (point ⑤) is written — finalize
            # the row here so finished runs are SUCCESS, not crash-ambiguous
            # RUNNING (which resume would treat as resumable).
            if getattr(agent, "checkpoint_store", None) is not None and getattr(agent, "current_run_id", None):
                from pyagent.state import RunStatus

                last_error = getattr(agent.memory.steps[-1], "error", None) if agent.memory.steps else None
                terminal = RunStatus.MAX_STEPS_ERROR if last_error is not None else RunStatus.SUCCESS
                agent._checkpoint_terminal(terminal)
            if collector is not None:
                collector.finish(status="ok")
            # rename AFTER finish(): the sink holds the original path object,
            # so the closing run-span must land before the file moves.
            _rename_trace_to_run(agent, trace_path)
            finish(Event(event=RUN_COMPLETED, session_id=session_id, data={
                "run_id": run_id,
                "resumed_from": resumed_from,
                "token_usage": state.last_token_usage,
                "duration_ms": round((time.time() - state.run_start) * 1000, 1),
                "steps": state.steps_done,
                "interrupted": False,
            }))
        except Exception as e:  # noqa: BLE001 — the loop must always terminate cleanly
            error_text = f"{type(e).__name__}: {e}"
            interrupted = bool(getattr(agent, "interrupt_switch", False)) or "interrupted" in str(e).lower()
            self._finalize_failed_run(session_id, agent, state, collector, trace_path, interrupted, error_text)
            if interrupted:
                finish(Event(event=RUN_INTERRUPTED, session_id=session_id, data={
                    "run_id": run_id, "reason": str(e), "resumable": True,
                }))
            else:
                finish(Event(event=RUN_FAILED, session_id=session_id, data={
                    "run_id": run_id, "error": error_text,
                }))
        finally:
            if collector is not None:
                try:
                    from pyagent.observability.tracing import detach_tracing

                    detach_tracing(agent, collector)  # the instance outlives this run
                except Exception:
                    pass
            if not finished:
                # The failure handler itself failed: the UI must still learn
                # that the run is over, or it shows a run that no longer exists.
                try:
                    finish(Event(event=RUN_FAILED, session_id=session_id, data={
                        "run_id": run_id, "error": "run ended unexpectedly (see server log)",
                    }))
                except Exception:
                    pass
            with self._lock:
                current = self._runs.get(session_id)
                if current is not None and current.run_id == run_id:
                    self._runs.pop(session_id, None)

    def _finalize_failed_run(self, session_id: str, agent, state: "_RunState", collector, trace_path,
                             interrupted: bool, error_text: str) -> None:
        """Everything a dying run owes, most important first, each step on its own.

        One failing bookkeeping step (a locked sqlite row, a trace rename) used
        to abort the rest: the checkpoint row stayed RUNNING and no terminal
        event was published, so the runs panel showed "still going" for a run
        that had died minutes ago (tracked session: an orphan ``running`` row
        next to the run that replaced it)."""
        steps = (
            # the durable state: resumable PAUSED with the cause on the row
            lambda: self._pause_failed_run(agent, "interrupted" if interrupted else error_text),
            lambda: collector.finish(status="error") if collector is not None else None,
            lambda: _rename_trace_to_run(agent, trace_path),
            lambda: state.close_row(
                force_status="interrupted" if interrupted else "error",
                error_text=None if interrupted else error_text),
            lambda: self._fail_pending_calls(session_id, state, interrupted, error_text),
        )
        for step in steps:
            try:
                step()
            except Exception:
                pass  # a bookkeeping failure must not stop the steps after it

    def _fail_pending_calls(self, session_id: str, state: "_RunState", interrupted: bool, error_text: str) -> None:
        """Close the tool cards that were still open when the run died."""
        for call_id, pending in state.pending_calls.items():
            status = "cancelled" if interrupted else "failed"
            error_label = "已由用户取消" if interrupted else error_text
            duration = round((time.time() - pending["start"]) * 1000, 1)
            self.store.append_message(
                session_id, "tool", content=error_label[:_RESULT_PREVIEW],
                tool_calls=[_tool_call_record(pending["name"], pending.get("arguments"),
                                              pending.get("display_name"))],
                tool_call_id=call_id, status=status, error_text=error_label,
                timing={"duration_ms": duration},
            )
            self._log_tool_call(state, pending["name"], "failed",
                                pending.get("arguments"), duration, error_label)
            self._publish(session_id, Event(event=TOOL_FAILED, session_id=session_id, data={
                "call_id": call_id, "tool_name": pending["name"],
                "display_name": pending.get("display_name"),
                "arguments": pending.get("arguments"),
                "error": error_label, "status": status,
            }))

    @staticmethod
    def _pause_failed_run(agent, error_text: str) -> None:
        """A run that stopped early — an exception killed it, or it was
        interrupted before its own pause checkpoint landed — must not stay
        RUNNING in the checkpoint store: nothing is running, yet the runs panel
        kept reading "still going" until the next restart's orphan sweep turned
        the row into PAUSED. Write that same honest state now — PAUSED with the
        cause kept on the row, so the run stays resumable once the cause is
        fixed (the framework resumes paused and crash-interrupted runs alike)."""
        try:
            if getattr(agent, "checkpoint_store", None) is None or getattr(agent, "current_run_id", None) is None:
                return
            from pyagent.state import RunStatus

            existing = agent.checkpoint_store.get(agent.current_run_id)
            if existing is None or existing.status is not RunStatus.RUNNING:
                return  # already finalized by someone else
            agent._checkpoint_terminal(RunStatus.PAUSED, error=error_text)
        except Exception:
            pass  # bookkeeping must never mask the run's own failure

    def _handle_element(self, session_id: str, agent, state: "_RunState", element) -> None:
        if isinstance(element, ChatMessageStreamDelta):
            if element.content:
                state.open_row()
                state.append_text(element.content)
                self._publish(session_id, Event(event=MESSAGE_DELTA, session_id=session_id, data={
                    "message_seq": state.row_seq, "text": element.content,
                }))
                state.maybe_persist()
        elif isinstance(element, ToolCall):
            state.close_row()  # a tool call always ends the current text segment
            is_handoff = element.name in getattr(agent, "managed_agents", {})
            worker = agent.managed_agents.get(element.name) if is_handoff else None
            # Worker agents are CALLED by an ASCII name (the provider's tool-name
            # grammar) but NAMED in free text — the UI shows the latter.
            display_name = getattr(worker, "display_name", None)
            state.pending_calls[element.id] = {
                "name": element.name,
                "arguments": element.arguments,
                "start": time.time(),
                "handoff": is_handoff,
                "display_name": display_name,
            }
            self._publish(session_id, Event(
                event=AGENT_HANDOFF if is_handoff else TOOL_STARTED,
                session_id=session_id,
                data={"call_id": element.id, "tool_name": element.name,
                      "display_name": display_name, "arguments": element.arguments,
                      "handoff": is_handoff},
            ))
        elif isinstance(element, ToolOutput):
            pending = state.pending_calls.pop(element.id, None)
            if pending is None:
                return
            self._publish(session_id, self._record_tool_output(
                session_id, state, element.id, pending, element,
                display_name=pending.get("display_name"), is_handoff=bool(pending.get("handoff")),
                delegation_run_id=self._delegation_run_id(agent, pending),
            ))
        elif isinstance(element, PlanningStep):
            state.close_row()  # planning stream text becomes its own row
            usage = element.token_usage.dict() if element.token_usage else None
            self._publish(session_id, Event(event=PLANNING_STEP, session_id=session_id, data={
                "plan": (getattr(element, "plan", "") or "")[:1000],
                "token_usage": usage,
            }))
        elif isinstance(element, ReflectionStep):
            state.close_row()
            usage = element.token_usage.dict() if element.token_usage else None
            reflection = (element.reflection if isinstance(element.reflection, dict)
                          else {"note": str(element.reflection)[:400]})
            self._publish(session_id, Event(event=REFLECTION, session_id=session_id, data={
                "reflection": reflection, "token_usage": usage,
            }))
        elif isinstance(element, ReportStep):
            state.close_row()
            self._publish(session_id, Event(event=REPORT, session_id=session_id, data={
                "report": element.report,
            }))
        elif isinstance(element, ActionStep):
            state.close_row()
            error = getattr(element, "error", None)
            if error is not None:
                # Tool failures surface as step errors in the runtime: mark the
                # calls still pending for this step as failed (event + durable
                # row) with that error.
                for call_id, pending in state.pending_calls.items():
                    error_text = f"{type(error).__name__}: {error}"
                    duration = round((time.time() - pending["start"]) * 1000, 1)
                    self.store.append_message(
                        session_id, "tool", content=error_text[:_RESULT_PREVIEW],
                        tool_calls=[_tool_call_record(pending["name"], pending.get("arguments"),
                                                      pending.get("display_name"))],
                        tool_call_id=call_id, status="failed", error_text=error_text,
                        timing={"duration_ms": duration},
                    )
                    self._log_tool_call(state, pending["name"],
                                        _classify_tool_status(error_text),
                                        pending.get("arguments"), duration, error_text)
                    self._publish(session_id, Event(event=TOOL_FAILED, session_id=session_id, data={
                        "call_id": call_id, "tool_name": pending["name"],
                        "display_name": pending.get("display_name"),
                        "arguments": pending.get("arguments"),
                        "error": error_text, "status": "failed",
                    }))
                state.pending_calls.clear()
            usage = element.token_usage.dict() if element.token_usage else None
            timing = element.timing.dict() if getattr(element, "timing", None) else None
            state.steps_done += 1
            state.last_token_usage = usage or state.last_token_usage
            self._publish(session_id, Event(event=STEP_COMPLETED, session_id=session_id, data={
                "step_number": element.step_number,
                "error": str(error) if error is not None else None,
                "token_usage": usage, "timing": timing,
            }))
        elif isinstance(element, ActionOutput):
            pass  # FinalAnswerStep carries the same output; handled below
        elif isinstance(element, FinalAnswerStep):
            final_text = element.output if isinstance(element.output, str) else str(element.output)
            # The ActionStep right before us already closed the row holding the
            # streamed final text — reuse it instead of duplicating the answer.
            if state.last_closed_seq is not None and state.last_closed_text.strip():
                state.message_seq = state.last_closed_seq
            else:
                row = self.store.append_message(session_id, "assistant", content=final_text)
                state.message_seq = row["seq"]
            self._publish(session_id, Event(event=MESSAGE_COMPLETED, session_id=session_id, data={
                "message_seq": state.message_seq, "content": final_text,
            }))

    # ------------------------------------------------------------------
    # tool results (shared by the run loop and by delegation reporters)
    # ------------------------------------------------------------------

    def _record_tool_output(self, session_id: str, state: "_RunState", call_id: str, pending: dict,
                            element, *, display_name: str | None = None, is_handoff: bool = False,
                            owner: str | None = None, delegation_run_id: str | None = None) -> Event:
        """Durable row + the one event describing a finished tool call.

        ``owner`` marks a call made by a delegated worker/sub-agent (rendered
        nested under the delegation); ``delegation_run_id`` is the framework
        run id of a finished delegation, whose trace file is keyed by it."""
        duration_ms = round((time.time() - pending["start"]) * 1000, 1)
        name = pending["name"]
        arguments = pending.get("arguments") or {}
        observation = str(element.observation or element.output or "")
        # A call that failed inside a parallel batch reports here with its own
        # error (the runtime keeps the failure scoped to its call id): durable
        # row + event say "failed" for exactly that call.
        failure = getattr(element, "error", None)
        error_text = f"{type(failure).__name__}: {failure}" if failure is not None else None
        record = _tool_call_record(name, arguments, display_name)
        if owner:
            record["owner"] = owner
        if delegation_run_id:
            record["delegation_run_id"] = delegation_run_id
        row = self.store.append_message(
            session_id, "tool",
            content=observation[:_RESULT_PREVIEW],
            tool_calls=[record],
            tool_call_id=call_id,
            status="failed" if failure is not None else "done",
            error_text=error_text,
            timing={"duration_ms": duration_ms},
        )
        self._log_tool_call(state, name, "success" if failure is None else _classify_tool_status(error_text),
                            arguments, duration_ms, error_text)
        common = {
            "call_id": call_id, "tool_name": name, "display_name": display_name, "owner": owner,
            "arguments": arguments, "duration_ms": duration_ms, "message_seq": row["seq"],
            "handoff": is_handoff, "delegation_run_id": delegation_run_id,
            "result_preview": observation[:500],
        }
        if failure is not None and not is_handoff:
            return Event(event=TOOL_FAILED, session_id=session_id,
                         data={**common, "error": error_text, "status": "failed"})
        return Event(event=AGENT_HANDOFF_COMPLETED if is_handoff else TOOL_COMPLETED,
                     session_id=session_id, data=common)

    def _delegation_run_id(self, agent, pending: dict) -> str | None:
        """Framework run id of the delegation this call just completed: a bound
        worker keeps it on the instance, a ``task`` child hands it back through
        the factory's link (the child itself is gone after the call)."""
        name = pending["name"]
        if pending.get("handoff"):
            worker = getattr(agent, "managed_agents", {}).get(name)
            return getattr(worker, "current_run_id", None)
        if name == "task":
            link = getattr(agent, "_task_link", None)
            return link.get("last_run_id") if link else None
        return None

    def _wire_delegations(self, session_id: str, workspace_id: str | None, agent) -> None:
        """Hand every delegation path of this session's agent a reporter, so
        what a worker or sub-agent does is streamed onto the session channel
        while it happens (see _DelegationReporter)."""
        try:
            reporter = _DelegationReporter(self, session_id, workspace_id)
            for worker in getattr(agent, "managed_agents", {}).values():
                worker._delegation_progress = reporter
            link = getattr(agent, "_task_link", None)
            if link is not None:
                link["progress"] = reporter
        except Exception:
            pass  # progress reporting must never block a run

    # ------------------------------------------------------------------
    # history replay (restart / regenerate): prior turns become
    # TaskStep + FinalAnswerStep pairs — condensed conversation context.
    # ------------------------------------------------------------------

    def _replay_prior_turns(self, agent, session_id: str, before_seq: int) -> None:
        """Rebuild condensed conversation context from durable rows.

        Per prior turn: TaskStep (user) → one ActionStep carrying the turn's
        TOOL ACTIONS as observations (truncated) → one ActionStep carrying the
        assistant's answer. The actions were previously dropped, which made a
        rebuilt agent forget WHAT it had already done (files written, commands
        run) and re-derive its whole plan on follow-up questions. The current
        task arrives via run() itself."""
        from pyagent.core.monitor import Timing
        from pyagent.memory.memory import ActionStep, TaskStep

        rows = self.store.list_messages(session_id)
        agent.memory.reset()
        agent.monitor.reset()
        if agent._context_builder is not None:
            agent._context_builder.reset()

        now = time.time()
        seq_number = 0
        turn_task: str | None = None
        turn_tools: list[str] = []
        turn_answer = ""

        def flush_turn() -> None:
            nonlocal seq_number, turn_task, turn_tools, turn_answer
            if turn_task is None:
                return
            seq_number += 1
            agent.memory.steps.append(TaskStep(task=turn_task))
            if turn_tools:
                seq_number += 1
                agent.memory.steps.append(ActionStep(
                    step_number=seq_number,
                    timing=Timing(start_time=now, end_time=now),
                    observations="\n".join(turn_tools)[-1500:],
                    model_output=None,  # None → to_messages renders no empty assistant turn
                    is_final_answer=False,
                ))
            if turn_answer.strip():
                seq_number += 1
                agent.memory.steps.append(ActionStep(
                    step_number=seq_number,
                    timing=Timing(start_time=now, end_time=now),
                    model_output=turn_answer,
                    is_final_answer=True,
                ))
            turn_task, turn_tools, turn_answer = None, [], ""

        for row in rows:
            if row["seq"] >= before_seq:
                continue
            role = row["role"]
            if role == "user":
                flush_turn()
                turn_task = row["content"] or ""
            elif role == "tool":
                calls = row["tool_calls"] or []
                name = (calls[0] or {}).get("name", "tool") if calls else "tool"
                line = f"{name}: {(row['content'] or '').strip()[:160]}"
                turn_tools = (turn_tools + [line])[-12:]  # keep the LAST 12 actions
            elif role == "assistant" and (row["content"] or "").strip():
                turn_answer = row["content"]
        flush_turn()

    # ------------------------------------------------------------------
    # cross-cutting helpers
    # ------------------------------------------------------------------

    def _log_tool_call(self, state: "_RunState", tool_name: str, status: str,
                       arguments, duration_ms, error_text: str | None = None) -> None:
        """Workspace-wide tool execution log (plugins page / audit)."""
        if state.workspace_id is None:
            return
        try:
            self.store.add_tool_log(
                state.workspace_id, tool_name, status, arguments=arguments or {},
                session_id=state.session_id, duration_ms=duration_ms, error_text=error_text,
            )
        except Exception:
            pass  # logging must never break a run

    def _publish(self, session_id: str, event: Event) -> Event:
        return self.broker.publish(session_channel(session_id), event)


def _rename_trace_to_run(agent, trace_path: str | None) -> None:
    """The runs list (and the UI Trace button) key traces by the FRAMEWORK run
    id, which only exists once run() checkpointed point ① — rename the
    chat-scoped file to match, best effort."""
    if not trace_path:
        return
    framework_id = getattr(agent, "current_run_id", None)
    if not framework_id:
        return
    try:
        from pathlib import Path

        path = Path(trace_path)
        if path.exists():
            path.rename(path.with_name(f"{framework_id[:16]}.jsonl"))
    except Exception:
        pass


class _RunState:
    """Per-run mutable bookkeeping: the streaming assistant row, its text
    buffer, pending tool calls."""

    def __init__(self, store: WorkspaceStore, broker: EventBroker,
                 session_id: str, run_id: str, workspace_id: str | None = None) -> None:
        self.store = store
        self.broker = broker
        self.session_id = session_id
        self.run_id = run_id
        self.workspace_id = workspace_id
        self.row_seq: int | None = None
        self.last_text = ""
        self.last_closed_seq: int | None = None
        self.last_closed_text = ""
        self.last_persist = 0.0
        self.pending_calls: dict[str, dict] = {}
        self.steps_done = 0
        self.last_token_usage: dict | None = None
        self.message_seq: int | None = None
        self.run_start = time.time()

    def open_row(self) -> None:
        if self.row_seq is not None:
            return
        row = self.store.append_message(self.session_id, "assistant", content="", status="streaming")
        self.row_seq = row["seq"]
        self.last_text = ""
        self.broker.publish(session_channel(self.session_id), Event(
            event=MESSAGE_STARTED, session_id=self.session_id,
            data={"message_seq": self.row_seq, "run_id": self.run_id}))

    def append_text(self, text: str) -> None:
        self.last_text += text

    def maybe_persist(self) -> None:
        now = time.time()
        if self.row_seq is not None and now - self.last_persist > _PERSIST_INTERVAL:
            self.store.update_message(self.session_id, self.row_seq, content=self.last_text)
            self.last_persist = now

    def close_row(self, force_status: str | None = None,
                  error_text: str | None = None) -> int | None:
        """Persist and close the streaming row (no-op when already closed).
        Remembers what was closed so FinalAnswerStep can reuse the row that
        already holds the streamed final answer instead of duplicating it."""
        if self.row_seq is None:
            return None
        seq = self.row_seq
        text = self.last_text
        status = force_status or ("done" if text.strip() else "empty")
        self.store.update_message(self.session_id, seq, content=text, status=status,
                                  error_text=error_text)
        self.row_seq = None
        self.last_closed_seq = seq
        self.last_closed_text = text
        return seq
