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
_FILE_TOOL_NAMES = {"read_file", "write_file", "edit_file", "list_dir", "glob", "grep"}
_MEMORY_TOOL_NAMES = {"memory_add", "memory_search", "memory_forget"}


def _effective_tool_names(agent_row: dict) -> set[str]:
    wanted = set(agent_row.get("tool_names") or [])
    if agent_row.get("enable_file_tools"):
        wanted |= _FILE_TOOL_NAMES
    if agent_row.get("enable_memory"):
        wanted |= _MEMORY_TOOL_NAMES
    return wanted


def _classify_tool_status(error_text: str) -> str:
    text = (error_text or "").lower()
    if "permission denied" in text:
        return "denied"
    if "timed out" in text or "timeout" in text:
        return "timeout"
    return "failed"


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


class ChatService:
    def __init__(self, store: WorkspaceStore, broker: EventBroker, agent_factory: AgentFactory,
                 plugin_service=None):
        self.store = store
        self.broker = broker
        self.agent_factory = agent_factory
        self.plugin_service = plugin_service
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
        handle.agent.interrupt_switch = True
        return {"stopped": True, "run_id": handle.run_id}

    def active_run(self, session_id: str) -> dict | None:
        handle = self._runs.get(session_id)
        if handle is not None and handle.thread.is_alive():
            return {"run_id": handle.run_id, "started_at": handle.started_at}
        return None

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
        agent_was_cached = self.agent_factory.has_cached(session["agent_id"])
        workspace_id = session["workspace_id"]
        try:
            # session_id keys a per-session instance AND is the framework
            # checkpoint identity → runs stay resumable across restarts.
            agent = self.agent_factory.get_agent(agent_row, workspace, session_id=session_id)
        except RuntimeError as e:  # missing API key etc.
            raise ChatError(str(e)) from e
        # A freshly built instance has empty memory: replay durable history so
        # multi-turn context survives server restarts. Regenerate always
        # replays (its instance was just invalidated).
        need_replay = skip_user_row or not agent_was_cached

        if skip_user_row:
            # regenerate: the original user row is kept; only find its seq.
            user_seq = next(
                (r["seq"] for r in self.store.list_messages(session_id) if r["role"] == "user"), None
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
            kwargs={"collector": handle.collector},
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
        The collector's run span is closed in the consumer's finish path."""
        if workspace is None:
            return
        try:
            from pathlib import Path

            from pyagent.observability.tracing import JsonlTraceSink, attach_tracing

            traces_dir = Path(workspace["root_path"]) / ".pyagent" / "traces"
            handle.trace_id = handle.run_id[:16]
            handle.collector = attach_tracing(
                handle.agent, JsonlTraceSink(traces_dir / f"{handle.trace_id}.jsonl"),
                trace_id=handle.trace_id, task=task,
            )
        except Exception:
            handle.collector = None  # tracing must never block a run

    # ------------------------------------------------------------------
    # the consumer loop (runtime generator → events + durable rows)
    # ------------------------------------------------------------------

    def _consume(self, session_id: str, workspace_id: str, agent, run_id: str, task: str,
                 user_seq: int, replay_history: bool, collector=None,
                 build_generator=None, resumed_from: str | None = None) -> None:
        state = _RunState(self.store, self.broker, session_id, run_id, workspace_id)

        def finish(final_event: Event) -> None:
            self._publish(session_id, final_event)
            self._publish(session_id, Event(
                event=STREAM_CLOSED, session_id=session_id,
                data={"run_id": run_id, "closed_by": final_event.event}))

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
            if collector is not None:
                collector.finish(status="error")
            state.close_row(force_status="interrupted" if interrupted else "error",
                            error_text=None if interrupted else error_text)
            for call_id, pending in state.pending_calls.items():
                status = "cancelled" if interrupted else "failed"
                error_label = "已由用户取消" if interrupted else error_text
                duration = round((time.time() - pending["start"]) * 1000, 1)
                self.store.append_message(
                    session_id, "tool", content=error_label[:_RESULT_PREVIEW],
                    tool_calls=[{"name": pending["name"], "arguments": pending.get("arguments")}],
                    tool_call_id=call_id, status=status, error_text=error_label,
                    timing={"duration_ms": duration},
                )
                self._log_tool_call(state, pending["name"], "failed",
                                    pending.get("arguments"), duration, error_label)
                self._publish(session_id, Event(event=TOOL_FAILED, session_id=session_id, data={
                    "call_id": call_id, "tool_name": pending["name"],
                    "arguments": pending.get("arguments"),
                    "error": error_label, "status": status,
                }))
            if interrupted:
                finish(Event(event=RUN_INTERRUPTED, session_id=session_id, data={
                    "run_id": run_id, "reason": str(e), "resumable": True,
                }))
            else:
                finish(Event(event=RUN_FAILED, session_id=session_id, data={
                    "run_id": run_id, "error": error_text,
                }))
        finally:
            with self._lock:
                current = self._runs.get(session_id)
                if current is not None and current.run_id == run_id:
                    self._runs.pop(session_id, None)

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
            state.pending_calls[element.id] = {
                "name": element.name,
                "arguments": element.arguments,
                "start": time.time(),
                "handoff": is_handoff,
            }
            self._publish(session_id, Event(
                event=AGENT_HANDOFF if is_handoff else TOOL_STARTED,
                session_id=session_id,
                data={"call_id": element.id, "tool_name": element.name,
                      "arguments": element.arguments, "handoff": is_handoff},
            ))
        elif isinstance(element, ToolOutput):
            pending = state.pending_calls.pop(element.id, None)
            duration_ms = round((time.time() - pending["start"]) * 1000, 1) if pending else None
            name = pending["name"] if pending else getattr(element.tool_call, "name", "tool")
            arguments = pending.get("arguments") if pending else {}
            is_handoff = bool(pending and pending.get("handoff"))
            observation = str(element.observation or element.output or "")
            row = self.store.append_message(
                session_id, "tool",
                content=observation[:_RESULT_PREVIEW],
                tool_calls=[{"name": name, "arguments": arguments}],
                tool_call_id=element.id,
                status="done",
                timing={"duration_ms": duration_ms},
            )
            self._log_tool_call(state, name, "success", arguments, duration_ms)
            self._publish(session_id, Event(
                event=AGENT_HANDOFF_COMPLETED if is_handoff else TOOL_COMPLETED,
                session_id=session_id,
                data={"call_id": element.id, "tool_name": name,
                      "duration_ms": duration_ms, "message_seq": row["seq"],
                      "result_preview": observation[:500], "handoff": is_handoff},
            ))
        elif isinstance(element, PlanningStep):
            state.close_row()  # planning stream text becomes its own row
            usage = element.token_usage.dict() if element.token_usage else None
            self._publish(session_id, Event(event=PLANNING_STEP, session_id=session_id, data={
                "plan": (getattr(element, "plan", "") or "")[:1000],
                "token_usage": usage,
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
                        tool_calls=[{"name": pending["name"], "arguments": pending.get("arguments")}],
                        tool_call_id=call_id, status="failed", error_text=error_text,
                        timing={"duration_ms": duration},
                    )
                    self._log_tool_call(state, pending["name"],
                                        _classify_tool_status(error_text),
                                        pending.get("arguments"), duration, error_text)
                    self._publish(session_id, Event(event=TOOL_FAILED, session_id=session_id, data={
                        "call_id": call_id, "tool_name": pending["name"],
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
    # history replay (restart / regenerate): prior turns become
    # TaskStep + FinalAnswerStep pairs — condensed conversation context.
    # ------------------------------------------------------------------

    def _replay_prior_turns(self, agent, session_id: str, before_seq: int) -> None:
        """Rebuild condensed conversation context from durable rows.

        Rows before ``before_seq`` become TaskStep (user) / ActionStep with
        ``model_output`` (assistant) pairs — the framework's FinalAnswerStep
        has no ``to_messages`` (it is a transient step that never enters the
        context view), so an ActionStep carrying the answer is the correct
        renderable equivalent. The current task arrives via run() itself."""
        from pyagent.core.monitor import Timing
        from pyagent.memory.memory import ActionStep

        rows = self.store.list_messages(session_id)
        agent.memory.reset()
        agent.monitor.reset()
        if agent._context_builder is not None:
            agent._context_builder.reset()
        seq_number = 0
        for row in rows:
            if row["seq"] >= before_seq:
                continue
            if row["role"] == "user":
                seq_number += 1
                agent.memory.steps.append(TaskStep(task=row["content"] or ""))
            elif row["role"] == "assistant" and (row["content"] or "").strip():
                seq_number += 1
                agent.memory.steps.append(ActionStep(
                    step_number=seq_number,
                    timing=Timing(start_time=row["created_at"], end_time=row["created_at"]),
                    model_output=row["content"],
                    is_final_answer=True,
                ))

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
