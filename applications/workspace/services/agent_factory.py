"""Assemble WorkspaceAgent instances from agent configuration rows.

Tool sources (all real Tool objects feeding one ToolCallingAgent registry):
- workspace file tools incl. apply_patch (WorkspaceSandbox scoped to the root)
- shell tool (dangerous commands need approval; ``enable_shell=False`` DENYs)
- python_exec (M10; ``enable_python=False`` DENYs, dangerous code needs
  approval — same approval-gate split as the shell tool)
- web tools (M10; ``enable_web=False`` DENYs)
- todo tools (M10; session-scoped TodoStore under ``<root>/.pyagent/todos/``)
- memory tools (M7 MemoryStore + make_memory_tools) when enable_memory
- plugin-provided tools by name from the master registry
- ask_user (M10) when a chat-session InteractionHub is available
- task (M10) when enable_subagents — spawns an ephemeral child agent

Multi-agent: ``worker_ids`` rows are assembled recursively (depth 1 — workers
don't get workers) and handed to MultiStepAgent.managed_agents, so the
supervisor delegates via the framework's managed-agent path. ``task`` covers
the EPHEMERAL variant: a child built from the same config row per call.

Approval policy (M10): dangerous shell/python go through the session's
InteractiveApprover when one is wired (SSE approval card + respond endpoint);
without a session channel they fail closed exactly as before.

Runs stay checkpointed per workspace root: ``<root>/.pyagent/checkpoints.db``
(the framework's convention), enabling interrupt/resume. Subagent sessions
use a ``<session>::subagent-N`` namespace so their runs never collide with
the parent's checkpoint identity.
"""

from __future__ import annotations

import itertools
import re
import sqlite3
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pyagent.context import ObservationTrimmer, TokenAwareMaskingCondenser
from pyagent.memory.memory import ActionStep, PlanningStep
from pyagent.runtime.agents import StepPolicy
from pyagent.state import CheckpointStore
from pyagent.tool import (
    AskUserTool,
    PermissionDecision,
    PermissionManager,
    TaskTool,
    TodoStore,
    ToolRegistry,
    WorkspaceSandbox,
    scan_dangerous_python_code,
    scan_dangerous_shell_command,
)

from .. import config
from .delegation import DelegationRunner
from .model_factory import ModelFactory
from .workspace_agent import WorkspaceAgent

WORKER_DEPTH_LIMIT = 1

#: Newest observations the condenser never masks (the current step's evidence).
_KEEP_RECENT_OBSERVATIONS = 6
#: Per-observation cap (a single huge ``dir /s`` or 300k-char file must not
#: crowd out everything else); typical source files stay intact. The head
#: keeps most of the room: source files are read top-down and edited where
#: they were read.
_OBSERVATION_MAX_CHARS = 60_000
_OMISSION_MARKER_ROOM = 200


def _observation_trimmer() -> ObservationTrimmer:
    keep_head = int(_OBSERVATION_MAX_CHARS * 0.75)
    return ObservationTrimmer(
        max_chars=_OBSERVATION_MAX_CHARS,
        keep_head=keep_head,
        keep_tail=_OBSERVATION_MAX_CHARS - keep_head - _OMISSION_MARKER_ROOM,
    )

#: Capability-checkbox → builtin plugin tool names.
_FILE_TOOL_NAMES = {"read_file", "write_file", "edit_file", "list_dir", "glob", "grep", "apply_patch"}
_MEMORY_TOOL_NAMES = {"memory_add", "memory_search", "memory_forget"}
_PYTHON_TOOL_NAMES = {"python_exec"}
_WEB_TOOL_NAMES = {"web_fetch", "web_search"}
_TASK_TOOL_NAMES = {"todo_write", "todo_read"}


@dataclass
class BuildKey:
    """Cache key: rebuild the agent instance when any input changes.

    ``session_id`` participates so chat sessions get DISTINCT live instances
    per workspace session (framework checkpoint identity is instance-scoped;
    a stable session id per chat session is what makes paused runs resumable
    after a server restart)."""

    agent_id: str
    config_updated_at: float
    workspace_root: str
    session_id: str = ""

    def matches(self, other: "BuildKey") -> bool:
        return (
            self.agent_id == other.agent_id
            and self.config_updated_at == other.config_updated_at
            and self.workspace_root == other.workspace_root
            and self.session_id == other.session_id
        )


class AgentFactory:
    def __init__(
        self,
        model_factory: ModelFactory,
        load_agent_rows: Callable[[list[str]], list[dict]],
        plugin_service=None,
        metrics_registry=None,
        interaction_hub=None,
    ):
        self.model_factory = model_factory
        self._load_agent_rows = load_agent_rows
        self.plugin_service = plugin_service
        self.metrics_registry = metrics_registry
        self.interaction_hub = interaction_hub
        self._lock = threading.Lock()
        self._agents: dict[str, WorkspaceAgent] = {}
        self._keys: dict[str, BuildKey] = {}
        self._checkpoint_stores: dict[str, CheckpointStore] = {}  # per workspace root

    # ------------------------------------------------------------------

    def get_agent(self, agent_row: dict, workspace_row: dict,
                  session_id: str | None = None) -> WorkspaceAgent:
        """Return a cached live agent, rebuilding when its config changed.

        ``session_id`` (a chat session id) keys a per-session instance and is
        handed to the framework so checkpoint runs carry a STABLE identity."""
        key = BuildKey(
            agent_id=agent_row["agent_id"],
            config_updated_at=agent_row["updated_at"],
            workspace_root=workspace_row["root_path"],
            session_id=session_id or "",
        )
        cache_id = f"{agent_row['agent_id']}::{session_id or ''}"
        with self._lock:
            cached = self._agents.get(cache_id)
            if cached is not None and self._keys[cache_id].matches(key):
                return cached
        agent = self._build(agent_row, workspace_row, session_id=session_id)
        with self._lock:
            self._agents[cache_id] = agent
            self._keys[cache_id] = key
        return agent

    def invalidate(self, agent_id: str) -> None:
        with self._lock:
            for cache_id in [k for k in self._agents if k.split("::")[0] == agent_id]:
                self._agents.pop(cache_id, None)
                self._keys.pop(cache_id, None)

    def has_cached(self, agent_id: str, session_id: str | None = None) -> bool:
        """True when a live instance (with its conversation memory) exists for
        this agent — in THIS session when one is given. Chat uses it to decide
        whether to replay durable history into a freshly built agent (restart
        → miss → replay). Keyed per session: another session's cached instance
        says nothing about this session's memory."""
        with self._lock:
            if session_id is None:
                return any(k.split("::")[0] == agent_id for k in self._agents)
            return f"{agent_id}::{session_id}" in self._agents

    # ------------------------------------------------------------------

    def _build(self, agent_row: dict, workspace_row: dict, depth: int = 0,
               session_id: str | None = None,
               allowed_tools: set[str] | None = None) -> WorkspaceAgent:
        root = Path(workspace_row["root_path"])
        model = self.model_factory.get(agent_row.get("model_id"))

        # Effective tool set = the workspace MASTER REGISTRY (plugin service)
        # filtered by the agent's bindings. Capability checkboxes map onto the
        # builtin plugins' tool names, so plugins stay the single tool source.
        master = (self.plugin_service.master_registry(workspace_row["workspace_id"], str(root))
                  if self.plugin_service is not None else ToolRegistry())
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
        if allowed_tools is not None:
            wanted &= set(allowed_tools)

        registry = ToolRegistry()
        for name in sorted(wanted):
            tool = master.get(name)
            if tool is not None:
                registry.register(tool)

        permission_manager = PermissionManager()
        # Workers and sub-agents carry NAMESPACED session ids (``<session>::x``);
        # the channel the operator's UI listens on is the chat id in front.
        hub_session = _hub_session_id(session_id)
        interactive = (self.interaction_hub is not None
                       and hub_session != ""
                       and depth < WORKER_DEPTH_LIMIT)
        if self.interaction_hub is not None and hub_session:
            # EVERY member of a chat session raises its approval cards on the
            # operator's channel, labelled with the member that is asking.
            # (Workers used to fall to the fail-closed auto-deny: a flagged
            # command inside a delegation was refused silently and the
            # operator had no way to approve it.)
            permission_manager.approval_handler = make_session_approver(
                self.interaction_hub, hub_session, owner=agent_row["name"])
        else:
            permission_manager.approval_handler = _auto_deny_approver  # fail closed

        # Shell is ALWAYS registered (deny is structured feedback the model can
        # correct; an unknown tool teaches it nothing) — same policy as M5.
        shell_tool = master.get("shell")
        if shell_tool is None:
            from pyagent.tool import ShellTool

            shell_tool = ShellTool(WorkspaceSandbox(root), timeout=config.execution_timeout())
        registry.register(shell_tool)
        # Capability DENIALS come first — the first matching rule wins, so a
        # disabled tool must be refused before any approval gate can let a
        # flagged call through. (With shell on and python off the approval rule
        # used to catch "dangerous" python first: the operator was asked to
        # approve the riskiest calls of a tool they had switched OFF — four
        # such calls ran in a tracked session — while benign calls were denied.
        # The mirror case, shell off + python on, never gated python at all.)
        if not agent_row.get("enable_shell", True):
            permission_manager.deny("shell")
        if not agent_row.get("enable_python", True):
            permission_manager.deny("python_exec")
        if agent_row.get("enable_shell", True):
            permission_manager.add_rule(_dangerous_only("shell"), PermissionDecision.NEEDS_APPROVAL)
        if agent_row.get("enable_python", True):
            permission_manager.add_rule(_dangerous_only("python_exec"), PermissionDecision.NEEDS_APPROVAL)

        # M10 capability tools follow the same always-register/deny policy so
        # a disabled checkbox is structured feedback instead of a dead call.
        # todo_* get a SESSION-scoped store instance (the master registry's
        # default-scope store is only for the workspace-wide catalog); the UI
        # reads the same scope through GET /api/sessions/{id}/todos.
        session_todo_store: TodoStore | None = None
        for name, enabled_flag in (
            ("python_exec", "enable_python"),
            ("web_fetch", "enable_web"),
            ("web_search", "enable_web"),
            ("todo_write", "enable_tasks"),
            ("todo_read", "enable_tasks"),
        ):
            tool = master.get(name)
            if tool is None:
                continue  # plugin row disabled at workspace level
            if name in ("todo_write", "todo_read"):
                if session_todo_store is None:
                    session_todo_store = self.todo_store(root, session_id)
                from pyagent.tool import TodoReadTool, TodoWriteTool

                tool = (TodoWriteTool(session_todo_store) if name == "todo_write"
                        else TodoReadTool(session_todo_store))
                # overwrite the master-registry instance the `wanted` loop may
                # already have registered (default scope) — session scope wins.
                registry.tools[name] = tool
            elif name not in registry:
                registry.register(tool)
            if name != "python_exec" and not agent_row.get(enabled_flag):
                permission_manager.deny(name)  # python_exec's deny is registered above, first

        # ask_user: chat sessions only (a hub channel must exist to route the
        # question to a UI card; workers/subagents delegate upward instead).
        # The tool is a session capability, not a plugin tool — no master hit.
        if interactive:
            registry.register(AskUserTool(make_session_responder(self.interaction_hub, session_id)))

        # task: ephemeral subagent delegation, one level deep. ``link`` carries
        # what is only known once the PARENT exists (the parent agent itself
        # and the progress reporter ChatService installs) and hands the last
        # child's run id back for the delegation card's trace link.
        link: dict = {}
        if agent_row.get("enable_subagents") and depth < WORKER_DEPTH_LIMIT:
            registry.register(TaskTool(self._make_subagent_runner(
                agent_row, workspace_row, depth, session_id, link)))

        # Bound workers: a persistent agent handed to the model as a tool.
        # Each gets its own checkpoint namespace (``<session>::<call name>``)
        # so its runs never mix with the parent's — resume() must only ever
        # see the parent's own runs.
        managed_workers: list[WorkspaceAgent] = []
        worker_ids = agent_row.get("worker_ids") or []
        if worker_ids and depth < WORKER_DEPTH_LIMIT:
            rows = self._load_agent_rows(worker_ids)
            known = {row["agent_id"]: row for row in rows}
            # The call name is the model-facing function name AND the worker's
            # checkpoint namespace: unique within the team (two agents from
            # one preset would otherwise silently replace each other) and never
            # shadowing a tool ("task").
            call_names: dict[str, str] = {}
            taken = set(registry.tools)
            for worker_id in worker_ids:
                worker_row = known.get(worker_id)
                if worker_row is None:
                    continue
                base = _agent_call_name(worker_row)
                call_name, suffix = base, 2
                while call_name in taken:
                    call_name, suffix = f"{base}_{suffix}", suffix + 1
                taken.add(call_name)
                call_names[worker_id] = call_name
            for worker_id in worker_ids:
                worker_row = known.get(worker_id)
                if worker_row is None:
                    continue
                call_name = call_names[worker_id]
                worker_session = f"{session_id}::{call_name}" if (session_id or "").strip() else None
                worker = self._build(worker_row, workspace_row, depth + 1, session_id=worker_session)
                worker.name = call_name
                managed_workers.append(worker)

        trimmer = _observation_trimmer()
        agent = WorkspaceAgent(
            name=_agent_call_name(agent_row),
            display_name=agent_row["name"],
            description=agent_row.get("description") or "",
            instructions=agent_row.get("instructions") or "",
            tools=list(registry.tools.values()),
            model=model,
            permission_manager=permission_manager,
            checkpoint_store=self._checkpoint_store_for(root),
            # Context policy: the whole history stays visible until it outgrows
            # the token budget, then the OLDEST observations are masked first.
            # (A fixed "keep last N steps" window made the agent amnesic — it
            # re-read the same files in circles, see TokenAwareMaskingCondenser.)
            condenser=TokenAwareMaskingCondenser(
                max_tokens=config.context_token_budget(), keep_recent=_KEEP_RECENT_OBSERVATIONS, trimmer=trimmer,
            ),
            observation_trimmer=trimmer,
            max_steps=int(agent_row.get("max_steps") or 40),
            managed_agents=managed_workers or None,
            planning_interval=int(agent_row.get("planning_interval") or 0),
            step_policy=_step_policy_from_config(agent_row.get("config")),
            session_id=session_id or None,
        )
        # The intent gate reads the session task list: open items + a reply
        # without accomplishment signals = premature ending (bounce).
        agent._workspace_todo_store = session_todo_store
        agent._task_link = link
        # Delegations run through one runner (streamed + traced + bounded) and
        # are aborted together with the parent: see services/delegation.py.
        runner = DelegationRunner(root / ".pyagent" / "traces", file_prefix="worker")
        for worker in managed_workers:
            worker._delegation_runner = runner
            worker.interrupt_parent = agent
        link["parent"] = agent
        if self.metrics_registry is not None:
            # M9 observability: feed the workspace-wide metrics registry from
            # every finalized step (tokens incl. cached, tool calls, errors).
            from pyagent.observability.metrics import StepMetricsCollector

            collector = StepMetricsCollector(self.metrics_registry)
            agent.step_callbacks.register(ActionStep, collector.on_step)
            agent.step_callbacks.register(PlanningStep, collector.on_step)
        return agent

    def checkpoint_store(self, workspace_root: str | Path) -> CheckpointStore:
        """Public accessor (session runs listing / resume support)."""
        return self._checkpoint_store_for(Path(workspace_root))

    # -- ephemeral subagent runner (task tool) ---------------------------

    def _make_subagent_runner(self, agent_row: dict, workspace_row: dict,
                              depth: int, session_id: str | None, link: dict) -> Callable:
        """Build the ``task`` runner: per call, an uncached child agent from the
        SAME config row, restricted to ``allowed_tools``, with its own
        checkpoint session namespace (``<session>::subagent-N`` — its runs must
        never mix with the parent's). Depth+1 keeps the tree finite. The child
        runs through the shared DelegationRunner, so each delegation is
        streamed to the session, traced to its own JSONL (renamed to the
        child's framework run id) and aborted with the parent — delegation must
        be auditable, not invisible."""
        counter = itertools.count()
        root = Path(workspace_row["root_path"])
        runner = DelegationRunner(root / ".pyagent" / "traces", file_prefix="subagent")

        def run(prompt: str, description: str, allowed_tools: list[str] | None) -> str:
            if depth + 1 > WORKER_DEPTH_LIMIT:
                return "子agent 层级已达上限（1 层），请在本层直接完成任务。"
            sub_session = (
                f"{session_id}::subagent-{next(counter)}" if (session_id or "").strip() else None
            )
            sub = self._build(
                agent_row, workspace_row, depth + 1, session_id=sub_session,
                allowed_tools=set(allowed_tools) if allowed_tools else None,
            )
            sub._delegation_runner = runner
            sub.interrupt_parent = link.get("parent")
            reporter = link.get("progress")
            if reporter is not None:
                sub._delegation_progress = reporter
            task = prompt if description in ("", "(untitled subtask)") else f"{description}\n\n{prompt}"
            try:
                return runner(sub, task)
            except Exception as e:
                return f"子agent 执行失败：{type(e).__name__}: {e}"
            finally:
                # the delegation card links its trace by this run id
                link["last_run_id"] = getattr(sub, "current_run_id", None)

        return run

    # -- shared per-root stores -----------------------------------------

    def _checkpoint_store_for(self, root: Path) -> CheckpointStore:
        key = str(root)
        with self._lock:
            store = self._checkpoint_stores.get(key)
            if store is None:
                db_path = root / ".pyagent" / "checkpoints.db"
                db_path.parent.mkdir(parents=True, exist_ok=True)
                store = CheckpointStore(sqlite3.connect(str(db_path), check_same_thread=False))
                store.set_up()
                self._checkpoint_stores[key] = store
            return store

    def todo_store(self, root: Path, session_id: str | None) -> TodoStore:
        """Session-scoped task list (UI reads the same scope via the API).
        Workers and sub-agents carry a NAMESPACED session id, so their lists
        stay out of the operator's panel and out of the parent's completion gate."""
        return TodoStore(root, scope=session_id or "default")

    def close(self) -> None:
        with self._lock:
            for store in self._checkpoint_stores.values():
                store.close()
            self._checkpoint_stores.clear()


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _step_policy_from_config(config: dict | None) -> StepPolicy | None:
    """Optional StepPolicy from an agent row's config:
    ``{"step_policy": {"reflect": true, "report_interval": 2, ...}}``."""
    raw = (config or {}).get("step_policy")
    if not isinstance(raw, dict) or not raw:
        return None
    kwargs: dict = {}
    if "reflect" in raw:
        kwargs["reflect"] = bool(raw["reflect"])
    if "reflect_on_errors" in raw:
        kwargs["reflect_on_errors"] = int(raw["reflect_on_errors"])
    if "reflect_at_remaining" in raw:
        try:
            kwargs["reflect_at_remaining"] = tuple(float(x) for x in raw["reflect_at_remaining"])
        except (TypeError, ValueError):
            pass
    if "reflect_before_final" in raw:
        kwargs["reflect_before_final"] = bool(raw["reflect_before_final"])
    if "max_reflections" in raw:
        kwargs["max_reflections"] = int(raw["max_reflections"])
    if "report_interval" in raw:
        kwargs["report_interval"] = int(raw["report_interval"]) or None
    return StepPolicy(**kwargs)


def _agent_call_name(agent_row: dict) -> str:
    """ASCII call name for an agent row.

    ``name`` doubles as the function name the provider sees when other agents
    delegate to this one as a worker, and providers only accept
    ``[A-Za-z0-9_-]``. The model decides whether to call a team member from
    that name, so prefer something that reads as a role: the ASCII display
    name, then an operator-set ``config.call_name``, then the preset the agent
    was created from (``coder`` — the presets are named in Chinese). Only a
    row with nothing ASCII to go by falls back to a stable id-based identifier;
    the display text travels separately as ``display_name``."""
    from .agent_presets import preset_id_of

    for candidate in (
        re.sub(r"[^A-Za-z0-9_]", "_", agent_row["name"]).strip("_"),
        (agent_row.get("config") or {}).get("call_name"),
        preset_id_of(agent_row),
    ):
        if isinstance(candidate, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", candidate):
            return candidate
    return f"agent_{agent_row['agent_id'][:8]}"


def _dangerous_command_matcher(tool_name, tool, arguments) -> bool:
    """Approval rule for BOTH execution tools: shell commands via the shell
    scanner, python sources via the python scanner."""
    if not isinstance(arguments, dict):
        return False
    if tool_name == "shell":
        return scan_dangerous_shell_command(arguments.get("command", "")) is not None
    if tool_name == "python_exec":
        return scan_dangerous_python_code(arguments.get("code", "")) is not None
    return False


def _dangerous_only(tool_name: str):
    """Approval rule for ONE execution tool (a disabled tool gets no rule:
    it is denied outright, see _build)."""
    return lambda name, tool, arguments: (
        name == tool_name and _dangerous_command_matcher(name, tool, arguments))


def _auto_deny_approver(tool_name, tool, arguments) -> bool:
    """No interactive approver wired (no session channel — CLI/workflow
    runs): destructive execution fails CLOSED (structured denial feeds back
    to the model). Chat sessions replace this via make_session_approver."""
    return False


def _hub_session_id(session_id: str | None) -> str:
    """The chat channel behind a (possibly namespaced) agent session id:
    ``<session>`` for the root agent, ``<session>::<worker>`` / ``::<subagent-N>``
    for the members it delegates to."""
    return (session_id or "").split("::", 1)[0].strip()


def make_session_approver(hub, session_id: str, owner: str | None = None):
    """InteractiveApprover: surface dangerous shell/python as an approval
    card on the session channel; timeout = deny (fail closed). ``owner``
    labels the card with the team member that asked."""
    from .interaction import InteractiveApprover

    return InteractiveApprover(hub, session_id, owner=owner)


def make_session_responder(hub, session_id: str):
    """ask_user bridge: (question, options, timeout) → hub round-trip."""
    def responder(question: str, options: list[str], timeout: float):
        return hub.ask_user(session_id, question, options, timeout)

    return responder
