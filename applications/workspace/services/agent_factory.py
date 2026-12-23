"""Assemble WorkspaceAgent instances from agent configuration rows.

Tool sources (all real Tool objects feeding one ToolCallingAgent registry):
- workspace file tools (WorkspaceSandbox scoped to the workspace root)
- shell tool (dangerous commands need approval; ``enable_shell=False`` DENYs)
- memory tools (M7 MemoryStore + make_memory_tools) when enable_memory
- plugin-provided tools by name from the master registry (Phase 4 passes it)

Multi-agent: ``worker_ids`` rows are assembled recursively (depth 1 — workers
don't get workers) and handed to MultiStepAgent.managed_agents, so the
supervisor delegates via the framework's managed-agent path.

Runs stay checkpointed per workspace root: ``<root>/.pyagent/checkpoints.db``
(the framework's convention), enabling interrupt/resume.
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pyagent.context import MaskingCondenser
from pyagent.memory.memory import ActionStep, PlanningStep
from pyagent.state import CheckpointStore
from pyagent.tool import (
    PermissionDecision,
    PermissionManager,
    ToolRegistry,
    WorkspaceSandbox,
    scan_dangerous_shell_command,
)

from .. import config
from .model_factory import ModelFactory
from .workspace_agent import WorkspaceAgent

WORKER_DEPTH_LIMIT = 1

#: Capability-checkbox → builtin plugin tool names.
_FILE_TOOL_NAMES = {"read_file", "write_file", "edit_file", "list_dir", "glob", "grep"}
_MEMORY_TOOL_NAMES = {"memory_add", "memory_search", "memory_forget"}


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
    ):
        self.model_factory = model_factory
        self._load_agent_rows = load_agent_rows
        self.plugin_service = plugin_service
        self.metrics_registry = metrics_registry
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

    def has_cached(self, agent_id: str) -> bool:
        """True when a live instance (with its conversation memory) exists for
        any session of this agent. Chat uses this to decide whether to replay
        durable history into a freshly built agent (restart → miss → replay)."""
        with self._lock:
            return any(k.split("::")[0] == agent_id for k in self._agents)

    # ------------------------------------------------------------------

    def _build(self, agent_row: dict, workspace_row: dict, depth: int = 0,
               session_id: str | None = None) -> WorkspaceAgent:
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

        registry = ToolRegistry()
        for name in sorted(wanted):
            tool = master.get(name)
            if tool is not None:
                registry.register(tool)

        permission_manager = PermissionManager()
        # Shell is ALWAYS registered (deny is structured feedback the model can
        # correct; an unknown tool teaches it nothing) — same policy as M5.
        shell_tool = master.get("shell")
        if shell_tool is None:
            from pyagent.tool import ShellTool, WorkspaceSandbox

            shell_tool = ShellTool(WorkspaceSandbox(root), timeout=60.0)
        registry.register(shell_tool)
        if not agent_row.get("enable_shell", True):
            permission_manager.deny("shell")
        else:
            permission_manager.add_rule(_shell_dangerous_matcher, PermissionDecision.NEEDS_APPROVAL)
            permission_manager.approval_handler = _auto_deny_approver  # fail closed; UI gate lands later

        managed_workers: list[WorkspaceAgent] = []
        worker_ids = agent_row.get("worker_ids") or []
        if worker_ids and depth < WORKER_DEPTH_LIMIT:
            rows = self._load_agent_rows(worker_ids)
            known = {row["agent_id"]: row for row in rows}
            for worker_id in worker_ids:
                worker_row = known.get(worker_id)
                if worker_row is None:
                    continue
                managed_workers.append(self._build(worker_row, workspace_row, depth + 1))

        agent = WorkspaceAgent(
            name=agent_row["name"],
            description=agent_row.get("description") or "",
            instructions=agent_row.get("instructions") or "",
            tools=list(registry.tools.values()),
            model=model,
            permission_manager=permission_manager,
            checkpoint_store=self._checkpoint_store_for(root),
            condenser=MaskingCondenser(keep_recent=3),
            max_steps=int(agent_row.get("max_steps") or 40),
            managed_agents=managed_workers or None,
            session_id=session_id or None,
        )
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

    def close(self) -> None:
        with self._lock:
            for store in self._checkpoint_stores.values():
                store.close()
            self._checkpoint_stores.clear()


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _shell_dangerous_matcher(tool_name, tool, arguments) -> bool:
    if tool_name != "shell":
        return False
    command = arguments.get("command", "") if isinstance(arguments, dict) else str(arguments)
    return scan_dangerous_shell_command(command) is not None


def _auto_deny_approver(tool_name, tool, arguments) -> bool:
    """No interactive approver is wired yet — destructive shell fails CLOSED
    (structured denial feeds back to the model). The UI approval gate is a
    Phase 4+ deliverable, at which point this handler is replaced."""
    return False
