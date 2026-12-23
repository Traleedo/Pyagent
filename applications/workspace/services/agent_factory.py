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
from pyagent.memory import MemoryStore, make_memory_tools
from pyagent.state import CheckpointStore
from pyagent.tool import (
    EditFileTool,
    GlobTool,
    GrepTool,
    ListDirTool,
    PermissionDecision,
    PermissionManager,
    ReadFileTool,
    ShellTool,
    ToolRegistry,
    WorkspaceSandbox,
    WriteFileTool,
    scan_dangerous_shell_command,
)

from .. import config
from .model_factory import ModelFactory
from .workspace_agent import WorkspaceAgent

WORKER_DEPTH_LIMIT = 1


@dataclass
class BuildKey:
    """Cache key: rebuild the agent instance when any input changes."""

    agent_id: str
    config_updated_at: float
    workspace_root: str

    def matches(self, other: "BuildKey") -> bool:
        return (
            self.agent_id == other.agent_id
            and self.config_updated_at == other.config_updated_at
            and self.workspace_root == other.workspace_root
        )


class AgentFactory:
    def __init__(
        self,
        model_factory: ModelFactory,
        load_agent_rows: Callable[[list[str]], list[dict]],
    ):
        self.model_factory = model_factory
        self._load_agent_rows = load_agent_rows
        self._lock = threading.Lock()
        self._agents: dict[str, WorkspaceAgent] = {}
        self._keys: dict[str, BuildKey] = {}
        self._checkpoint_stores: dict[str, CheckpointStore] = {}  # per workspace root
        self._memory_stores: dict[str, MemoryStore] = {}          # per workspace root

    # ------------------------------------------------------------------

    def get_agent(self, agent_row: dict, workspace_row: dict) -> WorkspaceAgent:
        """Return a cached live agent, rebuilding when its config changed."""
        key = BuildKey(
            agent_id=agent_row["agent_id"],
            config_updated_at=agent_row["updated_at"],
            workspace_root=workspace_row["root_path"],
        )
        with self._lock:
            cached = self._agents.get(agent_row["agent_id"])
            if cached is not None and self._keys[agent_row["agent_id"]].matches(key):
                return cached
        agent = self._build(agent_row, workspace_row)
        with self._lock:
            self._agents[agent_row["agent_id"]] = agent
            self._keys[agent_row["agent_id"]] = key
        return agent

    def invalidate(self, agent_id: str) -> None:
        with self._lock:
            self._agents.pop(agent_id, None)
            self._keys.pop(agent_id, None)

    def has_cached(self, agent_id: str) -> bool:
        """True when a live instance (with its conversation memory) exists.
        Chat uses this to decide whether to replay durable history into a
        freshly built agent (server restart → cache miss → replay)."""
        with self._lock:
            return agent_id in self._agents

    # ------------------------------------------------------------------

    def _build(self, agent_row: dict, workspace_row: dict, depth: int = 0) -> WorkspaceAgent:
        root = Path(workspace_row["root_path"])
        model = self.model_factory.get(agent_row.get("model_id"))

        registry = ToolRegistry()
        if agent_row.get("enable_file_tools"):
            sandbox = WorkspaceSandbox(root)
            registry.register_tools([
                ReadFileTool(sandbox), WriteFileTool(sandbox), ListDirTool(sandbox),
                GlobTool(sandbox), GrepTool(sandbox), EditFileTool(sandbox),
            ])

        permission_manager = PermissionManager()
        # Shell is ALWAYS registered (deny is structured feedback the model can
        # correct; an unknown tool teaches it nothing) — same policy as M5.
        registry.register(ShellTool(WorkspaceSandbox(root), timeout=60.0))
        if not agent_row.get("enable_shell", True):
            permission_manager.deny("shell")
        else:
            permission_manager.add_rule(_shell_dangerous_matcher, PermissionDecision.NEEDS_APPROVAL)
            permission_manager.approval_handler = _auto_deny_approver  # fail closed; UI gate in Phase 4+

        if agent_row.get("enable_memory"):
            for tool in make_memory_tools(self._memory_store_for(root)):
                registry.register(tool)

        # Plugin tools by name (Phase 4 supplies the master registry; until
        # then configured names resolve to nothing and are skipped).
        master: dict[str, object] = {}
        registry.register_tools(
            [master[n] for n in (agent_row.get("tool_names") or []) if n in master]
        )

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

        return WorkspaceAgent(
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
        )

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

    def _memory_store_for(self, root: Path) -> MemoryStore:
        key = str(root)
        with self._lock:
            store = self._memory_stores.get(key)
            if store is None:
                store = MemoryStore(MemoryStore.default_path(root))
                store.set_up()
                self._memory_stores[key] = store
            return store

    def close(self) -> None:
        with self._lock:
            for store in self._checkpoint_stores.values():
                store.close()
            for store in self._memory_stores.values():
                store.close()
            self._checkpoint_stores.clear()
            self._memory_stores.clear()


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
