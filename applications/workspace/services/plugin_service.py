"""Plugin service: the tool supply layer between plugins and Agent runtime.

A plugin = a named tool source persisted in the workspace DB:
- ``builtin`` — the framework's own tool families (workspace file tools,
  shell, long-term memory), seeded automatically per workspace and bound to
  the workspace root at registry build time;
- ``mcp`` — an MCP server (stdio JSON-RPC via pyagent's StdioMcpTransport).
  Connecting runs ``register_mcp_server``: every advertised tool becomes an
  ordinary ``McpTool`` behind the SAME validation → permission → timeout
  pipeline as every other tool (no special-casing downstream).

The service owns the per-workspace MASTER registry (the union of enabled
plugins' tools). Agents bind tools by NAME (``agents.tool_names``); the agent
factory resolves those names here. On registry changes listeners are notified
so live session agents can hot-register newly available tools.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

from pyagent.integrations.mcp.jsonrpc_client import StdioMcpTransport
from pyagent.integrations.mcp.tools import register_mcp_server
from pyagent.memory import MemoryStore, make_memory_tools
from pyagent.tool import ToolRegistry

BUILTIN_PLUGINS = [
    {
        "kind": "builtin",
        "name": "workspace_files",
        "description": "工作区文件工具：read_file / write_file / edit_file / list_dir / glob / grep（沙箱限定于工作空间根目录）",
    },
    {
        "kind": "builtin",
        "name": "shell",
        "description": "Shell 执行：工作区内命令执行；危险命令（rm -rf、curl|sh 等）默认拒绝（fail-closed 审批网关）",
    },
    {
        "kind": "builtin",
        "name": "memory",
        "description": "长期记忆：memory_add / memory_search / memory_forget（MemoryStore，跨会话持久）",
    },
]


class PluginError(RuntimeError):
    pass


class PluginService:
    def __init__(self, store=None) -> None:
        self.store = store
        self._lock = threading.RLock()
        self._mcp_registries: dict[str, ToolRegistry] = {}   # plugin_id → its live tools
        self._transports: dict[str, StdioMcpTransport] = {}  # plugin_id → live transport
        self._memory_stores: dict[str, MemoryStore] = {}     # workspace root → store
        self._listeners: list[Callable[[str], None]] = []    # notified with workspace_id

    # ------------------------------------------------------------------
    # listeners (hot registration into live agents)
    # ------------------------------------------------------------------

    def on_change(self, listener: Callable[[str], None]) -> None:
        self._listeners.append(listener)

    def _notify(self, workspace_id: str) -> None:
        for listener in list(self._listeners):
            try:
                listener(workspace_id)
            except Exception:  # a broken listener must not break plugins
                pass

    # ------------------------------------------------------------------
    # seeding
    # ------------------------------------------------------------------

    def ensure_seeded(self, workspace_id: str) -> None:
        """Create the builtin plugin rows once per workspace."""
        existing = {p["name"] for p in self.store.list_plugins(workspace_id)}
        for seed in BUILTIN_PLUGINS:
            if seed["name"] not in existing:
                self.store.create_plugin(
                    workspace_id, kind=seed["kind"], name=seed["name"],
                    description=seed["description"], enabled=True,
                )

    def store_rows(self, workspace_id: str) -> list[dict]:
        return self.store.list_plugins(workspace_id) if self.store else []

    # ------------------------------------------------------------------
    # master registry
    # ------------------------------------------------------------------

    def master_registry(self, workspace_id: str, workspace_root: str | None = None) -> ToolRegistry:
        """Union registry of every ENABLED plugin's tools (rebuilt on demand)."""
        with self._lock:
            registry = ToolRegistry()
            root = Path(workspace_root) if workspace_root else None
            plugins = {p["name"]: p for p in self.store_rows(workspace_id)}

            if root is not None:
                if (p := plugins.get("workspace_files")) and p["enabled"]:
                    registry.register_tools(self._builtin_file_tools(root))
                if (p := plugins.get("shell")) and p["enabled"]:
                    registry.register_tools(self._builtin_shell_tools(root))
                if (p := plugins.get("memory")) and p["enabled"]:
                    registry.register_tools(make_memory_tools(self._memory_store(root)))

            for plugin in self.store_rows(workspace_id):
                if plugin["kind"] == "mcp" and plugin["enabled"]:
                    live = self._mcp_registries.get(plugin["plugin_id"])
                    if live is not None:
                        registry.register_tools(list(live.tools.values()))
            return registry

    # ------------------------------------------------------------------
    # builtin tool factories (real framework tools, bound to the root)
    # ------------------------------------------------------------------

    def _builtin_file_tools(self, root: Path) -> list:
        from pyagent.tool import (
            EditFileTool, GlobTool, GrepTool, ListDirTool, ReadFileTool,
            WorkspaceSandbox, WriteFileTool,
        )

        sandbox = WorkspaceSandbox(root)
        return [
            ReadFileTool(sandbox), WriteFileTool(sandbox), ListDirTool(sandbox),
            GlobTool(sandbox), GrepTool(sandbox), EditFileTool(sandbox),
        ]

    def _builtin_shell_tools(self, root: Path) -> list:
        from pyagent.tool import ShellTool, WorkspaceSandbox

        return [ShellTool(WorkspaceSandbox(root), timeout=60.0)]

    def _memory_store(self, root: Path) -> MemoryStore:
        key = str(root)
        store = self._memory_stores.get(key)
        if store is None:
            store = MemoryStore(MemoryStore.default_path(root))
            store.set_up()
            self._memory_stores[key] = store
        return store

    # ------------------------------------------------------------------
    # tool catalog (for the UI + agent binding)
    # ------------------------------------------------------------------

    def catalog(self, workspace_id: str, workspace_root: str | None = None) -> list[dict]:
        """Every tool of every plugin with schema + binding metadata."""
        out = []
        registry = self.master_registry(workspace_id, workspace_root)
        plugins = self.store_rows(workspace_id)
        owner_of = {}
        for plugin in plugins:
            for name in self._plugin_tool_names(plugin, workspace_id, workspace_root):
                owner_of[name] = plugin
        for name, tool in registry.tools.items():
            plugin = owner_of.get(name)
            out.append({
                "name": name,
                "description": tool.description or "",
                "inputs": tool.inputs,
                "output_type": tool.output_type,
                "plugin": plugin["name"] if plugin else None,
                "plugin_id": plugin["plugin_id"] if plugin else None,
                "kind": plugin["kind"] if plugin else None,
                "enabled": bool(plugin["enabled"]) if plugin else True,
            })
        return sorted(out, key=lambda t: (t["kind"] or "", t["name"]))

    def _plugin_tool_names(self, plugin: dict, workspace_id: str, workspace_root) -> list[str]:
        if plugin["kind"] == "builtin":
            if not plugin["enabled"] or workspace_root is None:
                return []
            root = Path(workspace_root)
            if plugin["name"] == "workspace_files":
                return [t.name for t in self._builtin_file_tools(root)]
            if plugin["name"] == "shell":
                return [t.name for t in self._builtin_shell_tools(root)]
            if plugin["name"] == "memory":
                return [t.name for t in make_memory_tools(self._memory_store(root))]
            return []
        live = self._mcp_registries.get(plugin["plugin_id"])
        return list(live.tools.keys()) if live is not None else []

    # ------------------------------------------------------------------
    # MCP connect / disconnect
    # ------------------------------------------------------------------

    def connect_mcp(self, plugin_id: str) -> dict:
        plugin = self.store.get_plugin(plugin_id)
        if plugin is None:
            raise PluginError("插件不存在")
        if plugin["kind"] != "mcp":
            raise PluginError("builtin 插件无需连接")
        config = plugin["config"] or {}
        command = config.get("command")
        if not command:
            raise PluginError("MCP 配置缺少 command")

        self.store.update_plugin(plugin_id, status="connecting", error_text=None)
        transport = StdioMcpTransport(
            command=command,
            args=list(config.get("args") or []),
            env=config.get("env") or None,
            cwd=config.get("cwd") or None,
        )
        registry = ToolRegistry()
        try:
            tools = register_mcp_server(registry, transport, name_prefix=plugin["name"] + "_")
        except Exception as e:
            try:
                transport.close()
            except Exception:
                pass
            message = f"{type(e).__name__}: {e}"
            self.store.update_plugin(plugin_id, status="error", error_text=message)
            raise PluginError(f"MCP 连接失败：{message}") from e

        with self._lock:
            self._transports[plugin_id] = transport
            self._mcp_registries[plugin_id] = registry

        # Snapshot with PUBLIC attributes only (same flattened schema the UI
        # shows for builtin tools — inputs, not raw JSON Schema).
        descriptors = [
            {
                "name": t.name,
                "description": t.description or "",
                "inputs": t.inputs,
                "output_type": t.output_type,
            }
            for t in tools
        ]
        row = self.store.update_plugin(plugin_id, status="connected", tools=descriptors)
        self._notify(plugin["workspace_id"])
        return row

    def disconnect_mcp(self, plugin_id: str) -> dict:
        plugin = self.store.get_plugin(plugin_id)
        with self._lock:
            transport = self._transports.pop(plugin_id, None)
            self._mcp_registries.pop(plugin_id, None)
        if transport is not None:
            try:
                transport.close()
            except Exception:
                pass
        row = self.store.update_plugin(plugin_id, status="disconnected", tools=[])
        if plugin:
            self._notify(plugin["workspace_id"])
        return row

    def remove_mcp(self, plugin_id: str) -> None:
        plugin = self.store.get_plugin(plugin_id)
        if plugin and plugin["kind"] == "mcp":
            with self._lock:
                transport = self._transports.pop(plugin_id, None)
                self._mcp_registries.pop(plugin_id, None)
            if transport is not None:
                try:
                    transport.close()
                except Exception:
                    pass

    def shutdown(self) -> None:
        for plugin_id in list(self._transports):
            try:
                self.disconnect_mcp(plugin_id)
            except Exception:
                pass
