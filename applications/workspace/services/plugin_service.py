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
        "description": "工作区文件工具：read_file / write_file / edit_file / list_dir / glob / grep / apply_patch（沙箱限定于工作空间根目录）",
    },
    {
        "kind": "builtin",
        "name": "shell",
        "description": "Shell 执行：工作区内命令执行；危险命令触发审批门（超时默认拒绝）",
    },
    {
        "kind": "builtin",
        "name": "memory",
        "description": "长期记忆：memory_add / memory_search / memory_forget（MemoryStore，跨会话持久）",
    },
    {
        "kind": "builtin",
        "name": "python",
        "description": "Python 执行：python_exec（隔离解释器，工作区 cwd，超时+输出截断）；危险代码触发审批门",
    },
    {
        "kind": "builtin",
        "name": "web",
        "description": "Web 工具：web_fetch（网页转正文）/ web_search（Tavily/Brave 可配 key，无 key 降级 DuckDuckGo）",
    },
    {
        "kind": "builtin",
        "name": "tasks",
        "description": "任务清单：todo_write / todo_read（会话级持久，聊天页右栏可视化）",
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

    def is_live(self, plugin_id: str) -> bool:
        """True when the MCP transport for this plugin is open in THIS process
        (rows persist across restarts; transports don't)."""
        with self._lock:
            return plugin_id in self._mcp_registries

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
        # The builtin rows are per workspace, and a workspace created at runtime
        # has none until something seeds them. Nothing did until the Plugins
        # page was opened or the server restarted — so the first agents built
        # there silently ran with the shell fallback ONLY (no file / python /
        # todo / web tools) and the model resorted to writing files through
        # `echo`. This registry is the single place tools come from: enforce
        # the invariant here.
        if self.store is not None:
            self.ensure_seeded(workspace_id)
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
                if (p := plugins.get("python")) and p["enabled"]:
                    registry.register_tools(self._builtin_python_tools(root))
                if (p := plugins.get("web")) and p["enabled"]:
                    registry.register_tools(self._builtin_web_tools(root))
                if (p := plugins.get("tasks")) and p["enabled"]:
                    registry.register_tools(self._builtin_task_tools(root))

            for plugin in self.store_rows(workspace_id):
                if plugin["kind"] == "mcp" and plugin["enabled"]:
                    live = self._mcp_registries.get(plugin["plugin_id"])
                    if live is not None:
                        registry.register_tools(list(live.tools.values()))
            return registry

    @staticmethod
    def _make_transport(transport_kind: str, config: dict):
        """stdio（零依赖自研 JSON-RPC）或 sdk（官方 mcp 包）。Both sit behind
        the same McpTransport contract, so downstream never cares."""
        common = dict(
            command=config.get("command"),
            args=list(config.get("args") or []),
            env=config.get("env") or None,
            cwd=config.get("cwd") or None,
        )
        if transport_kind == "stdio":
            return StdioMcpTransport(**common)
        if transport_kind == "sdk":
            try:
                from pyagent.integrations.mcp.sdk_client import SdkStdioTransport
            except Exception as e:  # missing optional dependency
                raise PluginError(
                    "SDK 传输需要官方 mcp 包：pip install pyagent[mcp]（或 pip install mcp>=1.0）"
                ) from e
            return SdkStdioTransport(**common)
        raise PluginError(f"未知传输方式：{transport_kind!r}（支持 stdio | sdk）")

    # ------------------------------------------------------------------
    # builtin tool factories (real framework tools, bound to the root)
    # ------------------------------------------------------------------

    def _builtin_file_tools(self, root: Path) -> list:
        from pyagent.tool import (
            ApplyPatchTool, EditFileTool, GlobTool, GrepTool, ListDirTool,
            ReadFileTool, WorkspaceSandbox, WriteFileTool,
        )

        sandbox = WorkspaceSandbox(root)
        return [
            ReadFileTool(sandbox), WriteFileTool(sandbox), ListDirTool(sandbox),
            GlobTool(sandbox), GrepTool(sandbox), EditFileTool(sandbox),
            ApplyPatchTool(sandbox),
        ]

    def _builtin_shell_tools(self, root: Path) -> list:
        from pyagent.tool import ShellTool, WorkspaceSandbox

        from ..config import execution_timeout

        return [ShellTool(WorkspaceSandbox(root), timeout=execution_timeout())]

    def _builtin_python_tools(self, root: Path) -> list:
        from pyagent.tool import PythonExecTool, WorkspaceSandbox

        from ..config import execution_timeout

        return [PythonExecTool(WorkspaceSandbox(root), timeout=execution_timeout())]

    def _builtin_web_tools(self, root: Path) -> list:
        from pyagent.tool import WebFetchTool, WebSearchTool, WorkspaceSandbox

        sandbox = WorkspaceSandbox(root)
        return [WebFetchTool(sandbox), WebSearchTool(sandbox)]

    def _builtin_task_tools(self, root: Path) -> list:
        """Session task list. The store scope is patched per chat session by
        the agent factory (todo_write/todo_read bound to one scope); this
        default instance serves the workspace-wide catalog."""
        from pyagent.tool import TodoReadTool, TodoStore, TodoWriteTool

        store = TodoStore(root, scope="default")
        return [TodoWriteTool(store), TodoReadTool(store)]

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
            if plugin["name"] == "python":
                return [t.name for t in self._builtin_python_tools(root)]
            if plugin["name"] == "web":
                return [t.name for t in self._builtin_web_tools(root)]
            if plugin["name"] == "tasks":
                return [t.name for t in self._builtin_task_tools(root)]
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

        transport_kind = (config.get("transport") or "stdio").lower()
        self.store.update_plugin(plugin_id, status="connecting", error_text=None)
        try:
            transport = self._make_transport(transport_kind, config)
        except PluginError:
            self.store.update_plugin(plugin_id, status="error", error_text="unsupported transport")
            raise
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
