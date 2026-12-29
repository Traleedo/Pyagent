"""MCP catalog seeding tests: catalog → plugin rows (+ real SDK connect) →
category agents. Hermetic: the catalog under test points at the repo's own
demo MCP server (official SDK, stdio), no npx/network involvement."""

import sys
from pathlib import Path

import pytest

from applications.workspace.services.mcp_catalog import (
    resolve_config,
    seed_mcp_workspace,
)
from applications.workspace.services.plugin_service import PluginService
from applications.workspace.store import WorkspaceStore

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_SERVER = str(REPO_ROOT / "_mcp_sdk_server.py")


def _mini_catalog() -> list[dict]:
    return [{
        "name": "demo", "category": "local", "label": "本地 demo",
        "description": "仓库自带 demo 服务器（add/greet）",
        "config": {"transport": "sdk", "command": "python", "args": [DEMO_SERVER],
                   "env": {}},
    }]


def _mini_categories() -> list[dict]:
    """Same shape as the real AGENT_CATEGORIES entries, bound to the mini
    catalog's single plugin."""
    return [{
        "id": "local", "call_name": "local_workbench", "name": "本地工作台",
        "description": "测试分类：绑定 demo 插件",
        "plugins": ["demo"],
        "instructions": "测试用分类 agent。",
        "max_steps": 10, "planning_interval": 0,
        "enable_file_tools": True, "enable_shell": False, "enable_memory": True,
        "enable_python": False, "enable_web": False, "enable_tasks": True,
        "enable_subagents": False,
    }]


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("PYAGENT_WORKSPACE_HOME", str(tmp_path / "home"))
    root = tmp_path / "root"
    root.mkdir(parents=True, exist_ok=True)
    store = WorkspaceStore(tmp_path / "workspace.db")
    store.set_up()
    workspace = store.create_workspace("测试空间", str(root))
    service = PluginService(store)
    yield store, service, workspace, root
    service.shutdown()


def test_resolve_config_placeholders(monkeypatch):
    monkeypatch.setenv("MY_TOKEN", "tok-123")
    config, missing = resolve_config(
        {"command": "cmd", "args": ["/c", "npx", "-y", "pkg", "{workspace_root}",
                                    "${MY_TOKEN}", "${ABSENT:-fallback}", "${ABSENT2}"],
         "env": {"TOKEN": "${MY_TOKEN}", "GONE": "${ABSENT_VAR}"}},
        r"D:\work\some root",
    )
    assert config["args"] == ["/c", "npx", "-y", "pkg", "D:/work/some root",
                              "tok-123", "fallback", ""]
    assert config["env"] == {"TOKEN": "tok-123"}  # unset → dropped
    assert "ABSENT2" in missing and "ABSENT_VAR" in missing


def test_seed_creates_plugins_and_category_agents(env):
    store, plugins, workspace, root = env
    summary = seed_mcp_workspace(store, plugins, workspace["workspace_id"],
                                 str(root), catalog=_mini_catalog(),
                                 categories=_mini_categories())

    # plugin row created + really connected through the official SDK transport
    assert summary["created_plugins"] == ["demo"]
    assert summary["connected"] == ["demo"]
    assert summary["connect_failed"] == {}
    row = next(p for p in store.list_plugins(workspace["workspace_id"])
               if p["name"] == "demo")
    assert row["status"] == "connected"
    names = [t["name"] for t in row["tools"]]
    assert names == ["demo_add", "demo_greet"]
    assert plugins.is_live(row["plugin_id"])

    # category agent created, bound to the connected tools by name
    assert summary["created_agents"] == ["本地工作台"]
    agent = store.list_agents(workspace["workspace_id"])[-1]
    assert agent["config"]["mcp_category"] == "local"
    assert agent["config"]["call_name"] == "local_workbench"
    assert {"demo_add", "demo_greet"} <= set(agent["tool_names"])

    # the bound tools resolve in the master registry (the path agents build from)
    registry = plugins.master_registry(workspace["workspace_id"], str(root))
    assert "demo_add" in registry.tools


def test_seed_is_idempotent(env):
    store, plugins, workspace, root = env
    ws = workspace["workspace_id"]
    first = seed_mcp_workspace(store, plugins, ws, str(root),
                               catalog=_mini_catalog(), categories=_mini_categories())
    second = seed_mcp_workspace(store, plugins, ws, str(root),
                                catalog=_mini_catalog(), categories=_mini_categories())
    assert first["created_plugins"] == ["demo"]
    assert second["created_plugins"] == []
    assert second["created_agents"] == [] and second["skipped_agents"] == ["本地工作台"]
    assert len(store.list_plugins(ws)) == 1
    assert len([a for a in store.list_agents(ws)
                if (a["config"] or {}).get("mcp_category") == "local"]) == 1


def test_seed_survives_dead_transports(env):
    """Rows persist, transports don't: a fresh PluginService (as after a
    restart) must reconnect the still-'connected' row and rebuild live tools."""
    store, plugins, workspace, root = env
    ws = workspace["workspace_id"]
    seed_mcp_workspace(store, plugins, ws, str(root),
                       catalog=_mini_catalog(), categories=_mini_categories())
    old_row = next(p for p in store.list_plugins(ws) if p["name"] == "demo")
    plugins.shutdown()  # transports die (as on process exit)

    fresh = PluginService(store)
    assert not fresh.is_live(old_row["plugin_id"])
    summary = seed_mcp_workspace(store, fresh, ws, str(root),
                                 catalog=_mini_catalog(), categories=_mini_categories())
    assert summary["connected"] == ["demo"]  # stale row got reconnected
    assert fresh.is_live(old_row["plugin_id"])
    registry = fresh.master_registry(ws, str(root))
    assert "demo_add" in registry.tools
    fresh.shutdown()
