"""Plugin service tests: builtin seeding, master registry, agent binding via
the plugin layer, tool logs, and a REAL MCP server round trip (the framework's
fake stdio server speaks the actual JSON-RPC protocol)."""

import json
import sys
import textwrap

import pytest

from applications.workspace.services.agent_factory import AgentFactory
from applications.workspace.services.model_factory import ModelFactory
from applications.workspace.services.plugin_service import PluginError, PluginService
from applications.workspace.store import WorkspaceStore

FAKE_SERVER = r"""
import json, sys
sys.stdin.reconfigure(encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8")

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

TOOLS = [
    {"name": "echo", "description": "Echo back the given text.",
     "inputSchema": {"type": "object",
                     "properties": {"text": {"type": "string", "description": "Text to echo."}},
                     "required": ["text"]}},
    {"name": "add", "description": "Add two integers.",
     "inputSchema": {"type": "object",
                     "properties": {"a": {"type": "integer", "description": "First."},
                                    "b": {"type": "integer", "description": "Second."}},
                     "required": ["a", "b"]}},
]

for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    req = json.loads(raw)
    method, rid = req.get("method"), req.get("id")
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": rid,
              "result": {"protocolVersion": req["params"]["protocolVersion"],
                         "capabilities": {"tools": {}},
                         "serverInfo": {"name": "fake-mcp", "version": "0.1.0"}}})
    elif method == "notifications/initialized":
        pass
    elif method == "tools/list":
        send({"jsonrpc": "2.0", "id": rid, "result": {"tools": TOOLS}})
    elif method == "tools/call":
        name = req["params"]["name"]
        args = req["params"].get("arguments") or {}
        if name == "add":
            send({"jsonrpc": "2.0", "id": rid,
                  "result": {"content": [{"type": "text", "text": str(args["a"] + args["b"])}],
                             "isError": False}})
        else:
            send({"jsonrpc": "2.0", "id": rid,
                  "result": {"content": [{"type": "text", "text": "echo: " + str(args.get("text"))}],
                             "isError": False}})
    elif rid is not None:
        send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "no such method"}})
"""


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("PYAGENT_WORKSPACE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PYAGENT_API_KEY", "test-key")
    root = tmp_path / "root"
    root.mkdir(parents=True)
    store = WorkspaceStore(tmp_path / "workspace.db")
    store.set_up()
    ws = store.create_workspace("w", str(root))
    service = PluginService(store)
    service.ensure_seeded(ws["workspace_id"])
    yield {"store": store, "ws": ws, "root": root, "service": service}
    service.shutdown()
    store.close()


def test_builtin_seeding_is_idempotent(env):
    rows = env["service"].store_rows(env["ws"]["workspace_id"])
    assert {r["name"] for r in rows} >= {"workspace_files", "shell", "memory"}
    env["service"].ensure_seeded(env["ws"]["workspace_id"])
    assert len(env["service"].store_rows(env["ws"]["workspace_id"])) == len(rows)


def test_master_registry_builtin_tools(env):
    ws_id = env["ws"]["workspace_id"]
    root = str(env["root"])

    registry = env["service"].master_registry(ws_id, root)
    names = set(registry.tools.keys())
    assert {"read_file", "write_file", "edit_file", "list_dir", "glob", "grep",
            "shell", "memory_add", "memory_search", "memory_forget"} <= names

    # disabling a plugin removes its tools from the master registry
    rows = {r["name"]: r for r in env["service"].store_rows(ws_id)}
    env["store"].update_plugin(rows["workspace_files"]["plugin_id"], enabled=False)
    registry2 = env["service"].master_registry(ws_id, root)
    assert "read_file" not in registry2
    assert "shell" in registry2  # still enabled


def test_catalog_lists_schema_and_owner(env):
    catalog = env["service"].catalog(env["ws"]["workspace_id"], str(env["root"]))
    read_file = next(t for t in catalog if t["name"] == "read_file")
    assert read_file["plugin"] == "workspace_files"
    assert read_file["inputs"]["path"]["type"] == "string"
    assert read_file["output_type"] == "string"


def test_agent_binds_tools_through_plugin_layer(env, tmp_path):
    ws = env["ws"]
    store = env["store"]
    agent_row = store.create_agent(
        ws["workspace_id"], name="bound",
        tool_names=["memory_add", "glob"], enable_file_tools=False,
        enable_shell=False, enable_memory=False,
    )
    loader = lambda ids: [a for a in (store.get_agent(i) for i in ids) if a]
    factory = AgentFactory(ModelFactory(), load_agent_rows=loader, plugin_service=env["service"])
    agent = factory.get_agent(agent_row, ws)

    # bound tools resolved from the master registry; shell always present
    assert "memory_add" in agent.tool_registry
    assert "glob" in agent.tool_registry
    assert "shell" in agent.tool_registry
    assert "read_file" not in agent.tool_registry  # checkbox off, not bound

    # capability checkbox pulls the whole file family
    agent_row2 = store.update_agent(agent_row["agent_id"], enable_file_tools=True)
    factory.invalidate(agent_row["agent_id"])
    agent2 = factory.get_agent(agent_row2, ws)
    assert {"read_file", "write_file", "edit_file"} <= set(agent2.tool_registry.tools.keys())


def test_mcp_connect_round_trip_with_real_server(env):
    ws = env["ws"]
    store = env["store"]
    server_script = tmp_server(env)
    plugin = store.create_plugin(
        ws["workspace_id"], kind="mcp", name="fake_mcp",
        config={"command": sys.executable, "args": [str(server_script)]},
    )
    row = env["service"].connect_mcp(plugin["plugin_id"])
    assert row["status"] == "connected"
    names = {t["name"] for t in row["tools"]}
    assert names == {"fake_mcp_echo", "fake_mcp_add"}

    # the MCP tools are ordinary registry members and actually CALL through
    registry = env["service"].master_registry(ws["workspace_id"], str(env["root"]))
    assert "fake_mcp_echo" in registry
    result = registry.get("fake_mcp_add")(a=2, b=40)
    assert "42" in str(result)

    # disconnect removes them from the master registry
    env["service"].disconnect_mcp(plugin["plugin_id"])
    registry2 = env["service"].master_registry(ws["workspace_id"], str(env["root"]))
    assert "fake_mcp_echo" not in registry2
    plugin_row = store.get_plugin(plugin["plugin_id"])
    assert plugin_row["status"] == "disconnected"


def test_mcp_connect_failure_marks_error(env):
    ws = env["ws"]
    store = env["store"]
    plugin = store.create_plugin(
        ws["workspace_id"], kind="mcp", name="broken",
        config={"command": sys.executable,
                "args": ["-c", "import sys; sys.exit(1)"]},
    )
    with pytest.raises(PluginError):
        env["service"].connect_mcp(plugin["plugin_id"])
    row = store.get_plugin(plugin["plugin_id"])
    assert row["status"] == "error"
    assert row["error_text"]


def test_tool_logs_round_trip(env):
    ws = env["ws"]
    env["store"].add_tool_log(ws["workspace_id"], "read_file", "success",
                              arguments={"path": "a.py"}, duration_ms=5.0)
    env["store"].add_tool_log(ws["workspace_id"], "shell", "denied",
                              arguments={"command": "rm -rf /"}, error_text="denied")
    logs = env["store"].list_tool_logs(ws["workspace_id"])
    assert [log["status"] for log in logs] == ["denied", "success"]  # newest first


def tmp_server(env) -> object:
    import tempfile
    from pathlib import Path

    path = Path(tempfile.mkdtemp()) / "fake_mcp_server.py"
    path.write_text(textwrap.dedent(FAKE_SERVER), encoding="utf-8")
    return path
