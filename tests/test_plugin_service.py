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


@pytest.mark.parametrize("shell,python", [(True, False), (False, True), (False, False), (True, True)])
def test_disabled_execution_tools_are_denied_before_any_approval_gate(env, shell, python):
    """The FIRST matching rule wins, so a capability the operator switched OFF
    must be denied outright. With shell on + python off the approval rule used
    to catch "dangerous" python first: the operator was asked to approve the
    riskiest calls of a disabled tool while benign calls were denied (four such
    calls ran in a tracked session); shell off + python on never gated python."""
    ws = env["ws"]
    row = env["store"].create_agent(
        ws["workspace_id"], name="a", enable_shell=shell, enable_python=python)
    factory = AgentFactory(ModelFactory(), load_agent_rows=lambda ids: [], plugin_service=env["service"])
    agent = factory.get_agent(row, ws)
    policy = agent.permission_manager

    def decision(tool_name, arguments):
        return policy.check(tool_name, agent.tool_registry.get(tool_name), arguments).value

    dangerous_python = {"code": "import subprocess\nsubprocess.run(['x'])"}
    assert decision("python_exec", {"code": "print(1)"}) == ("allow" if python else "deny")
    assert decision("python_exec", dangerous_python) == ("needs_approval" if python else "deny")
    assert decision("shell", {"command": "echo hi"}) == ("allow" if shell else "deny")
    assert decision("shell", {"command": "rm -rf /"}) == ("needs_approval" if shell else "deny")


def test_execution_tools_get_the_workspace_timeout(env, monkeypatch):
    """One place sets how long shell / python_exec may run — 60 s killed real
    test suites mid-run in a tracked session."""
    from applications.workspace import config

    monkeypatch.setenv("PYAGENT_TOOL_TIMEOUT", "123")
    assert config.execution_timeout() == 123.0
    root = env["root"]
    shell = env["service"]._builtin_shell_tools(root)[0]
    python_tool = env["service"]._builtin_python_tools(root)[0]
    assert shell.timeout == python_tool.timeout == 123.0
    assert shell.execution_timeout == python_tool.execution_timeout == 123.0  # the executor follows
    monkeypatch.delenv("PYAGENT_TOOL_TIMEOUT")
    assert config.execution_timeout() == config.EXECUTION_TIMEOUT_S == 300.0


@pytest.mark.parametrize("bad", ["abc", "-5", "0"])
def test_execution_timeout_ignores_unusable_values(monkeypatch, bad):
    from applications.workspace import config

    monkeypatch.setenv("PYAGENT_TOOL_TIMEOUT", bad)
    assert config.execution_timeout() == config.EXECUTION_TIMEOUT_S


def test_registry_build_seeds_a_workspace_that_never_was(env):
    """Whatever path creates a workspace row, the first registry built for it
    carries the builtins — the registry is where every agent's tools come from."""
    ws = env["store"].create_workspace("created-later", str(env["root"] / "later"))
    assert env["service"].store_rows(ws["workspace_id"]) == []  # nothing seeded yet
    registry = env["service"].master_registry(ws["workspace_id"], str(env["root"] / "later"))
    assert {"write_file", "read_file", "python_exec", "todo_write", "shell"} <= set(registry.tools)
    assert {r["name"] for r in env["service"].store_rows(ws["workspace_id"])} >= {"workspace_files", "python"}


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


def test_m10_builtin_families_seeded(env):
    """M10: python / web / tasks join the builtin plugin rows and land in
    the master registry alongside the M5 families."""
    ws_id = env["ws"]["workspace_id"]
    rows = {r["name"] for r in env["service"].store_rows(ws_id)}
    assert {"python", "web", "tasks"} <= rows

    registry = env["service"].master_registry(ws_id, str(env["root"]))
    assert {"python_exec", "web_fetch", "web_search", "todo_write", "todo_read",
            "apply_patch"} <= set(registry.tools.keys())

    catalog = env["service"].catalog(ws_id, str(env["root"]))
    owners = {t["name"]: t["plugin"] for t in catalog}
    assert owners["python_exec"] == "python"
    assert owners["web_fetch"] == "web"
    assert owners["todo_write"] == "tasks"
    assert owners["apply_patch"] == "workspace_files"


def test_m10_disabling_family_removes_its_tools(env):
    ws_id = env["ws"]["workspace_id"]
    rows = {r["name"]: r for r in env["service"].store_rows(ws_id)}
    env["store"].update_plugin(rows["web"]["plugin_id"], enabled=False)
    registry = env["service"].master_registry(ws_id, str(env["root"]))
    assert "web_fetch" not in registry
    assert "web_search" not in registry
    assert "python_exec" in registry


def test_m10_agent_capability_checkboxes_gate_registry(env):
    """New capability checkboxes union their tool families into the agent's
    registry; disabled families are still registered but DENIED (structured
    feedback, same policy as shell)."""
    ws = env["ws"]
    store = env["store"]
    loader = lambda ids: [a for a in (store.get_agent(i) for i in ids) if a]  # noqa: E731
    factory = AgentFactory(ModelFactory(), load_agent_rows=loader, plugin_service=env["service"])

    agent_row = store.create_agent(
        ws["workspace_id"], name="m10_off",
        enable_python=False, enable_web=False, enable_tasks=False,
    )
    agent = factory.get_agent(agent_row, ws)
    assert {"python_exec", "web_fetch", "web_search", "todo_write", "todo_read"} <= set(
        agent.tool_registry.tools.keys())  # registered for structured denial
    assert agent.permission_manager.check("python_exec", None, {"code": "1"}).value == "deny"

    agent_row_on = store.update_agent(
        agent_row["agent_id"], enable_python=True, enable_web=True, enable_tasks=True)
    factory.invalidate(agent_row["agent_id"])
    agent_on = factory.get_agent(agent_row_on, ws)
    assert agent_on.permission_manager.check("python_exec", None, {"code": "print(1)"}).value == "allow"
    assert agent_on.permission_manager.check("web_fetch", None, {"url": "https://x"}).value == "allow"


def test_m10_ask_user_and_task_registered_by_default(env):
    ws = env["ws"]
    store = env["store"]
    loader = lambda ids: [a for a in (store.get_agent(i) for i in ids) if a]  # noqa: E731
    factory = AgentFactory(ModelFactory(), load_agent_rows=loader, plugin_service=env["service"])

    # enable_subagents defaults on → task tool present even without a hub
    agent_row = store.create_agent(ws["workspace_id"], name="m10_sub")
    agent = factory.get_agent(agent_row, ws)
    assert "task" in agent.tool_registry
    # no hub wired → ask_user absent, approval fails closed
    assert "ask_user" not in agent.tool_registry
    assert agent.permission_manager.check("shell", None, {"command": "rm -rf /"}).value == "needs_approval"
    assert agent.permission_manager.request_approval("shell", None, {"command": "rm -rf /"}) is False

    # opt-out kills the task tool
    agent_row_off = store.update_agent(agent_row["agent_id"], enable_subagents=False)
    factory.invalidate(agent_row["agent_id"])
    assert "task" not in factory.get_agent(agent_row_off, ws).tool_registry


def test_m10_hub_wires_ask_user_and_interactive_approver(env, tmp_path):
    """Chat-session factory builds (hub + session_id) get ask_user, a hub
    approval handler, and a session-scoped TodoStore."""
    from applications.workspace.events import EventBroker
    from applications.workspace.services.interaction import InteractionHub

    ws = env["ws"]
    store = env["store"]
    loader = lambda ids: [a for a in (store.get_agent(i) for i in ids) if a]  # noqa: E731
    hub = InteractionHub(EventBroker())
    factory = AgentFactory(ModelFactory(), load_agent_rows=loader,
                           plugin_service=env["service"], interaction_hub=hub)

    agent_row = store.create_agent(ws["workspace_id"], name="m10_hub")
    agent = factory.get_agent(agent_row, ws, session_id="sess-1")
    assert "ask_user" in agent.tool_registry
    assert "task" in agent.tool_registry
    assert agent.permission_manager.approval_handler is not None

    # the wired approver surfaces on the hub as a pending approval card
    def approve_when_visible():
        import time
        deadline = time.time() + 2.0
        while time.time() < deadline:
            for req in hub.pending("sess-1"):
                assert req["kind"] == "approval"
                hub.respond("sess-1", req["request_id"], approved=True)
                return
            time.sleep(0.01)

    import threading
    threading.Thread(target=approve_when_visible, daemon=True).start()
    assert agent.permission_manager.request_approval(
        "shell", None, {"command": "rm -rf /"}) is True

    # todo tools are scoped to the chat session
    todo_store = factory.todo_store(env["root"], "sess-1")
    assert todo_store.path.name.startswith("sess-1")


def test_m10_worker_approvals_reach_the_operator_channel(env):
    """A bound worker sits at the depth limit. Its flagged commands used to
    fall to the fail-closed auto-deny: refused silently, no card, no way for
    the operator to approve. The card must surface on the ROOT session channel
    (the worker's own id is namespaced — nobody listens there) under the
    worker's name; ask_user stays root-only."""
    from applications.workspace.events import EventBroker
    from applications.workspace.services.agent_factory import _hub_session_id
    from applications.workspace.services.interaction import InteractionHub

    ws = env["ws"]
    store = env["store"]
    loader = lambda ids: [a for a in (store.get_agent(i) for i in ids) if a]  # noqa: E731
    hub = InteractionHub(EventBroker())
    factory = AgentFactory(ModelFactory(), load_agent_rows=loader,
                           plugin_service=env["service"], interaction_hub=hub)
    worker_row = store.create_agent(ws["workspace_id"], name="编码专家")
    boss_row = store.create_agent(ws["workspace_id"], name="boss", worker_ids=[worker_row["agent_id"]])
    boss = factory.get_agent(boss_row, ws, session_id="sess-w")
    worker = boss.managed_agents["agent_" + worker_row["agent_id"][:8]]  # Chinese name → id-based
    assert worker.session_id == "sess-w::agent_" + worker_row["agent_id"][:8]

    approver = worker.permission_manager.approval_handler
    assert approver.session_id == "sess-w"  # the operator's channel, not the namespace
    assert approver.owner == "编码专家"
    assert "ask_user" not in worker.tool_registry  # questions still need the root channel
    assert "ask_user" in boss.tool_registry

    # a worker's dangerous command is a real, answerable card
    import threading
    import time

    def approve_when_visible():
        deadline = time.time() + 2.0
        while time.time() < deadline:
            for req in hub.pending("sess-w"):
                assert req["owner"] == "编码专家"
                hub.respond("sess-w", req["request_id"], approved=True)
                return
            time.sleep(0.01)

    threading.Thread(target=approve_when_visible, daemon=True).start()
    assert worker.permission_manager.request_approval("shell", None, {"command": "rmdir x"}) is True
    assert hub.pending("sess-w::agent_" + worker_row["agent_id"][:8]) == []


def test_workers_without_a_hub_still_fail_closed(env):
    """No hub (CLI / workflow runs): nobody could answer, so a worker's flagged
    command is denied rather than left hanging."""
    from applications.workspace.services.agent_factory import _auto_deny_approver

    ws = env["ws"]
    store = env["store"]
    loader = lambda ids: [a for a in (store.get_agent(i) for i in ids) if a]  # noqa: E731
    factory = AgentFactory(ModelFactory(), load_agent_rows=loader, plugin_service=env["service"])
    worker_row = store.create_agent(ws["workspace_id"], name="coder")
    boss_row = store.create_agent(ws["workspace_id"], name="boss", worker_ids=[worker_row["agent_id"]])
    boss = factory.get_agent(boss_row, ws, session_id="sess-x")
    worker = boss.managed_agents["coder"]
    assert worker.permission_manager.approval_handler is _auto_deny_approver
    assert boss.permission_manager.approval_handler is _auto_deny_approver


@pytest.mark.parametrize("session_id, expected", [
    ("sess-1", "sess-1"),
    ("sess-1::coder", "sess-1"),
    ("sess-1::subagent-3", "sess-1"),
    (None, ""),
    ("  ", ""),
])
def test_hub_session_id_strips_the_agent_namespace(session_id, expected):
    from applications.workspace.services.agent_factory import _hub_session_id

    assert _hub_session_id(session_id) == expected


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


def test_mcp_sdk_transport_round_trip_with_real_server(env):
    """The OFFICIAL mcp SDK client (optional dependency) against the same
    fake stdio server — both transports sit behind one McpTransport contract,
    so the registered tools behave identically."""
    pytest.importorskip("mcp", reason="official SDK not installed (pip install mcp)")
    ws = env["ws"]
    store = env["store"]
    server_script = tmp_server(env)
    plugin = store.create_plugin(
        ws["workspace_id"], kind="mcp", name="sdk_mcp",
        config={"transport": "sdk", "command": sys.executable, "args": [str(server_script)]},
    )
    row = env["service"].connect_mcp(plugin["plugin_id"])
    assert row["status"] == "connected"
    assert {t["name"] for t in row["tools"]} == {"sdk_mcp_echo", "sdk_mcp_add"}

    registry = env["service"].master_registry(ws["workspace_id"], str(env["root"]))
    result = registry.get("sdk_mcp_add")(a=20, b=22)
    assert "42" in str(result)

    env["service"].disconnect_mcp(plugin["plugin_id"])
    assert "sdk_mcp_echo" not in env["service"].master_registry(
        ws["workspace_id"], str(env["root"]))


def test_mcp_unknown_transport_rejected(env):
    ws = env["ws"]
    store = env["store"]
    plugin = store.create_plugin(
        ws["workspace_id"], kind="mcp", name="bad_transport",
        config={"transport": "carrier-pigeon", "command": sys.executable, "args": ["-c", "pass"]},
    )
    with pytest.raises(PluginError, match="未知传输方式"):
        env["service"].connect_mcp(plugin["plugin_id"])
    assert store.get_plugin(plugin["plugin_id"])["status"] == "error"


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
