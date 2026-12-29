"""WorkspaceStore unit tests (Phase 2)."""

import pytest

from applications.workspace.store import WorkspaceStore


@pytest.fixture()
def store(tmp_path):
    store = WorkspaceStore(tmp_path / "workspace.db")
    store.set_up()
    yield store
    store.close()


def test_workspace_crud_roundtrip(store):
    ws = store.create_workspace("默认", "/tmp/demo", settings={"theme": "dark"})
    assert ws["name"] == "默认"
    assert ws["settings"] == {"theme": "dark"}

    ws2 = store.update_workspace(ws["workspace_id"], name="renamed", settings={"theme": "light"})
    assert ws2["name"] == "renamed"
    assert ws2["settings"] == {"theme": "light"}

    assert len(store.list_workspaces()) == 1
    assert store.delete_workspace(ws["workspace_id"]) is True
    assert store.get_workspace(ws["workspace_id"]) is None


def test_agent_crud_and_json_fields(store):
    ws = store.create_workspace("w", "/tmp/w")
    agent = store.create_agent(
        ws["workspace_id"], name="coder", tool_names=["read_file", "shell"],
        worker_ids=["a", "b"], enable_file_tools=True, config={"temperature": 0.2},
    )
    assert agent["tool_names"] == ["read_file", "shell"]
    assert agent["worker_ids"] == ["a", "b"]
    assert agent["enable_file_tools"] in (True, 1)
    assert agent["config"] == {"temperature": 0.2}

    updated = store.update_agent(agent["agent_id"], tool_names=["grep"], max_steps=10)
    assert updated["tool_names"] == ["grep"]
    assert updated["max_steps"] == 10


def test_session_messages_and_cascade(store):
    ws = store.create_workspace("w", "/tmp/w")
    agent = store.create_agent(ws["workspace_id"], name="a")
    session = store.create_session(ws["workspace_id"], agent_id=agent["agent_id"], title="t1")

    m1 = store.append_message(session["session_id"], "user", content="hello")
    m2 = store.append_message(session["session_id"], "assistant", content="hi",
                              tool_calls=[{"name": "grep", "arguments": {"q": "x"}}],
                              token_usage={"input_tokens": 3, "output_tokens": 5})
    assert m1["seq"] == 1 and m2["seq"] == 2
    assert m2["tool_calls"][0]["name"] == "grep"
    assert m2["token_usage"]["output_tokens"] == 5

    rows = store.list_messages(session["session_id"])
    assert [r["seq"] for r in rows] == [1, 2]

    after = store.list_messages(session["session_id"], after_seq=1)
    assert [r["seq"] for r in after] == [2]

    # regenerate: drop the tail from seq 2
    assert store.delete_messages_from(session["session_id"], 2) == 1
    assert len(store.list_messages(session["session_id"])) == 1

    # archive keeps it out of default listings
    store.update_session(session["session_id"], status="archived")
    assert store.list_sessions(ws["workspace_id"]) == []
    assert len(store.list_sessions(ws["workspace_id"], include_archived=True)) == 1

    # deleting the workspace cascades to sessions and messages
    assert store.delete_workspace(ws["workspace_id"]) is True
    assert store.get_session(session["session_id"]) is None
    assert store.list_messages(session["session_id"]) == []


def test_plugin_and_tool_logs(store):
    ws = store.create_workspace("w", "/tmp/w")
    plugin = store.create_plugin(ws["workspace_id"], kind="mcp", name="files",
                                 config={"command": "mcp-server-files"})
    assert plugin["status"] == "disconnected"
    updated = store.update_plugin(plugin["plugin_id"], status="connected",
                                  tools=[{"name": "read_file"}])
    assert updated["status"] == "connected"
    assert updated["tools"][0]["name"] == "read_file"

    store.add_tool_log(ws["workspace_id"], "read_file", "success",
                       arguments={"path": "a.py"}, duration_ms=12.5)
    logs = store.list_tool_logs(ws["workspace_id"])
    assert logs[0]["arguments"] == {"path": "a.py"}
    assert logs[0]["duration_ms"] == 12.5


def test_workflow_definition_instance_execution_events(store):
    ws = store.create_workspace("w", "/tmp/w")

    defn = store.create_definition(ws["workspace_id"], "pipeline",
                                   graph={"nodes": [], "edges": []},
                                   variables=[{"name": "path", "required": True}])
    snapshot = {"nodes": [{"id": "n1"}], "edges": [], "name": "pipeline"}
    inst = store.create_instance(ws["workspace_id"], snapshot, name="run demo",
                                 definition_id=defn["definition_id"], params={"path": "x"})
    # snapshot is frozen NOW
    assert inst["definition_snapshot"]["nodes"][0]["id"] == "n1"
    assert inst["params"] == {"path": "x"}

    # editing the definition must NOT touch the instance snapshot
    store.update_definition(defn["definition_id"], graph={"nodes": [{"id": "changed"}]},
                            bump_version=True)
    assert store.get_instance(inst["instance_id"])["definition_snapshot"]["nodes"][0]["id"] == "n1"
    assert store.get_definition(defn["definition_id"])["version"] == 2

    execution = store.create_execution(inst["instance_id"], ws["workspace_id"],
                                       inputs={"path": "x"})
    assert execution["status"] == "queued"

    for seq, (event, data) in enumerate(
        [("workflow_started", {}), ("node_started", {"node": "n1"}),
         ("node_completed", {"node": "n1"})], start=1):
        store.append_execution_event(execution["execution_id"], seq, event, data)

    events = store.list_execution_events(execution["execution_id"])
    assert [e["event"] for e in events] == ["workflow_started", "node_started", "node_completed"]
    assert [e["seq"] for e in events] == [1, 2, 3]
    assert store.list_execution_events(execution["execution_id"], after_seq=2)[0]["event"] == "node_completed"

    done = store.update_execution(
        execution["execution_id"], status="success",
        outputs={"n1": "ok"}, node_states={"n1": "success"}, timing={"total_ms": 5.0})
    assert done["status"] == "success"
    assert done["outputs"] == {"n1": "ok"}


def test_app_settings_roundtrip(store):
    assert store.get_app_setting("model") is None
    store.set_app_setting("model", {"api_key": "sk-abc", "api_base": "https://x.example"})
    assert store.get_app_setting("model")["api_key"] == "sk-abc"
    store.set_app_setting("model", None)  # delete
    assert store.get_app_setting("model") is None


# ---------------------------------------------------------------------------
# M10.2 "product-grade by default": full capability defaults + one-shot upgrade
# ---------------------------------------------------------------------------

def test_new_agents_get_full_capability_defaults(store):
    ws = store.create_workspace("w", "/tmp/w")
    agent = store.create_agent(ws["workspace_id"], name="plain")
    for flag in ("enable_file_tools", "enable_shell", "enable_python",
                 "enable_web", "enable_tasks", "enable_subagents"):
        assert agent[flag], f"{flag} should default ON"
    assert agent["planning_interval"] == 4
    # memory stays opt-in (cross-session state is a conscious choice)
    assert not agent["enable_memory"]


def test_full_defaults_upgrade_is_one_shot(store):
    """Old rows upgrade to the full set exactly once; a user's later manual
    opt-out survives restarts (guard marker in app_settings)."""
    ws = store.create_workspace("w", "/tmp/w")
    agent = store.create_agent(ws["workspace_id"], name="legacy")
    # simulate an operator disabling web AFTER the upgrade
    store.update_agent(agent["agent_id"], enable_web=0)
    marker = store.conn.execute(
        "SELECT value_json FROM app_settings WHERE key='agent_full_defaults_v1'"
    ).fetchone()
    assert marker is not None  # upgrade already applied at set_up

    # re-running migration must NOT re-flip the manual opt-out
    store._migrate()
    assert store.get_agent(agent["agent_id"])["enable_web"] in (0, False)

    # a genuinely OLD database (no marker) does get upgraded
    store.conn.execute("DELETE FROM app_settings WHERE key='agent_full_defaults_v1'")
    store.conn.execute("UPDATE agents SET enable_python=0, enable_web=0, enable_tasks=0,"
                       " enable_file_tools=0, planning_interval=0")
    store._migrate()
    upgraded = store.get_agent(agent["agent_id"])
    for flag in ("enable_file_tools", "enable_python", "enable_web", "enable_tasks"):
        assert upgraded[flag], f"{flag} should be upgraded"
    assert upgraded["planning_interval"] == 4


def test_shell_enable_v2_migration_one_shot(store):
    """v1 missed enable_shell (old 0s looked deliberate but were artifacts);
    v2 flips it exactly once and never touches later manual opt-outs."""
    ws = store.create_workspace("w", "/tmp/w")
    agent = store.create_agent(ws["workspace_id"], name="legacy_shell_off",
                               enable_shell=False)
    assert store.get_agent(agent["agent_id"])["enable_shell"] in (0, False)

    # simulate an old database missing the v2 marker
    store.conn.execute("DELETE FROM app_settings WHERE key='agent_shell_enable_v2'")
    store._migrate()
    assert store.get_agent(agent["agent_id"])["enable_shell"] in (1, True)

    # manual opt-out afterwards survives re-migration
    store.update_agent(agent["agent_id"], enable_shell=0)
    store._migrate()
    assert store.get_agent(agent["agent_id"])["enable_shell"] in (0, False)
