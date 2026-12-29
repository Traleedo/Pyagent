"""M10 workspace API tests: interaction hub endpoints (respond / pending /
todos) and the preset role agents.

The approval round-trip drives the REAL hub through app.state — the run-side
block is simulated by requesting from a thread while the HTTP respond
endpoint resolves it, mirroring production usage.
"""

import threading
import time

import pytest

from fastapi.testclient import TestClient

import applications.workspace.main as workspace_main


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("PYAGENT_WORKSPACE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PYAGENT_API_KEY", "test-key")  # preset test builds a runtime agent
    app = workspace_main.create_app()
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def session(client):
    workspace_id = client.get("/api/workspaces").json()[0]["workspace_id"]
    agent = client.post(f"/api/workspaces/{workspace_id}/agents",
                        json={"name": "m10-api"}).json()
    session = client.post(f"/api/workspaces/{workspace_id}/sessions",
                          json={"agent_id": agent["agent_id"]}).json()
    return session


# ---------------------------------------------------------------------------
# pending / respond
# ---------------------------------------------------------------------------

def test_pending_empty_by_default(client, session):
    assert client.get(f"/api/sessions/{session['session_id']}/pending").json() == []


def test_respond_unknown_request_404(client, session):
    resp = client.post(f"/api/sessions/{session['session_id']}/respond",
                       json={"request_id": "missing", "approved": True})
    assert resp.status_code == 404


def test_respond_rejects_wrong_session(client, session):
    hub = None  # placeholder to keep the flow obvious; hub fetched below
    hub = client.app.state.interaction_hub
    request_id = hub._register(session["session_id"], type("R", (), {
        "session_id": "other-session", "kind": "approval", "payload": {},
        "event": threading.Event(), "result": None,
    })())
    resp = client.post(f"/api/sessions/{session['session_id']}/respond",
                       json={"request_id": request_id, "approved": True})
    assert resp.status_code == 404


def test_approval_round_trip_over_http(client, session):
    """Agent thread blocks in request_approval; the HTTP respond endpoint
    resolves it — the production wiring end to end."""
    hub = client.app.state.interaction_hub
    outcome = {}

    def agent_side():
        outcome["approved"] = hub.request_approval(
            session["session_id"], "shell", {"command": "rm -rf /tmp/x"},
            "危险删除", timeout=5.0)

    thread = threading.Thread(target=agent_side, daemon=True)
    thread.start()
    deadline = time.time() + 2.0
    while time.time() < deadline:
        pending = client.get(f"/api/sessions/{session['session_id']}/pending").json()
        if pending:
            break
        time.sleep(0.02)
    assert pending, "approval card never surfaced"
    card = pending[0]
    assert card["kind"] == "approval"
    assert card["tool_name"] == "shell"

    resp = client.post(f"/api/sessions/{session['session_id']}/respond",
                       json={"request_id": card["request_id"], "approved": True})
    assert resp.status_code == 200
    thread.join(timeout=2.0)
    assert outcome["approved"] is True
    assert client.get(f"/api/sessions/{session['session_id']}/pending").json() == []


def test_ask_user_round_trip_over_http(client, session):
    hub = client.app.state.interaction_hub
    outcome = {}

    def agent_side():
        outcome["answer"] = hub.ask_user(
            session["session_id"], "用哪个方案?", ["A", "B"], timeout=5.0)

    thread = threading.Thread(target=agent_side, daemon=True)
    thread.start()
    deadline = time.time() + 2.0
    while time.time() < deadline:
        pending = client.get(f"/api/sessions/{session['session_id']}/pending").json()
        if pending:
            break
        time.sleep(0.02)
    card = pending[0]
    assert card["kind"] == "question"
    assert card["options"] == ["A", "B"]

    resp = client.post(f"/api/sessions/{session['session_id']}/respond",
                       json={"request_id": card["request_id"], "answer": "B"})
    assert resp.status_code == 200
    thread.join(timeout=2.0)
    assert outcome["answer"] == "B"


# ---------------------------------------------------------------------------
# session todos
# ---------------------------------------------------------------------------

def test_todos_endpoint_round_trip(client, session):
    from pyagent.tool import TodoStore

    session_id = session["session_id"]
    assert client.get(f"/api/sessions/{session_id}/todos").json()["items"] == []

    workspace_id = client.get("/api/workspaces").json()[0]["workspace_id"]
    root = client.get(f"/api/workspaces/{workspace_id}").json()["root_path"]
    TodoStore(root, scope=session_id).write([
        {"content": "第一步", "status": "completed"},
        {"content": "第二步", "status": "in_progress"},
    ])
    body = client.get(f"/api/sessions/{session_id}/todos").json()
    assert [i["content"] for i in body["items"]] == ["第一步", "第二步"]
    assert "[x] 第一步" in body["rendered"]
    assert "1/2" in body["rendered"]
    assert client.get("/api/sessions/missing/todos").status_code == 404


# ---------------------------------------------------------------------------
# preset role agents
# ---------------------------------------------------------------------------

def test_preset_catalog_complete(client):
    presets = client.get("/api/agents/presets").json()
    ids = {p["preset_id"] for p in presets}
    assert {"general_assistant", "coder", "researcher", "reviewer",
            "planner", "supervisor"} <= ids
    for preset in presets:
        assert preset["instructions"]
        assert preset["max_steps"] >= 1
        assert 0 <= preset["planning_interval"] <= 20
        assert set(preset) >= {"name", "description", "instructions",
                               "enable_file_tools", "enable_shell"}


def test_preset_capability_corrections(client):
    """Every preset must be able to actually DO its job (M10.1 fix): the
    researcher writes reports, the planner reads the workspace, the
    supervisor's subagents inherit a web-capable registry."""
    by_id = {p["preset_id"]: p for p in client.get("/api/agents/presets").json()}
    assert by_id["researcher"]["enable_file_tools"] is True
    assert by_id["researcher"]["enable_web"] is True
    assert by_id["planner"]["enable_file_tools"] is True
    assert by_id["planner"]["enable_shell"] is False
    assert by_id["supervisor"]["enable_web"] is True
    assert by_id["general_assistant"]["enable_file_tools"] is True
    # planning cadence: planner the densest, coder/researcher/supervisor on
    assert by_id["planner"]["planning_interval"] == 2
    assert by_id["coder"]["planning_interval"] == 6
    assert by_id["reviewer"]["planning_interval"] == 0


def test_from_preset_creates_bound_agent(client):
    workspace_id = client.get("/api/workspaces").json()[0]["workspace_id"]
    resp = client.post(f"/api/workspaces/{workspace_id}/agents/from-preset",
                       json={"preset_id": "coder"})
    assert resp.status_code == 201
    agent = resp.json()
    assert agent["name"] == "编码专家"
    assert agent["enable_file_tools"]           # sqlite booleans come back as 1/0
    assert agent["enable_python"]
    assert not agent["enable_web"]
    assert agent["enable_subagents"]
    assert agent["instructions"].startswith("你是资深编码 agent")
    assert agent["planning_interval"] == 6

    # researcher binds web + report writing now
    researcher = client.post(f"/api/workspaces/{workspace_id}/agents/from-preset",
                             json={"preset_id": "researcher"}).json()
    assert researcher["enable_web"] and not researcher["enable_shell"]
    assert researcher["enable_file_tools"]
    assert researcher["planning_interval"] == 4

    # overrides apply
    renamed = client.post(f"/api/workspaces/{workspace_id}/agents/from-preset",
                          json={"preset_id": "planner", "name": "规划师-定制"}).json()
    assert renamed["name"] == "规划师-定制"

    # the preset is remembered → a role-readable call name when bound as a worker
    from applications.workspace.services.agent_factory import _agent_call_name
    from applications.workspace.services.agent_presets import preset_id_of

    assert agent["config"] == {"preset_id": "coder"}
    assert preset_id_of(agent) == "coder" and _agent_call_name(agent) == "coder"
    assert _agent_call_name(renamed) == "planner"  # Chinese display name, still a role

    assert client.post(f"/api/workspaces/{workspace_id}/agents/from-preset",
                       json={"preset_id": "nope"}).status_code == 404

    # the created agent actually assembles into a runtime agent
    factory = client.app.state.agent_factory
    workspace = client.app.state.store.get_workspace(workspace_id)
    runtime_agent = factory.get_agent(agent, workspace, session_id="preset-test")
    assert {"apply_patch", "python_exec", "todo_write", "task"} <= set(
        runtime_agent.tool_registry.tools.keys())
    # coder preset: web OFF — tool still registered but DENIED (shell policy)
    assert runtime_agent.permission_manager.check(
        "web_fetch", None, {"url": "https://x"}).value == "deny"
    assert runtime_agent.permission_manager.check(
        "python_exec", None, {"code": "print(1)"}).value == "allow"
    # planning visibility: cadence reaches the runtime agent with REAL prompts
    assert runtime_agent.planning_interval == 6
    assert "Facts survey" in runtime_agent.prompt_templates["planning"]["initial_plan"]
