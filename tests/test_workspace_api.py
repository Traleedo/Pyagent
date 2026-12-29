"""Workspace REST API smoke tests (Phase 2) via FastAPI TestClient.

The app writes its metadata to PYAGENT_WORKSPACE_HOME — redirected to a tmp
dir so tests never touch real state.
"""

import pytest

from fastapi.testclient import TestClient

import applications.workspace.main as workspace_main


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("PYAGENT_WORKSPACE_HOME", str(tmp_path / "home"))
    # create_app reads config at construction time — build a fresh app.
    app = workspace_main.create_app()
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert "model" in body and "api_key_set" in body["model"]


def test_new_workspace_agent_gets_builtin_tools_without_restart(client, tmp_path, monkeypatch):
    """Builtin tools are per-workspace plugin rows. A workspace created at
    runtime had none until the Plugins page was opened or the server
    restarted — so its first agents silently built with the shell fallback
    ONLY (tracked run: no write_file / python_exec at all, the model wrote
    every file through `echo` and ran out of steps with nothing working)."""
    monkeypatch.setenv("PYAGENT_API_KEY", "test-key")
    root = tmp_path / "fresh"
    ws = client.post("/api/workspaces", json={"name": "fresh", "root_path": str(root)}).json()
    assert {"workspace_files", "python", "shell", "tasks"} <= {
        p["name"] for p in client.app.state.plugin_service.store_rows(ws["workspace_id"])}

    agent_row = client.post(f"/api/workspaces/{ws['workspace_id']}/agents", json={"name": "helper"}).json()
    agent = client.app.state.agent_factory.get_agent(
        agent_row, client.app.state.store.get_workspace(ws["workspace_id"]))
    assert {"write_file", "read_file", "apply_patch", "python_exec", "todo_write", "shell"} <= set(
        agent.tool_registry.tools)


def test_workspace_session_agent_flow(client):
    # seeded on first boot
    workspaces = client.get("/api/workspaces").json()
    assert len(workspaces) == 1
    workspace_id = workspaces[0]["workspace_id"]

    agents = client.get(f"/api/workspaces/{workspace_id}/agents").json()
    assert len(agents) == 1 and agents[0]["name"] == "assistant"

    # create a second agent
    resp = client.post(f"/api/workspaces/{workspace_id}/agents", json={
        "name": "tester", "description": "runs tests", "max_steps": 10,
        "enable_file_tools": True,
    })
    assert resp.status_code == 201
    agent = resp.json()

    # create a session bound to it
    resp = client.post(f"/api/workspaces/{workspace_id}/sessions",
                       json={"agent_id": agent["agent_id"], "title": "demo"})
    assert resp.status_code == 201
    session = resp.json()

    # rename + archive
    assert client.patch(f"/api/sessions/{session['session_id']}",
                        json={"title": "renamed"}).json()["title"] == "renamed"
    assert client.patch(f"/api/sessions/{session['session_id']}",
                        json={"status": "archived"}).json()["status"] == "archived"
    assert client.get(f"/api/workspaces/{workspace_id}/sessions").json() == []
    assert len(client.get(f"/api/workspaces/{workspace_id}/sessions?include_archived=true").json()) == 1

    # messages listing works (empty until chat service runs)
    assert client.get(f"/api/sessions/{session['session_id']}/messages").json() == []

    # bad agent id → 404
    assert client.post(f"/api/workspaces/{workspace_id}/sessions",
                       json={"agent_id": "nope"}).status_code == 404


def test_definition_crud(client):
    workspaces = client.get("/api/workspaces").json()
    workspace_id = workspaces[0]["workspace_id"]

    resp = client.post(f"/api/workspaces/{workspace_id}/workflows",
                       json={"name": "pipe", "description": "d"})
    assert resp.status_code == 201
    definition = resp.json()
    assert definition["version"] == 1

    updated = client.patch(f"/api/workflows/{definition['definition_id']}",
                           json={"name": "pipe2", "description": "", "graph": {"nodes": []}}).json()
    assert updated["version"] == 2 and updated["name"] == "pipe2"

    listing = client.get(f"/api/workspaces/{workspace_id}/workflows").json()
    assert len(listing) == 1

    assert client.delete(f"/api/workflows/{definition['definition_id']}").status_code == 204
    assert client.get(f"/api/workflows/{definition['definition_id']}").status_code == 404


def test_settings_endpoint_hides_key(client):
    body = client.get("/api/settings").json()
    assert "api_key_set" in body["model"]
    assert "PYAGENT_API_KEY" not in __import__("json").dumps(body)


def test_plugins_tools_and_logs_endpoints(client):
    workspaces = client.get("/api/workspaces").json()
    workspace_id = workspaces[0]["workspace_id"]

    # builtin plugins seeded on first listing
    plugins = client.get(f"/api/workspaces/{workspace_id}/plugins").json()
    assert {p["name"] for p in plugins} >= {"workspace_files", "shell", "memory"}
    assert all(p["tool_count"] > 0 for p in plugins)

    # tool catalog from the master registry
    tools = client.get(f"/api/workspaces/{workspace_id}/tools").json()
    names = {t["name"] for t in tools}
    assert {"read_file", "shell", "memory_add"} <= names
    read_file = next(t for t in tools if t["name"] == "read_file")
    assert read_file["inputs"]["path"]["type"] == "string"

    # mcp plugin creation requires kind=mcp; builtin creation rejected
    resp = client.post(f"/api/workspaces/{workspace_id}/plugins",
                       json={"kind": "builtin", "name": "x"})
    assert resp.status_code == 422

    # tool logs endpoint works (empty until a real tool call)
    assert client.get(f"/api/workspaces/{workspace_id}/tool-logs").json() == []


def test_model_settings_runtime_override(client, monkeypatch):
    """No env key on this app instance → settings PUT lets chat start (the run
    itself then fails against the fake provider, honestly, via run_failed)."""
    import applications.workspace.main as wm

    # remove the env key INSIDE the running app: clear + env fallback absent
    monkeypatch.delenv("PYAGENT_API_KEY", raising=False)
    client.put("/api/settings/model", json={"reset": True})
    body = client.get("/api/settings").json()["model"]
    assert body["source"] == "env" and body["api_key_set"] is False

    # chat now refuses (no key anywhere)
    workspaces = client.get("/api/workspaces").json()
    workspace_id = workspaces[0]["workspace_id"]
    agents = client.get(f"/api/workspaces/{workspace_id}/agents").json()
    session = client.post(f"/api/workspaces/{workspace_id}/sessions",
                          json={"agent_id": agents[0]["agent_id"]}).json()
    resp = client.post(f"/api/sessions/{session['session_id']}/chat",
                       json={"text": "hello"})
    assert resp.status_code == 400

    # save an override via the UI endpoint → factory invalidated → chat STARTS
    resp = client.put("/api/settings/model", json={
        "api_key": "sk-saved-key", "api_base": "https://api.deepseek.com",
        "model_id": "deepseek-chat",
    })
    assert resp.status_code == 200
    body = client.get("/api/settings").json()["model"]
    assert body["source"] == "saved"
    assert body["api_key_set"] is True
    assert body["api_key_masked"].startswith("sk-***") and "sk-saved-key" not in __import__("json").dumps(body)

    resp = client.post(f"/api/sessions/{session['session_id']}/chat",
                       json={"text": "hello"})
    assert resp.status_code == 200  # run starts; provider auth fails later (honest run_failed)

    # validation
    assert client.put("/api/settings/model",
                      json={"api_base": "ftp://x"}).status_code == 422

    # reset back to env
    client.put("/api/settings/model", json={"reset": True})
    assert client.get("/api/settings").json()["model"]["source"] == "env"

    # offline test-connection path: unreachable base → ok:false (no raise)
    result = client.post("/api/settings/model/test", json={
        "api_key": "k", "api_base": "http://127.0.0.1:1", "model_id": "m"}).json()
    assert result["ok"] is False and result["error"]

    # missing key path
    client.put("/api/settings/model", json={"reset": True})
    result = client.post("/api/settings/model/test",
                         json={"api_base": "http://127.0.0.1:1"}).json()
    assert result["ok"] is False and "未设置" in result["error"]
