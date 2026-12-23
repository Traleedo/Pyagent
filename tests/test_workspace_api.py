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
