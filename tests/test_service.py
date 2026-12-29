"""M9.5 service wrapper tests — guarded like the MCP SDK backend.

FastAPI is an optional extra: when absent we pin the install-guard error;
when present (with httpx for the test client) we exercise the endpoints
end-to-end against a workspace fixture — no API key needed for the read
endpoints, and POST /runs is exercised with a monkeypatched agent builder.
"""

import pytest

from applications.coding_agent.service import ServiceDependencyError, create_app

try:
    import fastapi  # noqa: F401
    from fastapi.testclient import TestClient

    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False


def test_install_guard_when_fastapi_missing():
    if HAS_FASTAPI:
        pytest.skip("fastapi installed — guard path not applicable")
    with pytest.raises(ServiceDependencyError, match=r"pyagent\[service\]"):
        create_app(".")


@pytest.mark.skipif(not HAS_FASTAPI, reason="requires the pyagent[service] extra (fastapi)")
def test_health_and_runs_endpoints(tmp_path, monkeypatch):
    import sqlite3

    from pyagent.state import CheckpointStore
    from pyagent.state.state import RunState, RunStatus, SessionState, Timing, View

    app = create_app(tmp_path, max_steps=5)
    client = TestClient(app)

    # /health
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

    # GET /runs on an empty workspace: empty list
    assert client.get("/runs").json() == {"runs": []}
    # GET /runs/{id} on an empty workspace: 404
    assert client.get("/runs/missing").status_code == 404

    # Seed one persisted run; GET endpoints must see it without any agent.
    # (The service only creates .pyagent/ when a run is built — an empty
    # workspace has no directory yet.)
    (tmp_path / ".pyagent").mkdir(parents=True, exist_ok=True)
    store = CheckpointStore(sqlite3.connect(str(tmp_path / ".pyagent" / "checkpoints.db")))
    store.set_up()
    store.put(
        SessionState(session_id="s1", created_at=1.0, context={}, last_run_id="r1", metadata={}),
        RunState(
            run_id="r1",
            session_id="s1",
            task="seeded task",
            status=RunStatus.SUCCESS,
            steps_number=2,
            steps=[],
            context_view=View(steps=[]),
            viewed_step_count=0,
            token_usage=None,
            timing=Timing(start_time=1.0, end_time=2.0),
            error=None,
        ),
    )
    store.close()

    listing = client.get("/runs").json()["runs"]
    assert any(row["run_id"] == "r1" for row in listing)

    detail = client.get("/runs/r1").json()
    assert detail["status"] == "success"
    assert detail["task"] == "seeded task"
    assert detail["steps_number"] == 2


@pytest.mark.skipif(not HAS_FASTAPI, reason="requires the pyagent[service] extra (fastapi)")
def test_post_run_uses_built_agent(tmp_path, monkeypatch):
    """POST /runs wires the task through build_coding_agent — verified by
    monkeypatching the lazy builder instead of calling a real model."""
    import applications.coding_agent.service as service_module

    calls = {}

    class FakeAgent:
        current_run_id = "fake-run-1"

        def run(self, task):
            calls["task"] = task
            return "fake output"

    class FakeStore:
        def get(self, run_id):
            class Row:
                status = type("S", (), {"value": "success"})
            return Row()

        def close(self):
            pass

    def fake_build_agent(workspace, max_steps):
        calls["workspace"] = str(workspace)
        calls["max_steps"] = max_steps
        return FakeAgent(), FakeStore()

    monkeypatch.setattr(service_module, "_build_agent", fake_build_agent)
    client = TestClient(create_app(tmp_path, max_steps=7))
    response = client.post("/runs", json={"task": "write a haiku"})
    assert response.status_code == 200
    body = response.json()
    assert body["run_id"] == "fake-run-1"
    assert body["output"] == "fake output"
    assert body["status"] == "success"
    assert calls == {"workspace": str(tmp_path.resolve()), "max_steps": 7, "task": "write a haiku"}
