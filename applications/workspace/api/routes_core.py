"""Core REST API: workspaces, agents, sessions, messages, settings.

All handlers read shared services from ``request.app.state`` (the app factory
wires them). Handlers are thin: validation + store calls; no runtime logic —
chat execution and workflow execution live in their services (Phase 3/5/6).
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from .. import config

router = APIRouter(prefix="/api")


# ---------------------------------------------------------------------------
# health / environment
# ---------------------------------------------------------------------------

@router.get("/health")
def health(request: Request):
    store = request.app.state.store
    return {
        "status": "ok",
        "workspaces": len(store.list_workspaces()),
        "model": request.app.state.model_config.as_dict(),
        "version": "workspace-0.1",
    }


@router.get("/settings")
def get_settings(request: Request):
    """Effective environment/settings view (key material never included)."""
    model = request.app.state.model_config.as_dict()
    return {
        "model": model,
        "server": {
            "host": request.app.state.server_config.host,
            "port": request.app.state.server_config.port,
        },
        "home": str(config.workspace_home()),
    }


@router.get("/metrics")
def get_metrics(request: Request):
    """Workspace-wide runtime metrics (M9 MetricsRegistry, live counters)."""
    registry = request.app.state.metrics_registry
    return {"text": registry.render_text(), "snapshot": registry.snapshot()}


# ---------------------------------------------------------------------------
# workspaces
# ---------------------------------------------------------------------------

class WorkspaceIn(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    root_path: str = Field(min_length=1)


@router.get("/workspaces")
def list_workspaces(request: Request):
    return request.app.state.store.list_workspaces()


@router.post("/workspaces", status_code=201)
def create_workspace(body: WorkspaceIn, request: Request):
    root = Path(body.root_path)
    if not root.is_absolute():
        raise HTTPException(422, "root_path must be absolute")
    root.mkdir(parents=True, exist_ok=True)
    return request.app.state.store.create_workspace(body.name, str(root.resolve()))


@router.get("/workspaces/{workspace_id}")
def get_workspace(workspace_id: str, request: Request):
    row = request.app.state.store.get_workspace(workspace_id)
    if row is None:
        raise HTTPException(404, "workspace not found")
    return row


class WorkspacePatch(BaseModel):
    name: str | None = None
    root_path: str | None = None
    settings: dict | None = None


@router.patch("/workspaces/{workspace_id}")
def update_workspace(workspace_id: str, body: WorkspacePatch, request: Request):
    row = request.app.state.store.update_workspace(
        workspace_id, name=body.name, root_path=body.root_path, settings=body.settings
    )
    if row is None:
        raise HTTPException(404, "workspace not found")
    return row


@router.delete("/workspaces/{workspace_id}", status_code=204)
def delete_workspace(workspace_id: str, request: Request):
    if not request.app.state.store.delete_workspace(workspace_id):
        raise HTTPException(404, "workspace not found")


# ---------------------------------------------------------------------------
# agents
# ---------------------------------------------------------------------------

class AgentIn(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    description: str = ""
    instructions: str = ""
    model_id: str | None = None
    max_steps: int = Field(default=40, ge=1, le=200)
    tool_names: list[str] = Field(default_factory=list)
    worker_ids: list[str] = Field(default_factory=list)
    enable_file_tools: bool = False
    enable_shell: bool = True
    enable_memory: bool = False
    config: dict = Field(default_factory=dict)


@router.get("/workspaces/{workspace_id}/agents")
def list_agents(workspace_id: str, request: Request):
    return request.app.state.store.list_agents(workspace_id)


@router.post("/workspaces/{workspace_id}/agents", status_code=201)
def create_agent(workspace_id: str, body: AgentIn, request: Request):
    if request.app.state.store.get_workspace(workspace_id) is None:
        raise HTTPException(404, "workspace not found")
    return request.app.state.store.create_agent(workspace_id, **body.model_dump())


@router.get("/agents/{agent_id}")
def get_agent(agent_id: str, request: Request):
    row = request.app.state.store.get_agent(agent_id)
    if row is None:
        raise HTTPException(404, "agent not found")
    return row


@router.patch("/agents/{agent_id}")
def update_agent(agent_id: str, body: AgentIn, request: Request):
    row = request.app.state.store.update_agent(agent_id, **body.model_dump())
    if row is None:
        raise HTTPException(404, "agent not found")
    request.app.state.agent_factory.invalidate(agent_id)  # rebuild on next turn
    return row


@router.delete("/agents/{agent_id}", status_code=204)
def delete_agent(agent_id: str, request: Request):
    request.app.state.agent_factory.invalidate(agent_id)
    if not request.app.state.store.delete_agent(agent_id):
        raise HTTPException(404, "agent not found")


# ---------------------------------------------------------------------------
# sessions
# ---------------------------------------------------------------------------

class SessionIn(BaseModel):
    agent_id: str | None = None
    title: str | None = Field(default=None, max_length=120)


@router.get("/workspaces/{workspace_id}/sessions")
def list_sessions(workspace_id: str, request: Request, include_archived: bool = False):
    return request.app.state.store.list_sessions(workspace_id, include_archived=include_archived)


@router.post("/workspaces/{workspace_id}/sessions", status_code=201)
def create_session(workspace_id: str, body: SessionIn, request: Request):
    if request.app.state.store.get_workspace(workspace_id) is None:
        raise HTTPException(404, "workspace not found")
    if body.agent_id and request.app.state.store.get_agent(body.agent_id) is None:
        raise HTTPException(404, "agent not found")
    return request.app.state.store.create_session(workspace_id, agent_id=body.agent_id, title=body.title)


@router.get("/sessions/{session_id}")
def get_session(session_id: str, request: Request):
    row = request.app.state.store.get_session(session_id)
    if row is None:
        raise HTTPException(404, "session not found")
    return row


class SessionPatch(BaseModel):
    title: str | None = None
    agent_id: str | None = None
    status: str | None = None  # active | archived


@router.patch("/sessions/{session_id}")
def update_session(session_id: str, body: SessionPatch, request: Request):
    if body.status not in (None, "active", "archived"):
        raise HTTPException(422, "status must be active|archived")
    row = request.app.state.store.update_session(
        session_id, title=body.title, agent_id=body.agent_id, status=body.status
    )
    if row is None:
        raise HTTPException(404, "session not found")
    return row


@router.delete("/sessions/{session_id}", status_code=204)
def delete_session(session_id: str, request: Request):
    if not request.app.state.store.delete_session(session_id):
        raise HTTPException(404, "session not found")


# ---------------------------------------------------------------------------
# messages (session history; produced by the chat service in Phase 3)
# ---------------------------------------------------------------------------

@router.get("/sessions/{session_id}/messages")
def list_messages(session_id: str, request: Request, after_seq: int = 0):
    if request.app.state.store.get_session(session_id) is None:
        raise HTTPException(404, "session not found")
    return request.app.state.store.list_messages(session_id, after_seq=after_seq)
