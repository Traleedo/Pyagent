"""Plugin + tool REST API.

Plugins are the tool supply layer: builtin families seeded per workspace +
user-registered MCP servers. Tools are listed from the master registry; the
execution log is written by the chat/workflow services on every real call.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from ..services.plugin_service import PluginError

router = APIRouter(prefix="/api")


class PluginIn(BaseModel):
    kind: str = "mcp"
    name: str = Field(min_length=1, max_length=80)
    description: str = ""
    config: dict = Field(default_factory=dict)


class PluginPatch(BaseModel):
    name: str | None = None
    description: str | None = None
    config: dict | None = None
    enabled: bool | None = None


@router.get("/workspaces/{workspace_id}/plugins")
def list_plugins(workspace_id: str, request: Request):
    service = request.app.state.plugin_service
    service.ensure_seeded(workspace_id)
    rows = request.app.state.store.list_plugins(workspace_id)
    workspace = request.app.state.store.get_workspace(workspace_id)
    catalog = service.catalog(workspace_id, workspace["root_path"] if workspace else None)
    counts: dict[str, int] = {}
    for tool in catalog:
        counts[tool["plugin_id"]] = counts.get(tool["plugin_id"], 0) + 1
    for row in rows:
        row["tool_count"] = counts.get(row["plugin_id"], len(row.get("tools") or []))
    return rows


@router.post("/workspaces/{workspace_id}/plugins", status_code=201)
def create_plugin(workspace_id: str, body: PluginIn, request: Request):
    if request.app.state.store.get_workspace(workspace_id) is None:
        raise HTTPException(404, "workspace not found")
    if body.kind not in ("mcp", "builtin"):
        raise HTTPException(422, "kind must be mcp|builtin")
    if body.kind == "builtin":
        raise HTTPException(422, "builtin 插件由系统内置，只能注册 MCP 服务器")
    row = request.app.state.store.create_plugin(
        workspace_id, kind=body.kind, name=body.name,
        description=body.description, config=body.config,
    )
    return row


@router.patch("/plugins/{plugin_id}")
def update_plugin(plugin_id: str, body: PluginPatch, request: Request):
    store = request.app.state.store
    plugin = store.get_plugin(plugin_id)
    if plugin is None:
        raise HTTPException(404, "plugin not found")
    row = store.update_plugin(
        plugin_id, name=body.name, description=body.description,
        config=body.config, enabled=body.enabled,
    )
    request.app.state.plugin_service._notify(plugin["workspace_id"])
    return row


@router.delete("/plugins/{plugin_id}", status_code=204)
def delete_plugin(plugin_id: str, request: Request):
    store = request.app.state.store
    plugin = store.get_plugin(plugin_id)
    if plugin is None:
        raise HTTPException(404, "plugin not found")
    if plugin["kind"] == "builtin":
        raise HTTPException(422, "builtin 插件不可删除，只能停用")
    request.app.state.plugin_service.remove_mcp(plugin_id)
    store.delete_plugin(plugin_id)
    request.app.state.plugin_service._notify(plugin["workspace_id"])


@router.post("/plugins/{plugin_id}/connect")
def connect_plugin(plugin_id: str, request: Request):
    try:
        return request.app.state.plugin_service.connect_mcp(plugin_id)
    except PluginError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/plugins/{plugin_id}/disconnect")
def disconnect_plugin(plugin_id: str, request: Request):
    plugin = request.app.state.store.get_plugin(plugin_id)
    if plugin is None:
        raise HTTPException(404, "plugin not found")
    if plugin["kind"] != "mcp":
        raise HTTPException(422, "builtin 插件无需断开（用 停用 控制可用性）")
    return request.app.state.plugin_service.disconnect_mcp(plugin_id)


@router.get("/workspaces/{workspace_id}/tools")
def list_tools(workspace_id: str, request: Request):
    service = request.app.state.plugin_service
    service.ensure_seeded(workspace_id)
    workspace = request.app.state.store.get_workspace(workspace_id)
    if workspace is None:
        raise HTTPException(404, "workspace not found")
    return service.catalog(workspace_id, workspace["root_path"])


@router.get("/workspaces/{workspace_id}/tool-logs")
def list_tool_logs(workspace_id: str, request: Request, limit: int = 100,
                   session_id: str | None = None):
    return request.app.state.store.list_tool_logs(
        workspace_id, limit=limit, session_id=session_id
    )


@router.get("/workspaces/{workspace_id}/mcp-catalog")
def get_mcp_catalog(workspace_id: str, request: Request):
    """The verified MCP server catalog + category agent definitions (data
    only — seeding is a separate explicit action)."""
    from ..services.mcp_catalog import AGENT_CATEGORIES, CATALOG

    if request.app.state.store.get_workspace(workspace_id) is None:
        raise HTTPException(404, "workspace not found")
    return {"servers": CATALOG, "agent_categories": AGENT_CATEGORIES}


@router.post("/workspaces/{workspace_id}/mcp-catalog/seed", status_code=200)
def seed_mcp_catalog(workspace_id: str, request: Request):
    """Register every verified catalog server as MCP plugins, connect them,
    and create one agent per category bound to the connected tools.

    Idempotent: existing plugin/agent rows are left alone; connections are
    re-established only when the live transport is missing. Connection
    failures do NOT roll back — the row keeps its error status (Plugins page
    shows it) and the summary reports it honestly."""
    store = request.app.state.store
    workspace = store.get_workspace(workspace_id)
    if workspace is None:
        raise HTTPException(404, "workspace not found")
    from ..services.mcp_catalog import seed_mcp_workspace

    summary = seed_mcp_workspace(
        store, request.app.state.plugin_service, workspace_id, workspace["root_path"])
    summary["connect_failed_count"] = len(summary["connect_failed"])
    return summary
