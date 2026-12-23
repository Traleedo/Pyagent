"""Workflow REST API.

Phase 2 scope: workflow DEFINITION CRUD (pure storage, no runtime).
Phase 5/6 add: instance creation, execution start/stream, node state queries
on top of the same router.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api")


class DefinitionIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str = ""
    graph: dict = Field(default_factory=dict)
    variables: list = Field(default_factory=list)


@router.get("/workspaces/{workspace_id}/workflows")
def list_definitions(workspace_id: str, request: Request):
    return request.app.state.store.list_definitions(workspace_id)


@router.post("/workspaces/{workspace_id}/workflows", status_code=201)
def create_definition(workspace_id: str, body: DefinitionIn, request: Request):
    if request.app.state.store.get_workspace(workspace_id) is None:
        raise HTTPException(404, "workspace not found")
    return request.app.state.store.create_definition(
        workspace_id, body.name, body.description, graph=body.graph, variables=body.variables
    )


@router.get("/workflows/{definition_id}")
def get_definition(definition_id: str, request: Request):
    row = request.app.state.store.get_definition(definition_id)
    if row is None:
        raise HTTPException(404, "workflow definition not found")
    return row


@router.patch("/workflows/{definition_id}")
def update_definition(definition_id: str, body: DefinitionIn, request: Request):
    row = request.app.state.store.update_definition(
        definition_id, name=body.name, description=body.description,
        graph=body.graph, variables=body.variables, bump_version=True,
    )
    if row is None:
        raise HTTPException(404, "workflow definition not found")
    return row


@router.delete("/workflows/{definition_id}", status_code=204)
def delete_definition(definition_id: str, request: Request):
    if not request.app.state.store.delete_definition(definition_id):
        raise HTTPException(404, "workflow definition not found")
