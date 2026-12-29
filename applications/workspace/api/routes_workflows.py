"""Workflow REST API: definition CRUD, instance creation (frozen snapshot),
execution start/stream (SSE with DB replay)/stop/resume/input."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ..events import STREAM_CLOSED, execution_channel
from ..services.workflow_service import WorkflowError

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


# ---------------------------------------------------------------------------
# validation (definitions)
# ---------------------------------------------------------------------------

@router.post("/workflows/validate")
def validate_graph(body: DefinitionIn, request: Request):
    from ..services.workflow_service import compile_graph

    compiled = compile_graph(body.graph)
    return {"errors": compiled["errors"], "levels": compiled["levels"]}


# ---------------------------------------------------------------------------
# instances (frozen definition snapshots)
# ---------------------------------------------------------------------------

class InstanceIn(BaseModel):
    name: str | None = Field(default=None, max_length=120)
    params: dict = Field(default_factory=dict)


@router.post("/workflows/{definition_id}/instances", status_code=201)
def create_instance(definition_id: str, body: InstanceIn, request: Request):
    try:
        return request.app.state.workflow_service.create_instance(
            definition_id, body.name, body.params)
    except WorkflowError as e:
        raise HTTPException(404, str(e)) from e


@router.get("/workspaces/{workspace_id}/instances")
def list_instances(workspace_id: str, request: Request):
    return request.app.state.store.list_instances(workspace_id)


@router.get("/instances/{instance_id}")
def get_instance(instance_id: str, request: Request):
    row = request.app.state.store.get_instance(instance_id)
    if row is None:
        raise HTTPException(404, "instance not found")
    return row


@router.patch("/instances/{instance_id}")
def update_instance(instance_id: str, body: InstanceIn, request: Request):
    row = request.app.state.store.update_instance(instance_id, name=body.name, params=body.params)
    if row is None:
        raise HTTPException(404, "instance not found")
    return row


@router.delete("/instances/{instance_id}", status_code=204)
def delete_instance(instance_id: str, request: Request):
    if not request.app.state.store.delete_instance(instance_id):
        raise HTTPException(404, "instance not found")


@router.get("/instances/{instance_id}/executions")
def list_instance_executions(instance_id: str, request: Request):
    instance = request.app.state.store.get_instance(instance_id)
    if instance is None:
        raise HTTPException(404, "instance not found")
    return request.app.state.store.list_executions(instance["workspace_id"], instance_id=instance_id)


# ---------------------------------------------------------------------------
# executions
# ---------------------------------------------------------------------------

class RunIn(BaseModel):
    inputs: dict = Field(default_factory=dict)


@router.post("/instances/{instance_id}/run")
def run_instance(instance_id: str, body: RunIn, request: Request):
    try:
        return request.app.state.workflow_service.start_run(instance_id, body.inputs)
    except WorkflowError as e:
        raise HTTPException(400, str(e)) from e


@router.get("/executions/{execution_id}")
def get_execution(execution_id: str, request: Request):
    row = request.app.state.store.get_execution(execution_id)
    if row is None:
        raise HTTPException(404, "execution not found")
    return row


@router.post("/executions/{execution_id}/stop")
def stop_execution(execution_id: str, request: Request):
    return request.app.state.workflow_service.stop(execution_id)


@router.post("/executions/{execution_id}/resume")
def resume_execution(execution_id: str, request: Request):
    try:
        return request.app.state.workflow_service.resume(execution_id)
    except WorkflowError as e:
        raise HTTPException(400, str(e)) from e


class InputIn(BaseModel):
    value: str = Field(min_length=1)


@router.post("/executions/{execution_id}/input")
def provide_input(execution_id: str, body: InputIn, request: Request):
    try:
        return request.app.state.workflow_service.provide_input(execution_id, body.value)
    except WorkflowError as e:
        raise HTTPException(400, str(e)) from e


@router.get("/executions/{execution_id}/events")
def list_execution_events(execution_id: str, request: Request, after_seq: int = 0):
    return request.app.state.store.list_execution_events(execution_id, after_seq=after_seq)


@router.get("/executions/{execution_id}/stream")
def stream_execution(execution_id: str, request: Request, since_seq: int = Query(default=0)):
    if request.app.state.store.get_execution(execution_id) is None:
        raise HTTPException(404, "execution not found")
    broker = request.app.state.broker

    async def event_source():
        loop = asyncio.get_running_loop()
        # DB replay covers everything persisted before attach (seq > since_seq
        # rows); the broker's since_seq backfill covers the race window.
        for row in request.app.state.store.list_execution_events(execution_id, after_seq=since_seq):
            payload = {**row, "event": "message"}  # SSE event name fixed; kind in data
            import json as _json
            data = _json.dumps({
                "event": row["event"], "execution_id": row["execution_id"],
                "seq": row["seq"], "ts": row["ts"], "data": row["data"],
            }, ensure_ascii=False, default=str)
            yield f"id: {row['seq']}\nevent: message\ndata: {data}\n\n"
        subscription = broker.subscribe(execution_channel(execution_id), since_seq=since_seq)
        try:
            while True:
                try:
                    event = await asyncio.wait_for(
                        loop.run_in_executor(None, subscription.queue.get), timeout=15.0)
                except (asyncio.TimeoutError, TimeoutError):
                    yield ": heartbeat\n\n"
                    continue
                if event is None:
                    break
                if event.seq <= since_seq:
                    continue  # already replayed from DB
                yield event.to_sse()
                if event.event == STREAM_CLOSED:
                    break
        finally:
            subscription.close()

    return StreamingResponse(event_source(), media_type="text/event-stream", headers={
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
    })
