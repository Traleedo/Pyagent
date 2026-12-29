"""Chat REST + SSE API.

Flow: POST /chat starts the run (persisted user turn + background thread);
the client opens GET /stream (SSE) — the broker's replay buffer plus seq
numbers make subscribe-before/after-start equivalent. Stop, regenerate and
resume are plain POSTs; durable history lives in the messages endpoint.
"""

from __future__ import annotations

import asyncio
import queue

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ..events import Event, STREAM_CLOSED, session_channel
from ..services.chat_service import ChatError, RunConflictError

router = APIRouter(prefix="/api")

_SSE_HEARTBEAT_SECONDS = 15.0


class ChatIn(BaseModel):
    text: str = Field(min_length=1, max_length=20000)


def _service(request: Request):
    return request.app.state.chat_service


@router.post("/sessions/{session_id}/chat")
def chat(session_id: str, body: ChatIn, request: Request):
    if request.app.state.store.get_session(session_id) is None:
        raise HTTPException(404, "session not found")
    try:
        return _service(request).chat(session_id, body.text)
    except RunConflictError as e:
        raise HTTPException(409, str(e)) from e
    except ChatError as e:
        raise HTTPException(400, str(e)) from e


@router.get("/sessions/{session_id}/stream")
def stream(session_id: str, request: Request, since_seq: int = Query(default=0)):
    broker = request.app.state.broker
    subscription = broker.subscribe(session_channel(session_id), since_seq=since_seq)

    async def event_source():
        loop = asyncio.get_running_loop()
        try:
            while True:
                try:
                    event: Event = await asyncio.wait_for(
                        loop.run_in_executor(None, subscription.queue.get), timeout=_SSE_HEARTBEAT_SECONDS
                    )
                except (asyncio.TimeoutError, TimeoutError):
                    yield ": heartbeat\n\n"  # keep proxies from closing the line
                    continue
                if event is None:
                    break
                yield event.to_sse()
                if event.event == STREAM_CLOSED:
                    break
        finally:
            subscription.close()

    return StreamingResponse(event_source(), media_type="text/event-stream", headers={
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
    })


@router.post("/sessions/{session_id}/stop")
def stop(session_id: str, request: Request):
    return _service(request).stop(session_id)


@router.post("/sessions/{session_id}/regenerate")
def regenerate(session_id: str, request: Request):
    if request.app.state.store.get_session(session_id) is None:
        raise HTTPException(404, "session not found")
    try:
        return _service(request).regenerate(session_id)
    except RunConflictError as e:
        raise HTTPException(409, str(e)) from e
    except ChatError as e:
        raise HTTPException(400, str(e)) from e


@router.get("/sessions/{session_id}/run")
def active_run(session_id: str, request: Request):
    """Active run (or null) + the session channel's current seq, so a client
    can attach to the SSE stream mid-run without replaying rendered history."""
    broker = request.app.state.broker
    return {
        "active": _service(request).active_run(session_id),
        "seq": broker.current_seq(session_channel(session_id)),
    }


@router.get("/sessions/{session_id}/runs")
def list_session_runs(session_id: str, request: Request):
    """Framework checkpoint runs for this session (M9): status, steps, resumable."""
    try:
        return _service(request).list_runs(session_id)
    except ChatError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/sessions/{session_id}/resume")
def resume_session(session_id: str, request: Request):
    """Resume the latest paused/interrupted checkpoint run (stream via /stream)."""
    try:
        return _service(request).resume(session_id)
    except RunConflictError as e:
        raise HTTPException(409, str(e)) from e
    except ChatError as e:
        raise HTTPException(400, str(e)) from e


@router.get("/sessions/{session_id}/trace/{trace_id}")
def read_trace(session_id: str, trace_id: str, request: Request):
    """One run's M9 trace spans (JSONL → JSON array, oldest first)."""
    try:
        return _service(request).read_trace(session_id, trace_id)
    except ChatError as e:
        raise HTTPException(404, str(e)) from e


# ---------------------------------------------------------------------------
# human-in-the-loop (M10): approvals + ask_user responses + task list
# ---------------------------------------------------------------------------

class RespondIn(BaseModel):
    request_id: str = Field(min_length=1)
    approved: bool | None = None   # approval requests
    answer: str | None = Field(default=None, max_length=4000)  # questions


@router.post("/sessions/{session_id}/respond")
def respond(session_id: str, body: RespondIn, request: Request):
    """Resolve a pending approval / ask_user card (M10 interaction hub)."""
    hub = request.app.state.interaction_hub
    if hub is None:
        raise HTTPException(503, "interaction hub 未启用")
    if request.app.state.store.get_session(session_id) is None:
        raise HTTPException(404, "session not found")
    if not hub.respond(session_id, body.request_id,
                       approved=body.approved, answer=body.answer):
        raise HTTPException(404, "请求不存在或已处理")
    return {"ok": True}


@router.get("/sessions/{session_id}/pending")
def pending(session_id: str, request: Request):
    """Unresolved interaction cards (reconnect recovery — SSE won't replay
    events published before the client attached)."""
    hub = request.app.state.interaction_hub
    if hub is None:
        return []
    return hub.pending(session_id)


@router.get("/sessions/{session_id}/todos")
def session_todos(session_id: str, request: Request):
    """The session task list rendered by the todo_* tools (right panel)."""
    session = request.app.state.store.get_session(session_id)
    if session is None:
        raise HTTPException(404, "session not found")
    workspace = request.app.state.store.get_workspace(session["workspace_id"])
    if workspace is None:
        raise HTTPException(404, "workspace not found")
    from pyagent.tool import TodoStore

    scope = (session_id or "").split("::")[0]
    store = TodoStore(workspace["root_path"], scope=scope)
    return {"items": store.read(), "rendered": store.render()}
