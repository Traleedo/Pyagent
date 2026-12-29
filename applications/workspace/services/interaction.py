"""Human-in-the-loop transport (M10): approvals + mid-run questions.

The agent runtime calls two injection points, both satisfied here:
- ``PermissionManager.approval_handler`` → :class:`InteractiveApprover`
  (dangerous shell/python become an approval card on the session's SSE
  channel; timeout denies, fail-closed)
- ``AskUserTool``'s responder → :meth:`InteractionHub.ask_user` (a question
  card; timeout returns None and the model proceeds autonomously)

Contract with the UI:
1. The run thread publishes ``approval_required`` / ``ask_user`` to the
   session channel and BLOCKS on a per-request ``threading.Event``.
2. The user answers via ``POST /api/sessions/{id}/respond`` — or after a
   reconnect via ``GET /api/sessions/{id}/pending`` (which lists unresolved
   requests; SSE replay alone cannot carry them because these events are
   published once, before the UI was attached).
3. Timeout resolves the request negatively (deny / no answer) and the run
   continues; the resolution is published so every attached UI converges.
"""

from __future__ import annotations

import threading
import uuid

from ..events import (
    APPROVAL_REQUIRED,
    APPROVAL_RESOLVED,
    ASK_USER,
    ASK_USER_ANSWERED,
    Event,
    EventBroker,
    session_channel,
)

DEFAULT_TIMEOUT_S = 120.0


class _Request:
    def __init__(self, session_id: str, kind: str, payload: dict):
        self.session_id = session_id
        self.kind = kind              # "approval" | "question"
        self.payload = payload        # what the UI needs to render the card
        self.event = threading.Event()
        self.result: dict | None = None


class InteractionHub:
    """Pending interaction requests per session, bridged over the EventBroker."""

    def __init__(self, broker: EventBroker, default_timeout: float = DEFAULT_TIMEOUT_S):
        self.broker = broker
        self.default_timeout = default_timeout
        self._lock = threading.Lock()
        self._pending: dict[str, _Request] = {}

    # ------------------------------------------------------------------
    # agent-side (blocking)
    # ------------------------------------------------------------------

    def request_approval(self, session_id: str, tool_name: str, arguments: dict,
                         reason: str, timeout: float | None = None,
                         owner: str | None = None) -> bool:
        """Ask the operator to approve one tool call. Timeout → deny.

        ``owner`` names the team member asking (a worker / sub-agent inside a
        delegation); it rides on the card so the operator knows WHOSE command
        this is — and is kept in the payload so a reconnect's ``pending()``
        list still shows it."""
        timeout = timeout or self.default_timeout
        request = _Request(session_id, "approval", {
            "tool_name": tool_name, "arguments": arguments, "reason": reason, "owner": owner,
        })
        request_id = self._register(session_id, request)
        self._publish(session_id, Event(event=APPROVAL_REQUIRED, session_id=session_id, data={
            "request_id": request_id, "tool_name": tool_name,
            "arguments": arguments, "reason": reason, "timeout": timeout, "owner": owner,
        }))
        resolved = self._wait(request_id, request, timeout)
        approved = bool(resolved and resolved.get("approved"))
        timed_out = resolved is None
        self._publish(session_id, Event(event=APPROVAL_RESOLVED, session_id=session_id, data={
            "request_id": request_id, "tool_name": tool_name,
            "approved": approved, "timed_out": timed_out,
        }))
        return approved

    def ask_user(self, session_id: str, question: str, options: list[str],
                 timeout: float | None = None) -> str | None:
        """Ask the operator a question. Timeout → None (model proceeds)."""
        timeout = timeout or self.default_timeout
        request = _Request(session_id, "question", {
            "question": question, "options": options,
        })
        request_id = self._register(session_id, request)
        self._publish(session_id, Event(event=ASK_USER, session_id=session_id, data={
            "request_id": request_id, "question": question,
            "options": options, "timeout": timeout,
        }))
        resolved = self._wait(request_id, request, timeout)
        answer = resolved.get("answer") if resolved else None
        self._publish(session_id, Event(event=ASK_USER_ANSWERED, session_id=session_id, data={
            "request_id": request_id, "question": question,
            "answered": bool(answer), "answer": answer or "",
            "timed_out": resolved is None,
        }))
        return answer

    # ------------------------------------------------------------------
    # UI-side (HTTP handlers)
    # ------------------------------------------------------------------

    def respond(self, session_id: str, request_id: str,
                approved: bool | None = None, answer: str | None = None) -> bool:
        """Resolve a pending request; returns False when it does not match
        (unknown id, other session, or already resolved)."""
        with self._lock:
            request = self._pending.get(request_id)
            if request is None or request.session_id != session_id:
                return False
            if request.kind == "approval":
                request.result = {"approved": bool(approved)}
            else:
                request.result = {"answer": answer if answer is not None else ""}
            request.event.set()
        return True

    def pending(self, session_id: str) -> list[dict]:
        """Unresolved requests for one session (reconnect recovery)."""
        with self._lock:
            return [
                {"request_id": rid, "kind": req.kind, **req.payload}
                for rid, req in self._pending.items()
                if req.session_id == session_id
            ]

    # ------------------------------------------------------------------

    def _register(self, session_id: str, request: _Request) -> str:
        request_id = uuid.uuid4().hex
        with self._lock:
            self._pending[request_id] = request
        return request_id

    def _wait(self, request_id: str, request: _Request, timeout: float) -> dict | None:
        """Block for the answer; clears the request slot on EITHER exit path
        so a late respond() can never wake a stale waiter."""
        try:
            signaled = request.event.wait(timeout)
        finally:
            with self._lock:
                self._pending.pop(request_id, None)
        return request.result if signaled else None

    def _publish(self, session_id: str, event: Event) -> None:
        self.broker.publish(session_channel(session_id), event)


class InteractiveApprover:
    """``PermissionManager.approval_handler`` adapter over the hub.

    Extracts a human-readable reason from the dangerous-code scanners so the
    approval card explains WHAT triggered the gate, not just which tool."""

    def __init__(self, hub: InteractionHub, session_id: str, timeout: float | None = None,
                 owner: str | None = None):
        self.hub = hub
        self.session_id = session_id
        self.timeout = timeout
        self.owner = owner

    def __call__(self, tool_name: str, tool, arguments) -> bool:
        args = arguments if isinstance(arguments, dict) else {}
        reason = _approval_reason(tool_name, args)
        return self.hub.request_approval(
            self.session_id, tool_name, args, reason, timeout=self.timeout, owner=self.owner)


def _approval_reason(tool_name: str, arguments: dict) -> str:
    if tool_name == "shell":
        from pyagent.tool import scan_dangerous_shell_command

        reason = scan_dangerous_shell_command(arguments.get("command", ""))
        if reason:
            return f"危险 Shell 命令：{reason}"
    elif tool_name == "python_exec":
        from pyagent.tool import scan_dangerous_python_code

        reason = scan_dangerous_python_code(arguments.get("code", ""))
        if reason:
            return f"危险 Python 代码：{reason}"
    return "该调用需要操作者批准"
