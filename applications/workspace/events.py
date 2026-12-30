"""Unified event protocol for the workspace (SSE payloads).

One envelope for every runtime-originated signal — chat streaming, tool
executions, multi-agent handoffs and workflow node transitions:

    {"event": "tool_started", "session_id": "...", "execution_id": "...",
     "seq": 12, "ts": 1735000000.0, "data": {...}}

``seq`` is a per-channel monotonic counter owned by :class:`EventBroker`.
Services persist an event BEFORE publishing it, so a reconnecting client can
replay ``seq > since_seq`` from the database and then switch to the live
queue without a gap.

The event vocabulary mirrors the runtime's real generator yields (see
``MultiStepAgent._run_stream``) and the workflow executor's node lifecycle —
nothing here is fabricated on the frontend.
"""

from __future__ import annotations

import json
import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

# --- chat / agent run events (translated from runtime yields) -------------
RUN_STARTED = "run_started"
MESSAGE_STARTED = "message_started"
MESSAGE_DELTA = "message_delta"
MESSAGE_COMPLETED = "message_completed"
PLANNING_STEP = "planning_step"
REFLECTION = "reflection"
REPORT = "progress_report"
TOOL_STARTED = "tool_started"
TOOL_COMPLETED = "tool_completed"
TOOL_FAILED = "tool_failed"
AGENT_HANDOFF = "agent_handoff"
AGENT_HANDOFF_COMPLETED = "agent_handoff_completed"
STEP_COMPLETED = "step_completed"
RUN_COMPLETED = "run_completed"
RUN_FAILED = "run_failed"
RUN_INTERRUPTED = "execution_interrupted"

# --- human-in-the-loop (M10): approval gate + mid-run questions ------------
# Published by services/interaction.py; resolved via POST .../respond. The
# run thread blocks until the answer or the timeout, so these events are
# published ONCE — a UI that attaches late must recover state through
# GET /api/sessions/{id}/pending instead of relying on SSE replay.
APPROVAL_REQUIRED = "approval_required"
APPROVAL_RESOLVED = "approval_resolved"
ASK_USER = "ask_user"
ASK_USER_ANSWERED = "ask_user_answered"

# --- workflow execution events --------------------------------------------
WORKFLOW_STARTED = "workflow_started"
NODE_STARTED = "node_started"
NODE_COMPLETED = "node_completed"
NODE_FAILED = "node_failed"
NODE_SKIPPED = "node_skipped"
WORKFLOW_COMPLETED = "workflow_completed"
WORKFLOW_FAILED = "workflow_failed"
WAITING_INPUT = "waiting_input"
INPUT_RECEIVED = "input_received"

# Terminal event per stream: lets the client stop listening cleanly.
STREAM_CLOSED = "stream_closed"


@dataclass
class Event:
    """One protocol envelope. ``seq``/``ts`` are filled by the broker."""

    event: str
    data: dict[str, Any] = field(default_factory=dict)
    session_id: str | None = None
    execution_id: str | None = None
    seq: int = 0
    ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event": self.event,
            "session_id": self.session_id,
            "execution_id": self.execution_id,
            "seq": self.seq,
            "ts": self.ts,
            "data": self.data,
        }

    def to_sse(self) -> str:
        """One SSE frame. ``id:`` carries seq so EventSource reconnects replay."""
        payload = json.dumps(self.to_dict(), ensure_ascii=False, default=str)
        return f"id: {self.seq}\nevent: message\ndata: {payload}\n\n"


def session_channel(session_id: str) -> str:
    return f"session:{session_id}"


def execution_channel(execution_id: str) -> str:
    return f"execution:{execution_id}"


class EventBroker:
    """In-process pub/sub with per-channel monotonic sequence numbers.

    Every channel keeps a bounded replay buffer: a subscriber may attach with
    ``since_seq`` and receive everything it missed before the live stream —
    so the client can open the SSE connection before (or while) a run starts
    without losing early events. Publishing never blocks: each subscriber
    owns an unbounded queue (slow UI clients must not stall an agent run).
    """

    BUFFER_SIZE = 800

    def __init__(self) -> None:
        # RLock: _unsubscribe re-enters current_seq while holding the lock.
        self._lock = threading.RLock()
        self._seqs: dict[str, int] = {}
        self._buffers: dict[str, deque[Event]] = {}
        self._subs: dict[str, list["Subscription"]] = {}

    # ------------------------------------------------------------------
    def current_seq(self, channel: str) -> int:
        with self._lock:
            return self._seqs.get(channel, 0)

    def publish(self, channel: str, event: Event, on_seq: Callable[[], None] | None = None) -> Event:
        """Stamp seq/ts, buffer, fan out.

        ``on_seq`` runs INSIDE the lock right after stamping — the hook where
        services persist the event BEFORE any subscriber receives it (the
        replay contract: DB rows always cover seq ≤ what a client may have
        already seen)."""
        with self._lock:
            seq = self._seqs.get(channel, 0) + 1
            self._seqs[channel] = seq
            event.seq = seq
            event.ts = time.time()
            self._buffers.setdefault(channel, deque(maxlen=self.BUFFER_SIZE)).append(event)
            if on_seq is not None:
                try:
                    on_seq(seq)
                except Exception:
                    pass  # persistence failure must not block fanout
            subscribers = list(self._subs.get(channel, ()))
        for sub in subscribers:
            sub.queue.put_nowait(event)
        return event

    # ------------------------------------------------------------------
    def subscribe(self, channel: str, since_seq: int = 0) -> "Subscription":
        """Attach a queue; under the same lock, backfill buffered events with
        ``seq > since_seq`` so nothing between snapshot and attach is lost."""
        sub = Subscription(self, channel)
        with self._lock:
            self._subs.setdefault(channel, []).append(sub)
            buffer = self._buffers.get(channel, ())
            for event in buffer:
                if event.seq > since_seq:
                    sub.queue.put_nowait(event)
        return sub

    def _unsubscribe(self, sub: "Subscription") -> None:
        with self._lock:
            subs = self._subs.get(sub.channel)
            if subs and sub in subs:
                subs.remove(sub)
            if subs is not None and not subs and self.current_seq(sub.channel) == 0:
                # Fresh channel with nobody left: drop it entirely.
                self._subs.pop(sub.channel, None)
                self._seqs.pop(sub.channel, None)


class Subscription:
    """A live queue of events for one channel. Iterate ``events()`` after
    optionally priming with DB replay; ``close()`` always in a finally."""

    def __init__(self, broker: EventBroker, channel: str) -> None:
        self.broker = broker
        self.channel = channel
        self.queue: queue.Queue[Event | None] = queue.Queue()

    def events(self, stop_event: threading.Event | None = None):
        """Yield events until ``close()`` (sentinel None) or ``stop_event``."""
        while True:
            if stop_event is not None and stop_event.is_set():
                return
            try:
                item = self.queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is None:
                return
            yield item

    def close(self) -> None:
        self.broker._unsubscribe(self)
        self.queue.put_nowait(None)  # wake up the consumer
