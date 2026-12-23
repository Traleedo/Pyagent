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
from dataclasses import dataclass, field
from typing import Any

# --- chat / agent run events (translated from runtime yields) -------------
RUN_STARTED = "run_started"
MESSAGE_STARTED = "message_started"
MESSAGE_DELTA = "message_delta"
MESSAGE_COMPLETED = "message_completed"
PLANNING_STEP = "planning_step"
TOOL_STARTED = "tool_started"
TOOL_COMPLETED = "tool_completed"
TOOL_FAILED = "tool_failed"
AGENT_HANDOFF = "agent_handoff"
STEP_COMPLETED = "step_completed"
RUN_COMPLETED = "run_completed"
RUN_FAILED = "run_failed"
RUN_INTERRUPTED = "execution_interrupted"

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

    Channels are lazily created and garbage-collected when their last
    subscriber leaves and no live run holds them. Publishing never blocks:
    each subscriber owns an unbounded queue (slow UI clients must not stall
    an agent run).
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._seqs: dict[str, int] = {}
        self._subs: dict[str, list["Subscription"]] = {}

    # ------------------------------------------------------------------
    def current_seq(self, channel: str) -> int:
        with self._lock:
            return self._seqs.get(channel, 0)

    def publish(self, channel: str, event: Event) -> Event:
        """Stamp seq/ts and fan out. Returns the stamped event (services
        persist THIS object, then publish — keep that order)."""
        with self._lock:
            seq = self._seqs.get(channel, 0) + 1
            self._seqs[channel] = seq
            event.seq = seq
            event.ts = time.time()
            subscribers = list(self._subs.get(channel, ()))
        for sub in subscribers:
            sub.queue.put_nowait(event)
        return event

    # ------------------------------------------------------------------
    def subscribe(self, channel: str) -> "Subscription":
        sub = Subscription(self, channel)
        with self._lock:
            self._subs.setdefault(channel, []).append(sub)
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
