"""M10 acceptance tests: InteractionHub round-trips + InteractiveApprover.

Blocking semantics: the hub waits on a threading.Event; tests answer from
another thread (or rely on the timeout path) exactly like the HTTP respond
endpoint does.
"""

import threading
import time

import pytest

from applications.workspace.events import EventBroker
from applications.workspace.services.interaction import InteractiveApprover, InteractionHub


@pytest.fixture()
def broker():
    return EventBroker()


@pytest.fixture()
def hub(broker):
    return InteractionHub(broker, default_timeout=0.3)


def wait_until(predicate, timeout=2.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def collect(broker, session_id):
    seen = []

    def run():
        for event in broker.subscribe(f"session:{session_id}").events():
            seen.append(event)
            if len(seen) >= 4:
                return

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return seen, thread


class TestApprovalFlow:
    def test_approve_unblocks_with_true(self, hub, broker):
        seen, _ = collect(broker, "s1")
        wait_until(lambda: len(seen) >= 1, timeout=1.0)

        def answer_later():
            hub.respond("s1", seen[0].data["request_id"], approved=True)

        threading.Timer(0.05, answer_later).start()
        assert hub.request_approval("s1", "shell", {"command": "rm -rf /"}, "危险删除") is True
        assert wait_until(lambda: any(e.event == "approval_resolved" for e in seen))
        kinds = [e.event for e in seen]
        assert "approval_required" in kinds
        resolved = next(e for e in seen if e.event == "approval_resolved")
        assert resolved.data["approved"] is True
        assert resolved.data["timed_out"] is False

    def test_deny_returns_false(self, hub, broker):
        seen, _ = collect(broker, "s1")
        wait_until(lambda: len(seen) >= 1, timeout=1.0)
        threading.Timer(0.05, lambda: hub.respond("s1", seen[0].data["request_id"], approved=False)).start()
        assert hub.request_approval("s1", "shell", {}, "r") is False

    def test_timeout_denies_fail_closed(self, hub):
        assert hub.request_approval("s1", "shell", {}, "r", timeout=0.05) is False
        assert hub.pending("s1") == []  # slot cleared after timeout

    def test_timeout_returns_none_then_late_respond_is_rejected(self, hub):
        assert hub.ask_user("s1", "在吗?", [], timeout=0.05) is None
        assert hub.respond("s1", "any-id", answer="迟到的回答") is False

    def test_request_cleared_after_resolution(self, hub):
        def answer_later():
            for _ in range(50):
                for req in hub.pending("s1"):
                    hub.respond("s1", req["request_id"], approved=True)
                    return

        threading.Timer(0.05, answer_later).start()
        hub.request_approval("s1", "shell", {}, "r")
        assert hub.pending("s1") == []

    def test_owner_rides_on_the_card_and_the_pending_list(self, hub, broker):
        """A worker's command must be visibly the WORKER's: the operator decides
        knowing which team member asked, also after a reconnect (pending())."""
        seen, _ = collect(broker, "s1")
        shown = {}

        def approve_when_visible():
            deadline = time.time() + 1.5
            while time.time() < deadline:
                for req in hub.pending("s1"):
                    shown.update(req)
                    hub.respond("s1", req["request_id"], approved=True)
                    return
                time.sleep(0.01)

        threading.Thread(target=approve_when_visible, daemon=True).start()
        assert hub.request_approval(
            "s1", "shell", {"command": "rmdir old"}, "recursive delete", owner="编码专家") is True
        assert shown["owner"] == "编码专家"
        assert wait_until(lambda: any(e.event == "approval_required" for e in seen))
        card = next(e for e in seen if e.event == "approval_required")
        assert card.data["owner"] == "编码专家"
        assert card.data["arguments"] == {"command": "rmdir old"}


class TestAskUserFlow:
    def test_answer_roundtrip(self, hub):
        def answer_later():
            while time.time() < ANSWER_DEADLINE[0]:
                for req in hub.pending("s1"):
                    hub.respond("s1", req["request_id"], answer="选 B")
                    return
                time.sleep(0.01)

        ANSWER_DEADLINE = [time.time() + 1.5]
        threading.Thread(target=answer_later, daemon=True).start()
        assert hub.ask_user("s1", "选哪个?", ["A", "B"], timeout=1.0) == "选 B"

    def test_empty_answer_means_dismissed(self, hub):
        def dismiss_later():
            while time.time() < ANSWER_DEADLINE[1]:
                for req in hub.pending("s2"):
                    hub.respond("s2", req["request_id"], answer="")
                    return
                time.sleep(0.01)

        ANSWER_DEADLINE = [0, time.time() + 1.5]
        threading.Thread(target=dismiss_later, daemon=True).start()
        assert hub.ask_user("s2", "?", [], timeout=1.0) == ""

    def test_timeout_none(self, hub):
        assert hub.ask_user("s1", "?", [], timeout=0.05) is None

    def test_options_carried_in_payload(self, hub, broker):
        seen, _ = collect(broker, "s1")

        def dismiss_later():
            deadline = time.time() + 1.5
            while time.time() < deadline:
                for req in hub.pending("s1"):
                    hub.respond("s1", req["request_id"], answer="")
                    return
                time.sleep(0.01)

        threading.Thread(target=dismiss_later, daemon=True).start()
        hub.ask_user("s1", "选?", ["甲", "乙"], timeout=1.0)
        assert wait_until(lambda: any(e.event == "ask_user" for e in seen))
        ask = next(e for e in seen if e.event == "ask_user")
        assert ask.data["options"] == ["甲", "乙"]


class TestSessionIsolation:
    def test_respond_wrong_session_rejected(self, hub):
        """A request registered on s1 must NOT be resolvable from s2: s1's
        asker times out (deny) while the s2 respond attempt returns False."""
        results = {}

        def late_attempt():
            deadline = time.time() + 1.0
            while time.time() < deadline:
                reqs = hub.pending("s1")
                if reqs:
                    results["n"] = len(reqs)
                    results["s2_respond"] = hub.respond("s2", reqs[0]["request_id"], approved=True)
                    return
                time.sleep(0.01)

        threading.Thread(target=late_attempt, daemon=True).start()
        approved = hub.request_approval("s1", "shell", {}, "r", timeout=1.0)
        assert approved is False            # timeout deny, not cross-session approve
        assert results.get("s2_respond") is False


class TestInteractiveApprover:
    def test_calls_hub_with_reason(self, hub):
        approver = InteractiveApprover(hub, "s1", timeout=1.0)

        def approve_when_visible():
            deadline = time.time() + 1.5
            while time.time() < deadline:
                pending = hub.pending("s1")
                if pending:
                    hub.respond("s1", pending[0]["request_id"], approved=True)
                    return
                time.sleep(0.01)

        threading.Thread(target=approve_when_visible, daemon=True).start()
        assert approver("shell", None, {"command": "del *.* /q"}) is True

    def test_timeout_denies(self, hub):
        approver = InteractiveApprover(hub, "s1", timeout=0.05)
        assert approver("python_exec", None, {"code": "os.system('x')"}) is False
