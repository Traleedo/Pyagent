"""M4 acceptance tests: checkpoint round trips, interrupted runs, resume behavior.

README testing strategy #3 (verbatim): "checkpoint round trips, interrupted
runs, and resume behavior". These tests drive CheckpointStore directly — the
agent-loop checkpoint wiring (WHEN to persist) is the next step; this file
pins WHAT each checkpoint must preserve.
"""

import json
import sqlite3

import pytest

from pyagent.context.base import View, Condensation
from pyagent.core.monitor import Timing, TokenUsage
from pyagent.memory.memory import ActionStep, TaskStep
from pyagent.state import (
    ALLOWED_TRANSITIONS,
    CheckpointStore,
    RunState,
    RunStatus,
    SessionState,
    ToolExecutionState,
    ToolExecutionStatus,
)
from pyagent.tool.result import ToolResult


@pytest.fixture()
def store():
    conn = sqlite3.connect(":memory:")
    s = CheckpointStore(conn)
    s.set_up()
    yield s
    s.close()


def make_action(step_number: int, observations: str = "obs") -> ActionStep:
    return ActionStep(
        step_number=step_number,
        timing=Timing(start_time=100.0, end_time=100.5),
        observations=observations,
    )


def make_session(session_id="sess-1") -> SessionState:
    return SessionState(
        session_id=session_id,
        created_at=1000.0,
        context={"workspace": "d:/work/demo"},
        last_run_id=None,
        metadata={"model": "fake-model"},
    )


def make_run(run_id="run-1", session_id="sess-1", steps=None) -> RunState:
    return RunState(
        run_id=run_id,
        session_id=session_id,
        task="add 2 and 3",
        status=RunStatus.RUNNING,
        steps_number=len(steps or []),
        steps=list(steps or []),
        context_view=View(steps=list(steps or [])),
        viewed_step_count=len(steps or []),
        token_usage=TokenUsage(input_tokens=10, output_tokens=5),
        timing=Timing(start_time=2000.0, end_time=2001.0),
        error=None,
    )


def make_tool_exec(call_id="call-1", run_id="run-1", status=ToolExecutionStatus.SUCCEEDED) -> ToolExecutionState:
    return ToolExecutionState(
        call_id=call_id,
        run_id=run_id,
        tool_name="calculator",
        arguments={"a": 2, "b": 3},
        status=status,
        result=ToolResult(tool_name="calculator", call_id=call_id, output=5, duration=0.1)
        if status is ToolExecutionStatus.SUCCEEDED
        else None,
        timing=Timing(start_time=2000.5, end_time=2000.6),
    )


class TestSchemaSetup:
    def test_setup_is_idempotent(self, store):
        store.set_up()  # second call must be a no-op
        rows = store.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        ).fetchall()
        table_names = {r[0] for r in rows}
        assert {"sessions", "runs", "steps", "tool_executions"} <= table_names

    def test_wal_mode_enabled(self, store, tmp_path):
        # :memory: databases cannot use WAL (SQLite limitation: they stay
        # "memory"); verify WAL on a file-backed database, like production.
        import os

        db_path = os.path.join(str(tmp_path), "wal.db")
        conn = sqlite3.connect(db_path)
        s = CheckpointStore(conn)
        s.set_up()
        try:
            mode = s.conn.execute("PRAGMA journal_mode").fetchone()[0]
            assert mode == "wal"
        finally:
            s.close()


class TestSessionRoundTrip:
    def test_save_and_load_session(self, store):
        session = make_session()
        store.save_session(session)
        loaded = store.load_session("sess-1")
        assert loaded == session  # dataclass equality: every field survives

    def test_load_missing_session_returns_none(self, store):
        assert store.load_session("ghost") is None

    def test_session_upsert_updates_context(self, store):
        session = make_session()
        store.save_session(session)
        session.context["new_key"] = "new_value"
        session.last_run_id = "run-9"
        store.save_session(session)  # upsert, not duplicate
        loaded = store.load_session("sess-1")
        assert loaded.context["new_key"] == "new_value"
        assert loaded.last_run_id == "run-9"


def persist_run(store, run: RunState, session: SessionState) -> None:
    """Simulate the real write sequence: run row first, then each step row."""
    store.save_session(session)
    store.save_run(run)
    for i, step in enumerate(run.steps):
        store.append_step(run.run_id, run.session_id, i, step)


class TestRunRoundTrip:
    def test_save_and_load_running_run(self, store):
        steps = [TaskStep(task="add 2 and 3"), make_action(1, "5")]
        run = make_run(steps=steps)
        persist_run(store, run, make_session())

        loaded = store.load_run("run-1")
        assert loaded.run_id == "run-1"
        assert loaded.session_id == "sess-1"
        assert loaded.task == "add 2 and 3"
        assert loaded.status is RunStatus.RUNNING
        assert loaded.viewed_step_count == 2
        assert loaded.token_usage.input_tokens == 10
        assert loaded.token_usage.output_tokens == 5
        assert loaded.timing.start_time == 2000.0
        assert loaded.error is None
        # The M3 trio survived together: steps + view + cursor.
        assert len(loaded.context_view.steps) == 2
        assert loaded.context_view.steps[0].payload["task"] == "add 2 and 3"

    def test_load_missing_run_returns_none(self, store):
        assert store.load_run("ghost") is None

    def test_run_upsert_reflects_status_transition(self, store):
        """The state-machine write pattern: same run_id, new status per transition."""
        store.save_session(make_session())
        run = make_run()
        store.save_run(run)
        run.status = RunStatus.PAUSED
        run.error = "awaiting approval"
        store.save_run(run)

        loaded = store.load_run("run-1")
        assert loaded.status is RunStatus.PAUSED
        assert loaded.error == "awaiting approval"

    def test_status_enum_round_trip_all_values(self, store):
        """Every enum value round-trips through the persisted form. Each status
        gets its OWN run: after the state-machine guard, writing a second
        status onto the same row would be an illegal transition."""
        store.save_session(make_session())
        for index, status in enumerate(RunStatus):
            run = make_run(run_id=f"run-enum-{index}")
            run.status = status
            store.save_run(run)
            assert store.load_run(f"run-enum-{index}").status is status

    def test_view_summary_and_condensation_survive(self, store):
        """M3 trio deep check: summary text + condensation record round-trip."""
        steps = [make_action(1, "obs1"), make_action(2, "obs2")]
        view = View(
            steps=steps,
            summary="earlier steps were arithmetic",
            summary_offset=1,
            condensation=Condensation(forgotten_step_indices={0}, summary="earlier steps were arithmetic", summary_offset=1),
        )
        run = RunState(
            run_id="run-2",
            session_id="sess-1",
            task="demo",
            status=RunStatus.RUNNING,
            steps_number=2,
            steps=steps,
            context_view=view,
            viewed_step_count=2,
            token_usage=None,
            timing=Timing(start_time=1.0),
            error=None,
        )
        store.save_run(run)
        loaded = store.load_run("run-2")
        assert loaded.context_view.summary == "earlier steps were arithmetic"
        assert loaded.context_view.summary_offset == 1
        assert loaded.context_view.condensation.forgotten_step_indices == {0}
        assert loaded.context_view.condensation.summary == "earlier steps were arithmetic"

    def test_list_runs_scoped_by_session_and_ordered(self, store):
        store.save_session(make_session())
        store.save_session(make_session("sess-2"))
        r1 = make_run(run_id="run-a", steps=[])
        r1.timing = Timing(start_time=100.0)
        r2 = make_run(run_id="run-b", session_id="sess-2", steps=[])
        r2.timing = Timing(start_time=200.0)
        store.save_run(r1)
        store.save_run(r2)

        all_runs = store.list()
        assert [r["run_id"] for r in all_runs] == ["run-b", "run-a"]  # newest first
        only_s1 = store.list(session_id="sess-1")
        assert [r["run_id"] for r in only_s1] == ["run-a"]


class TestStepStream:
    def test_steps_append_in_order_and_reload(self, store):
        store.save_session(make_session())
        run = make_run(steps=[])
        store.save_run(run)

        for i, step in enumerate([TaskStep(task="add 2 and 3"), make_action(1, "5")]):
            store.append_step("run-1", "sess-1", i, step)

        records = store.load_steps("run-1")
        assert len(records) == 2
        assert records[0].step_type == "TaskStep"
        assert records[0].payload["task"] == "add 2 and 3"
        assert records[1].step_type == "ActionStep"
        assert records[1].payload["observations"] == "5"
        assert records[1].payload["step_number"] == 1

    def test_step_payload_is_json_serializable(self, store):
        """A persisted step must survive an extra json round (audit/export path)."""
        store.save_session(make_session())
        store.save_run(make_run(steps=[]))
        store.append_step("run-1", "sess-1", 0, make_action(1, "obs"))
        records = store.load_steps("run-1")
        assert json.dumps(records[0].payload)  # must not raise

    def test_append_is_idempotent_per_index(self, store):
        """Re-writing the same index replaces instead of duplicating (crash retry)."""
        store.save_session(make_session())
        store.save_run(make_run(steps=[]))
        store.append_step("run-1", "sess-1", 0, TaskStep(task="v1"))
        store.append_step("run-1", "sess-1", 0, TaskStep(task="v2"))  # retry after crash
        records = store.load_steps("run-1")
        assert len(records) == 1
        assert records[0].payload["task"] == "v2"

    def test_action_step_error_round_trips(self, store):
        """The error text of a failed step is part of the resumable state."""
        from pyagent.core.errors import AgentToolExecutionError

        step = make_action(1, None)
        step.error = AgentToolExecutionError("Error executing tool 'boom': RuntimeError: kaboom")
        store.save_session(make_session())
        store.save_run(make_run(steps=[]))
        store.append_step("run-1", "sess-1", 0, step)
        records = store.load_steps("run-1")
        assert "kaboom" in records[0].payload["error"]


class TestToolExecutionStream:
    def test_tool_execution_round_trip_succeeded(self, store):
        store.save_session(make_session())
        store.save_run(make_run(steps=[]))
        store.save_tool_execution(make_tool_exec(), step_number=1)

        states = store.load_tool_executions("run-1")
        assert len(states) == 1
        assert states[0].call_id == "call-1"
        assert states[0].status is ToolExecutionStatus.SUCCEEDED
        assert states[0].result.output == 5
        assert states[0].result.duration == 0.1
        assert states[0].arguments == {"a": 2, "b": 3}

    def test_status_values_round_trip(self, store):
        store.save_session(make_session())
        store.save_run(make_run(steps=[]))
        for i, status in enumerate(ToolExecutionStatus):
            store.save_tool_execution(make_tool_exec(call_id=f"c{i}", status=status), step_number=i)
        states = {s.status for s in store.load_tool_executions("run-1")}
        assert states == set(ToolExecutionStatus)

    def test_resume_semantics_replay_guard(self, store):
        """THE M4 invariant (README): resume must not blindly repeat side-effecting
        operations. A SUCCEEDED call must be recognizable as already-done from
        the persisted state alone."""
        store.save_session(make_session())
        store.save_run(make_run(steps=[]))
        store.save_tool_execution(make_tool_exec(status=ToolExecutionStatus.SUCCEEDED), step_number=1)
        store.save_tool_execution(
            make_tool_exec(call_id="call-2", status=ToolExecutionStatus.EXECUTING), step_number=1
        )

        by_call = {s.call_id: s for s in store.load_tool_executions("run-1")}
        # Resume policy reads directly from persisted status:
        assert by_call["call-1"].status is ToolExecutionStatus.SUCCEEDED  # do NOT replay
        assert by_call["call-2"].status is ToolExecutionStatus.EXECUTING  # crash mid-flight: reconcile


class TestConvenienceApi:
    def test_put_get_list_match_dedicated_methods(self, store):
        session = make_session()
        run = make_run()
        store.put(session, run)
        assert store.get("run-1").run_id == "run-1"
        assert store.list()[0]["run_id"] == "run-1"


class TestFullScenario:
    def test_interrupted_run_reconstruction(self, store):
        """Simulate a crash mid-run, then reconstruct exactly what the next
        process would see — every layer consistent with the others."""
        store.save_session(make_session())
        steps = [TaskStep(task="add 2 and 3"), make_action(1, "5")]
        run = make_run(steps=steps)
        run.status = RunStatus.RUNNING
        run.steps_number = 2
        store.save_run(run)
        for i, step in enumerate(steps):
            store.append_step("run-1", "sess-1", i, step)
        store.save_tool_execution(make_tool_exec(), step_number=1)

        # ...process dies here. A new process opens a fresh connection:
        conn2 = sqlite3.connect(":memory:")  # real crash: different db; here
        # we simulate same-db reopen by re-reading through the same store.
        reconstructed = store.get("run-1")
        assert reconstructed.status is RunStatus.RUNNING
        assert reconstructed.steps_number == 2
        assert reconstructed.viewed_step_count == 2
        assert len(reconstructed.context_view.steps) == 2
        tool_calls = store.load_tool_executions("run-1")
        assert tool_calls[0].result.output == 5
        # RunState.steps aliases the view steps: one source of truth.
        assert reconstructed.steps is reconstructed.context_view.steps
        conn2.close()


class TestStateMachineGuard:
    """The write chokepoint enforces ALLOWED_TRANSITIONS (M4)."""

    def test_progress_checkpoints_are_same_status_upserts(self, store):
        """RUNNING -> RUNNING progress writes are legal (plain data updates)."""
        store.save_session(make_session())
        run = make_run()
        store.save_run(run)
        run.steps_number = 5  # progress update, same status
        store.save_run(run)
        assert store.get("run-1").steps_number == 5

    def test_legal_transition_matrix(self, store):
        """Every legal edge must pass — each edge on its OWN fresh run, since a
        transition consumes the row's state (no folding back mid-matrix)."""
        store.save_session(make_session())
        edge = 0
        for start, allowed_set in ALLOWED_TRANSITIONS.items():
            for target in allowed_set:
                run_id = f"run-edge-{edge}"
                edge += 1
                run = make_run(run_id=run_id)
                run.status = start
                store.save_run(run)
                run.status = target
                store.save_run(run)  # the legal edge itself must not raise
                assert store.get(run_id).status is target

    def test_terminal_statuses_have_no_outgoing_edges(self, store):
        from itertools import product

        store.save_session(make_session())
        for terminal in (RunStatus.SUCCESS, RunStatus.MAX_STEPS_ERROR, RunStatus.ERROR):
            for other in RunStatus:
                if other is terminal:
                    continue
                run = make_run(run_id=f"run-term-{terminal.value}-{other.value}")
                run.status = terminal
                store.save_run(run)
                run.status = other
                with pytest.raises(ValueError, match="Illegal run state transition"):
                    store.save_run(run)

    def test_running_rejects_jump_to_itself_via_transition_check(self, store):
        """Same-status write is legal, but a RUNNING run can never become a
        terminal status twice through different paths."""
        store.save_session(make_session())
        run = make_run()
        store.save_run(run)
        run.status = RunStatus.SUCCESS
        store.save_run(run)
        run.status = RunStatus.ERROR  # terminal -> terminal jump
        with pytest.raises(ValueError, match="Illegal"):
            store.save_run(run)
