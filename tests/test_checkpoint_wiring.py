"""M4 integration: the agent loop's six checkpoint points, wired end to end.

Each test runs a real (fake-model) agent with a CheckpointStore attached and
asserts on what actually landed in the database — the durable truth.
"""

import sqlite3

import pytest

from pyagent.core.errors import AgentError
from pyagent.core.monitor import TokenUsage
from pyagent.model.models import BaseModel
from pyagent.model.schema import ChatMessage, MessageRole
from pyagent.runtime.agents import ToolCallingAgent
from pyagent.state import (
    CheckpointStore,
    RunStatus,
    ToolExecutionStatus,
)
from pyagent.tool import Tool


class Adder(Tool):
    name = "calculator"
    description = "Adds two numbers."
    inputs = {
        "a": {"type": "integer", "description": "First number."},
        "b": {"type": "integer", "description": "Second number."},
    }
    output_type = "integer"

    def forward(self, a: int, b: int) -> int:
        return a + b


class InterruptTool(Tool):
    name = "interrupt"
    description = "Flips the agent's interrupt switch."
    inputs = {}
    output_type = "string"

    def forward(self):
        self.agent.interrupt_switch = True
        return "flag set"


class FailingModel(BaseModel):
    def __init__(self):
        super().__init__(model_id="failing")
        self.calls = 0

    def generate(self, messages, **kwargs):
        self.calls += 1
        raise RuntimeError("provider down")


class FakeModel(BaseModel):
    def __init__(self, responses=None):
        super().__init__(model_id="fake-model")
        self.responses = list(responses or [])
        self.calls = 0
        self.last_messages = None

    def generate(self, messages, **kwargs):
        self.calls += 1
        self.last_messages = messages
        if self.responses:
            return self.responses.pop(0)
        return ChatMessage(role=MessageRole.ASSISTANT, content="fallback final answer")


def tool_call_msg(name, arguments, call_id="call_1"):
    return ChatMessage(
        role=MessageRole.ASSISTANT,
        content=None,
        tool_calls=[{"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}],
    )


@pytest.fixture()
def store():
    conn = sqlite3.connect(":memory:")
    s = CheckpointStore(conn)
    s.set_up()
    yield s
    s.close()


class TestHappyPathCheckpoints:
    def test_all_six_points_persist_a_complete_run(self, store):
        model = FakeModel(
            [
                tool_call_msg("calculator", {"a": 2, "b": 3}),
                ChatMessage(role=MessageRole.ASSISTANT, content="The result is 5"),
            ]
        )
        agent = ToolCallingAgent(tools=[Adder()], model=model, checkpoint_store=store)
        agent.run(task="add 2 and 3")

        run_row = store.list()[0]
        run_id = run_row["run_id"]
        assert run_row["status"] == RunStatus.SUCCESS.value  # point ⑤
        assert run_row["error"] is None

        # Point ②: the event stream holds every memory row.
        steps = store.load_steps(run_id)
        assert len(steps) == 3  # TaskStep + tool ActionStep + final-answer ActionStep
        assert steps[0].step_type == "TaskStep"
        assert steps[1].step_type == "ActionStep"
        assert steps[1].payload["observations"] == "5"

        # Point ③: the tool call landed with its result.
        execs = store.load_tool_executions(run_id)
        assert len(execs) == 1
        assert execs[0].tool_name == "calculator"
        assert execs[0].status is ToolExecutionStatus.SUCCEEDED
        assert execs[0].result.output == 5

        # Point ⑥: session row with context + last_run_id pointer.
        session = store.load_session(agent.session_id)
        assert session is not None
        assert session.last_run_id == run_id
        assert session.metadata["agent_name"] == "ToolCallingAgent"
        assert "calculator" in session.metadata["tools"]

    def test_run_row_cursor_tracks_event_stream(self, store):
        model = FakeModel(
            [
                tool_call_msg("calculator", {"a": 1, "b": 1}, call_id="c1"),
                tool_call_msg("calculator", {"a": 2, "b": 2}, call_id="c2"),
                ChatMessage(role=MessageRole.ASSISTANT, content="done"),
            ]
        )
        agent = ToolCallingAgent(tools=[Adder()], model=model, checkpoint_store=store)
        agent.run(task="add twice")

        run = store.get(agent.current_run_id)
        assert run.status is RunStatus.SUCCESS
        assert run.steps_number == len(store.load_steps(agent.current_run_id)) == 4
        # Without a condenser the view is full history and the cursor == rows.
        assert run.viewed_step_count == 4

    def test_denied_call_persisted_with_denied_status(self, store):
        from pyagent.tool import PermissionManager

        model = FakeModel(
            [
                tool_call_msg("calculator", {"a": 1, "b": 1}),
                ChatMessage(role=MessageRole.ASSISTANT, content="understood"),
            ]
        )
        permissions = PermissionManager()
        permissions.deny("calculator")
        agent = ToolCallingAgent(
            tools=[Adder()], model=model, permission_manager=permissions, checkpoint_store=store
        )
        agent.run(task="denied")

        execs = store.load_tool_executions(agent.current_run_id)
        assert execs[0].status is ToolExecutionStatus.DENIED
        assert execs[0].result is not None and execs[0].result.denied is True


class TestTerminalStatuses:
    def test_interrupt_persists_paused(self, store):
        model = FakeModel([tool_call_msg("interrupt", {})])
        tool = InterruptTool()
        agent = ToolCallingAgent(tools=[tool], model=model, checkpoint_store=store)
        tool.agent = agent

        with pytest.raises(AgentError, match="interrupted"):
            agent.run(task="stop early")

        run = store.get(agent.current_run_id)  # point ④
        assert run.status is RunStatus.PAUSED
        assert run.error == "interrupted"
        assert run.steps_number == 2  # TaskStep + the interrupt ActionStep

    def test_generation_error_persists_error(self, store):
        agent = ToolCallingAgent(tools=[Adder()], model=FailingModel(), checkpoint_store=store)
        with pytest.raises(Exception):
            agent.run(task="boom")

        run = store.get(agent.current_run_id)  # point ⑤ failure exit
        assert run.status is RunStatus.ERROR
        assert "provider down" in run.error

    def test_max_steps_persists_max_steps_error(self, store):
        model = FakeModel([tool_call_msg("calculator", {"a": 1, "b": 1})] * 2)
        agent = ToolCallingAgent(tools=[Adder()], model=model, max_steps=2, checkpoint_store=store)
        agent.run(task="never finish")

        run = store.get(agent.current_run_id)
        assert run.status is RunStatus.MAX_STEPS_ERROR  # matches RunResult semantics


class TestSessionContinuity:
    def test_second_run_shares_session_and_updates_last_run(self, store):
        model = FakeModel(
            [
                ChatMessage(role=MessageRole.ASSISTANT, content="first answer"),
                ChatMessage(role=MessageRole.ASSISTANT, content="second answer"),
            ]
        )
        agent = ToolCallingAgent(tools=[Adder()], model=model, checkpoint_store=store)
        agent.run(task="task one")
        first_run = agent.current_run_id
        agent.run(task="task two", reset=False)

        # One session, two runs; the pointer moved to the newer one.
        assert len(store.list()) == 2
        session = store.load_session(agent.session_id)
        assert session.last_run_id == agent.current_run_id
        assert session.last_run_id != first_run

    def test_no_checkpoint_store_keeps_legacy_behavior(self, store):
        """checkpoint_store=None must be exactly the pre-M4 path (no ids set)."""
        model = FakeModel([ChatMessage(role=MessageRole.ASSISTANT, content="done")])
        agent = ToolCallingAgent(tools=[Adder()], model=model)
        assert agent.run(task="no store") == "done"
        assert agent.current_run_id is None
        assert len(store.list()) == 0


class TestParallelCallsWithCheckpoint:
    def test_multi_call_message_checkpoints_from_worker_threads(self, store):
        """Regression (real-model run): ONE message with MULTIPLE tool calls
        executes on ThreadPoolExecutor workers — the checkpoint writes happen
        off the main thread. With a check_same_thread=False connection this
        must survive; the run finishes and every call lands in the table."""
        import sqlite3

        from pyagent.state import CheckpointStore

        conn = sqlite3.connect(":memory:", check_same_thread=False)
        thread_safe_store = CheckpointStore(conn)
        thread_safe_store.set_up()
        try:
            msg = ChatMessage(
                role=MessageRole.ASSISTANT,
                content=None,
                tool_calls=[
                    {"id": "p1", "type": "function", "function": {"name": "calculator", "arguments": {"a": 1, "b": 2}}},
                    {"id": "p2", "type": "function", "function": {"name": "calculator", "arguments": {"a": 10, "b": 20}}},
                ],
            )
            model = FakeModel([msg, ChatMessage(role=MessageRole.ASSISTANT, content="3 and 30")])
            agent = ToolCallingAgent(tools=[Adder()], model=model, checkpoint_store=thread_safe_store)
            assert agent.run(task="parallel adds") == "3 and 30"

            execs = {e.call_id: e for e in thread_safe_store.load_tool_executions(agent.current_run_id)}
            assert execs["p1"].result.output == 3
            assert execs["p2"].result.output == 30
            assert all(e.status is ToolExecutionStatus.SUCCEEDED for e in execs.values())
        finally:
            thread_safe_store.close()
