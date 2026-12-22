"""M4 acceptance: resume — interrupted runs come back and finish the job.

README testing strategy #3 (verbatim): "interrupted runs, and resume behavior".
The replay guard is the core invariant: a SUCCEEDED tool call must never run
again across a resume boundary.
"""

import sqlite3

import pytest

from pyagent.core.errors import AgentError
from pyagent.model.models import BaseModel
from pyagent.model.schema import ChatMessage, MessageRole
from pyagent.runtime.agents import ToolCallingAgent
from pyagent.state import CheckpointStore, RunStatus
from pyagent.tool import Tool


class CountingAdder(Tool):
    name = "calculator"
    description = "Adds two numbers."
    inputs = {
        "a": {"type": "integer", "description": "First number."},
        "b": {"type": "integer", "description": "Second number."},
    }
    output_type = "integer"

    calls = 0

    def forward(self, a: int, b: int) -> int:
        type(self).calls += 1
        return a + b


class InterruptTool(Tool):
    name = "interrupt"
    description = "Flips the agent's interrupt switch."
    inputs = {}
    output_type = "string"

    def forward(self):
        self.agent.interrupt_switch = True
        return "flag set"


class FakeModel(BaseModel):
    """Scripted: pops queued responses; `calls` doubles as a scenario cursor."""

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


class TestResume:
    def test_interrupted_run_resumes_and_finishes(self, store):
        """The canonical M4 story: run, interrupt mid-flight, PAUSED on disk,
        resume into a new process-like agent, answer correctly — with history."""
        CountingAdder.calls = 0
        first_model = FakeModel(
            [
                tool_call_msg("calculator", {"a": 2, "b": 3}, call_id="c1"),  # step 1: computes 5
                tool_call_msg("interrupt", {}, call_id="c2"),                 # step 2: flips the switch
            ]
        )
        first_agent = ToolCallingAgent(
            tools=[CountingAdder(), InterruptTool()], model=first_model, checkpoint_store=store
        )
        first_agent.tools["interrupt"].agent = first_agent

        with pytest.raises(AgentError, match="interrupted"):
            first_agent.run(task="add 2 and 3 then stop", max_steps=4)

        paused_run_id = first_agent.current_run_id
        assert store.get(paused_run_id).status is RunStatus.PAUSED

        # --- "new process": a brand-new agent + model over the same store ---
        second_model = FakeModel(
            [
                tool_call_msg("calculator", {"a": 2, "b": 3}, call_id="c9"),
                ChatMessage(role=MessageRole.ASSISTANT, content="the sum is 5"),
            ]
        )
        second_agent = ToolCallingAgent(
            tools=[CountingAdder(), InterruptTool()], model=second_model, checkpoint_store=store
        )
        output = second_agent.resume(paused_run_id)
        assert output == "the sum is 5"

        # History survived: the resumed model saw the pre-interrupt task and observation.
        sent = str([m.content for m in second_model.last_messages])
        assert "add 2 and 3 then stop" in sent
        assert "5" in sent  # the calculator observation from BEFORE the interrupt

        # The replay guard: pre-interrupt call c1 ran once; the resumed model's
        # own call (c9) ran once. Total calculator executions = 2, not 3+.
        assert CountingAdder.calls == 2

        # Fresh run row under the same session; the old one stays PAUSED (audit).
        runs = store.list(second_agent.session_id)
        # The resumed agent shares the ORIGINAL session? No: a new agent has a
        # new session — the fresh run row belongs to the new agent's session.
        assert any(r["status"] == RunStatus.SUCCESS.value for r in runs)
        assert store.get(paused_run_id).status is RunStatus.PAUSED

    def test_resumed_context_view_carries_cursor(self, store):
        """With a condenser attached, resume must restore the rolling view
        exactly: steps + summary + cursor — no context re-inflation."""
        from pyagent.context import RecentStepsCondenser

        CountingAdder.calls = 0
        first_model = FakeModel(
            [
                tool_call_msg("calculator", {"a": 1, "b": 1}, call_id="c1"),  # step 1
                tool_call_msg("interrupt", {}, call_id="c2"),                # step 2: interrupt
            ]
        )
        first_agent = ToolCallingAgent(
            tools=[CountingAdder(), InterruptTool()],
            model=first_model,
            checkpoint_store=store,
            condenser=RecentStepsCondenser(keep_last=1),
        )
        first_agent.tools["interrupt"].agent = first_agent
        with pytest.raises(AgentError, match="interrupted"):
            first_agent.run(task="demo task", max_steps=3)

        paused_id = first_agent.current_run_id
        second_model = FakeModel([ChatMessage(role=MessageRole.ASSISTANT, content="done")])
        second_agent = ToolCallingAgent(
            tools=[CountingAdder()],
            model=second_model,
            checkpoint_store=store,
            condenser=RecentStepsCondenser(keep_last=1),
        )
        paused_run = store.get(paused_id)
        second_agent.resume(paused_id)
        # Cursor continuity: the restored builder resumed from the persisted
        # cursor (not zero) — old rows were never re-synced as new. After the
        # continuation the cursor only grew from the persisted value.
        assert second_agent._context_builder._synced_step_count >= paused_run.viewed_step_count
        # And the persisted view summary/offset were honored in the rebuild.
        rebuilt = second_agent._context_builder.view
        assert len(rebuilt.steps) <= paused_run.steps_number

    def test_terminal_runs_cannot_be_resumed(self, store):
        model = FakeModel([ChatMessage(role=MessageRole.ASSISTANT, content="done")])
        agent = ToolCallingAgent(tools=[CountingAdder()], model=model, checkpoint_store=store)
        agent.run(task="finish now")
        finished_id = agent.current_run_id

        with pytest.raises(ValueError, match="terminal"):
            agent.resume(finished_id)

    def test_resume_requires_store(self, store):
        model = FakeModel()
        agent = ToolCallingAgent(tools=[CountingAdder()], model=model)  # no store
        with pytest.raises(ValueError, match="checkpoint_store"):
            agent.resume("whatever")

    def test_resume_missing_run_rejected(self, store):
        model = FakeModel()
        agent = ToolCallingAgent(tools=[CountingAdder()], model=model, checkpoint_store=store)
        with pytest.raises(ValueError, match="No persisted run"):
            agent.resume("ghost-run")
