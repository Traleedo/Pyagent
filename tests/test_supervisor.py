"""M8.2 acceptance tests: SupervisorWorker — budget, isolation, recovery, factory."""

import pytest

from pyagent.core.errors import ToolExecutionError
from pyagent.memory import MemoryStore
from pyagent.model.models import BaseModel
from pyagent.model.schema import ChatMessage, MessageRole
from pyagent.multi_agent import AgentRegistry, AgentTool
from pyagent.multi_agent.supervisor import (
    DispatchBudget,
    SupervisorWorker,
    build_supervisor_agent,
)
from pyagent.runtime.agents import ToolCallingAgent
from pyagent.tool import Tool


class FakeModel(BaseModel):
    def __init__(self, responses=None):
        super().__init__(model_id="fake-model")
        self.responses = list(responses or [])
        self.calls = 0

    def generate(self, messages, **kwargs):
        self.calls += 1
        if self.responses:
            return self.responses.pop(0)
        return ChatMessage(role=MessageRole.ASSISTANT, content="supervisor final answer")


class Calculator(Tool):
    name = "calculator"
    description = "Adds."
    inputs = {
        "a": {"type": "integer", "description": "a"},
        "b": {"type": "integer", "description": "b"},
    }
    output_type = "integer"

    def forward(self, a: int, b: int) -> int:
        return a + b


def tool_call_msg(worker_name, task, call_id="c1"):
    return ChatMessage(
        role=MessageRole.ASSISTANT,
        content=None,
        tool_calls=[{"id": call_id, "type": "function", "function": {"name": worker_name, "arguments": {"task": task}}}],
    )


class TestDispatchBudget:
    def test_exhaustion_and_reset(self):
        budget = DispatchBudget(limit=2)
        assert not budget.exhausted
        budget.consume(); budget.consume()
        assert budget.exhausted and budget.remaining == 0
        budget.reset()
        assert budget.remaining == 2

    def test_invalid_limit(self):
        with pytest.raises(ValueError):
            DispatchBudget(limit=0)


class TestSupervisorWorker:
    def _wired(self, responses, worker_responses, max_worker_calls=2):
        supervisor = build_supervisor_agent(FakeModel(responses), verbosity_level=-1)
        workers = AgentRegistry()
        worker = ToolCallingAgent(
            tools=[Calculator()],
            model=FakeModel(worker_responses),
            name="researcher",
            verbosity_level=-1,
        )
        workers.register(worker, description="does arithmetic research")
        sw = SupervisorWorker(supervisor, workers, max_worker_calls=max_worker_calls)
        return supervisor, worker, sw

    def test_delegation_and_aggregation(self):
        supervisor, worker, sw = self._wired(
            responses=[
                tool_call_msg("researcher", "compute 2+3"),
                ChatMessage(role=MessageRole.ASSISTANT, content="researcher reports: the sum is 5."),
            ],
            worker_responses=[
                tool_call_msg("calculator", {"a": 2, "b": 3}),
                ChatMessage(role=MessageRole.ASSISTANT, content="the sum is 5"),
            ],
        )
        output = sw.run(task="compute 2+3 via the worker")
        assert output == "researcher reports: the sum is 5."
        assert sw.worker_calls_used == 1
        # Worker tool registered into the supervisor's registry and prompt.
        assert "researcher" in supervisor.tools
        assert "researcher" in supervisor.system_prompt

    def test_budget_refuses_after_limit(self):
        supervisor, worker, sw = self._wired(
            responses=[
                tool_call_msg("researcher", "t1", call_id="c1"),
                tool_call_msg("researcher", "t2", call_id="c2"),
                tool_call_msg("researcher", "t3", call_id="c3"),  # beyond budget
                ChatMessage(role=MessageRole.ASSISTANT, content="wrapping up"),
            ],
            worker_responses=[
                ChatMessage(role=MessageRole.ASSISTANT, content="r1"),
                ChatMessage(role=MessageRole.ASSISTANT, content="r2"),
            ],
            max_worker_calls=2,
        )
        output = sw.run(task="loop me")
        assert output == "wrapping up"
        assert sw.worker_calls_used == 2  # third dispatch refused by budget
        # the refusal guidance was fed back into the supervisor context
        errors = [str(s.error) for s in supervisor.memory.steps if getattr(s, "error", None)]
        assert any("Dispatch budget exhausted" in e for e in errors)

    def test_worker_crash_is_feedback_not_supervisor_crash(self):
        supervisor, worker, sw = self._wired(
            responses=[
                tool_call_msg("researcher", "break"),
                ChatMessage(role=MessageRole.ASSISTANT, content="worker was down; final anyway"),
            ],
            worker_responses=[],  # worker model has no responses → it will still answer fallback... use dead model
        )
        worker.model = _DeadModel()
        output = sw.run(task="try the broken worker")
        assert "final anyway" in output  # supervisor survived the worker crash

    def test_requires_at_least_one_worker(self):
        supervisor = build_supervisor_agent(FakeModel(), verbosity_level=-1)
        with pytest.raises(ValueError, match="at least one"):
            SupervisorWorker(supervisor, AgentRegistry())

    def test_worker_isolation_own_memory(self, tmp_path):
        """Worker runs its own AgentMemory; supervisor and worker memories don't mix."""
        supervisor = build_supervisor_agent(FakeModel(), verbosity_level=-1)
        worker = ToolCallingAgent(
            tools=[Calculator()], model=FakeModel([ChatMessage(role=MessageRole.ASSISTANT, content="w")]),
            name="worker1", verbosity_level=-1,
        )
        workers = AgentRegistry(); workers.register(worker)
        SupervisorWorker(supervisor, workers)
        assert worker.memory is not supervisor.memory


class _DeadModel(BaseModel):
    def generate(self, messages, **kwargs):
        raise RuntimeError("worker model down")


class TestBuildSupervisorAgent:
    def test_custom_instructions_in_prompt(self):
        agent = build_supervisor_agent(FakeModel(), instructions="prefer parallel delegation.")
        assert "prefer parallel delegation." in agent.system_prompt

    def test_role_prompt_present(self):
        agent = build_supervisor_agent(FakeModel())
        assert "supervisor" in agent.system_prompt
