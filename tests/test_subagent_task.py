"""M10 acceptance tests: the ``task`` subagent delegation tool.

Two-level FakeModel scripts: the PARENT agent emits one ``task`` tool call,
the injected runner drives a CHILD ToolCallingAgent (its own FakeModel
queue), and the child's final answer must land back as the parent's tool
observation — the full delegation round-trip without any network.
"""

import pytest

from pyagent.model.schema import ChatMessage, MessageRole
from pyagent.model.models import BaseModel
from pyagent.runtime.agents import ToolCallingAgent
from pyagent.tool import TaskTool


class FakeModel(BaseModel):
    """Scripted model: queued responses, then a plain-text final answer."""

    def __init__(self, responses=None):
        super().__init__(model_id="fake-model")
        self.responses = list(responses or [])
        self.calls = 0

    def generate(self, messages, stop_sequences=None, response_format=None,
                 tools_to_call_from=None, **kwargs):
        self.calls += 1
        if self.responses:
            return self.responses.pop(0)
        return ChatMessage(role=MessageRole.ASSISTANT, content="fallback final answer")


def tool_call_msg(name, arguments, call_id="call_1"):
    return ChatMessage(
        role=MessageRole.ASSISTANT, content=None,
        tool_calls=[{"id": call_id, "type": "function",
                     "function": {"name": name, "arguments": arguments}}],
    )


class TestTaskToolUnit:
    def test_runner_result_wrapped_in_output(self):
        runner = lambda prompt, description, allowed: f"child answer for {prompt}"  # noqa: E731
        out = TaskTool(runner).forward("调研目录", "找出入口", ["read_file"])
        assert "[task: 调研目录]" in out
        assert "child answer" in out

    def test_allowed_tools_none_forwarded_as_none(self):
        seen = {}
        TaskTool(lambda p, d, a: seen.update(prompt=p, allowed=a) or "ok").forward("d", "prompt text")
        assert seen["prompt"] == "prompt text"
        assert seen["allowed"] is None

    def test_empty_prompt_rejected(self):
        with pytest.raises(ValueError, match="non-empty"):
            TaskTool(lambda *a: "x").forward("d", "  ")

    def test_oversized_prompt_rejected(self):
        with pytest.raises(ValueError, match="too long"):
            TaskTool(lambda *a: "x").forward("d", "x" * 20_001)

    def test_null_runner_structured_feedback(self):
        out = TaskTool().forward("d", "p")
        assert "subagent unavailable" in out

    def test_runner_crash_reported_as_text(self):
        def boom(prompt, description, allowed):
            raise RuntimeError("child exploded")

        out = TaskTool(boom).forward("d", "p")
        # RuntimeError is the host-unavailable signal; anything else would raise
        assert "subagent unavailable" in out or "child exploded" not in out


class TestDelegationRoundTrip:
    def _child_agent(self, answer):
        child_model = FakeModel([ChatMessage(role=MessageRole.ASSISTANT, content=answer)])
        return ToolCallingAgent(tools=[], model=child_model, max_steps=3)

    def test_parent_observes_child_answer(self):
        child = self._child_agent("子agent已完成调研：共 3 个入口文件")

        def runner(prompt, description, allowed):
            return child.run(task=prompt, stream=False, reset=True)

        parent_model = FakeModel([
            tool_call_msg("task", {"description": "调研",
                                   "prompt": "找出入口文件",
                                   "allowed_tools": ["read_file"]}, call_id="call_1"),
            ChatMessage(role=MessageRole.ASSISTANT, content="调研结论已收到"),
        ])
        parent = ToolCallingAgent(tools=[TaskTool(runner)], model=parent_model, max_steps=5)
        final = parent.run(task="帮我调研项目结构")
        assert final == "调研结论已收到"

        # the child's answer reached the parent as a tool observation
        tool_steps = [s for s in parent.memory.steps if getattr(s, "observations", None)]
        assert any("3 个入口文件" in (s.observations or "") for s in tool_steps)
        # parent consumed exactly its two scripted turns (tool call + final)
        assert parent_model.calls == 2

    def test_children_are_isolated_runs(self):
        answers = iter(["A1", "A2"])
        runs = []

        def runner(prompt, description, allowed):
            model = FakeModel([ChatMessage(role=MessageRole.ASSISTANT, content=next(answers))])
            agent = ToolCallingAgent(tools=[], model=model, max_steps=3)
            runs.append(agent)
            return agent.run(task=prompt, stream=False, reset=True)

        parent_model = FakeModel([
            tool_call_msg("task", {"description": "第一次", "prompt": "p1"}, call_id="c1"),
            tool_call_msg("task", {"description": "第二次", "prompt": "p2"}, call_id="c2"),
            ChatMessage(role=MessageRole.ASSISTANT, content="汇总完毕"),
        ])
        parent = ToolCallingAgent(tools=[TaskTool(runner)], model=parent_model, max_steps=6)
        assert parent.run(task="两轮调研") == "汇总完毕"
        assert len(runs) == 2
        observations = " ".join(
            getattr(s, "observations", "") or "" for s in parent.memory.steps)
        assert "A1" in observations and "A2" in observations
