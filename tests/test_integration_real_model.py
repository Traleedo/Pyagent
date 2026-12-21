"""M2.5 integration tests against a REAL OpenAI-compatible endpoint.

Skipped unless PYAGENT_API_KEY is set — README testing strategy #4:
"Integration tests: real provider adapters and selected tools, guarded by
environment configuration."

Defaults to DeepSeek; any OpenAI-compatible endpoint works via
PYAGENT_API_BASE / PYAGENT_MODEL_ID.
"""

import os

import pytest

from pyagent.model.models import OpenAIModel
from pyagent.runtime.agents import ToolCallingAgent
from pyagent.tool import PermissionManager, Tool

pytestmark = pytest.mark.skipif(
    not os.environ.get("PYAGENT_API_KEY"),
    reason="set PYAGENT_API_KEY (and optionally PYAGENT_API_BASE / PYAGENT_MODEL_ID) to run real-model tests",
)


class Calculator(Tool):
    name = "calculator"
    description = "Adds two integers. Use this for any arithmetic the task requires."
    inputs = {
        "a": {"type": "integer", "description": "First number."},
        "b": {"type": "integer", "description": "Second number."},
    }
    output_type = "integer"

    def forward(self, a: int, b: int) -> int:
        return a + b


def real_model() -> OpenAIModel:
    return OpenAIModel(
        model_id=os.environ.get("PYAGENT_MODEL_ID", "deepseek-chat"),
        api_base=os.environ.get("PYAGENT_API_BASE", "https://api.deepseek.com"),
        api_key=os.environ.get("PYAGENT_API_KEY"),
    )


class TestRealModelIntegration:
    def test_plain_answer(self):
        agent = ToolCallingAgent(tools=[Calculator()], model=real_model(), max_steps=4)
        output = agent.run(task="用一句话回答：法国的首都是哪里？")
        assert isinstance(output, str)
        assert "巴黎" in output

    def test_tool_roundtrip(self):
        agent = ToolCallingAgent(tools=[Calculator()], model=real_model(), max_steps=6)
        output = agent.run(task="请务必先调用 calculator 工具计算 2 + 3，再用一句话报告结果。")
        assert isinstance(output, str)
        assert "5" in output
        # If the model took the tool path, every observation must carry the
        # correct result.
        observations = [s.observations for s in agent.memory.steps if getattr(s, "observations", None)]
        assert observations, "model did not call the tool at all"
        assert all("5" in obs for obs in observations)

    def test_denial_is_fed_back_and_run_completes(self):
        permissions = PermissionManager()
        permissions.deny("calculator")
        agent = ToolCallingAgent(
            tools=[Calculator()],
            model=real_model(),
            permission_manager=permissions,
            max_steps=6,
        )
        output = agent.run(task="请务必先调用 calculator 工具计算 2 + 3，再报告结果。")
        assert isinstance(output, str) and output  # the run survived the denial loop
        errors = [s.error for s in agent.memory.steps if getattr(s, "error", None)]
        assert errors and "Permission denied" in str(errors[0])
