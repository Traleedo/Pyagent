"""M2.5 smoke: real model + tool runtime, end to end (no mocks).

Requires an OpenAI-compatible endpoint. Defaults to DeepSeek:

    export PYAGENT_API_KEY=sk-...        # Git Bash
    set PYAGENT_API_KEY=sk-...           # PowerShell（或 setx 设置一次永久生效）
    python examples/hello_tool.py

Optional overrides: PYAGENT_API_BASE, PYAGENT_MODEL_ID.
"""

import os

from pyagent.model.models import OpenAIModel
from pyagent.runtime.agents import ToolCallingAgent
from pyagent.tool import PermissionManager, Tool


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


def main() -> None:
    api_key = os.environ.get("PYAGENT_API_KEY")
    if not api_key:
        raise SystemExit("Set PYAGENT_API_KEY first, e.g.: export PYAGENT_API_KEY=sk-...")

    model = OpenAIModel(
        model_id=os.environ.get("PYAGENT_MODEL_ID", "deepseek-chat"),
        api_base=os.environ.get("PYAGENT_API_BASE", "https://api.deepseek.com"),
        api_key=api_key,
    )

    print("=== Round 1: normal tool roundtrip ===")
    agent = ToolCallingAgent(tools=[Calculator()], model=model, max_steps=6)
    output = agent.run(task="请务必先调用 calculator 工具计算 2 + 3，再用一句话报告结果。")
    print(f"\n>>> final answer: {output}\n")

    print("=== Round 2: permission denial fed back to the model ===")
    permissions = PermissionManager()
    permissions.deny("calculator")
    agent = ToolCallingAgent(
        tools=[Calculator()], model=model, permission_manager=permissions, max_steps=6
    )
    output = agent.run(task="请务必先调用 calculator 工具计算 2 + 3，再用一句话报告结果。")
    print(f"\n>>> final answer: {output}")


if __name__ == "__main__":
    main()
