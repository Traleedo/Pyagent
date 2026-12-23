from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from ..core.errors import AgentDefinitionError
from ..runtime.agents import MultiStepAgent
from ..tool import Tool

logger = logging.getLogger(__name__)


@dataclass
class RegisteredAgent:
    """One worker's registration record."""

    name: str
    agent: MultiStepAgent
    description: str
    expected_output: str | None = None


class AgentRegistry:
    """Name-keyed worker registry. One registry per supervisor."""

    def __init__(self) -> None:
        self._agents: dict[str, RegisteredAgent] = {}

    def register(
        self,
        agent: MultiStepAgent,
        description: str = "",
        expected_output: str | None = None,
    ) -> RegisteredAgent:
        if not isinstance(agent, MultiStepAgent):
            raise AgentDefinitionError(
                f"Worker must be a MultiStepAgent, got {type(agent).__name__}."
            )
        name = agent.name
        if not name:
            raise AgentDefinitionError(
                "Worker agent must have an explicit name (pass name= to the agent) — "
                "agent_name is only the class name and is not unique."
            )
        if name in self._agents:
            raise AgentDefinitionError(f'Worker name "{name}" is already registered.')
        registered = RegisteredAgent(
            name=name,
            agent=agent,
            description=description,
            expected_output=expected_output,
        )
        self._agents[name] = registered
        return registered

    def get(self, name: str) -> RegisteredAgent:
        if name not in self._agents:
            raise AgentDefinitionError(
                f'Worker "{name}" is not registered. Known: {self.names()}'
            )
        return self._agents[name]

    def get_agent(self, name: str) -> MultiStepAgent:
        return self.get(name).agent

    def names(self) -> list[str]:
        return list(self._agents)

    def as_tools(self) -> list[Tool]:
        """Wrap every registered worker as one supervisor-callable Tool."""
        return [
            AgentTool(
                agent=registered.agent,
                description=registered.description
                or f"Delegates a subtask to worker agent '{registered.name}'.",
                expected_output=registered.expected_output,
            )
            for registered in self._agents.values()
        ]


class AgentTool(Tool):
    inputs = {
        "task": {
            "type": "string",
            "description": "Complete, self-contained description of the subtask for this worker.",
        },
        "additional_args": {
            "type": "object",
            "description": "Optional extra data passed to the worker (files, prior results).",
            "optional": True,
        },
    }
    output_type = "string"

    def __init__(
        self,
        agent: MultiStepAgent,
        description: str = "",
        expected_output: str | None = None,
        max_steps: int | None = None,
    ):
        super().__init__()
        self.worker = agent
        self.name = agent.name
        self.description = description or f"Delegates a subtask to worker agent '{agent.name}'."
        self.expected_output = expected_output
        self.max_steps = max_steps

    def forward(self, task: str, additional_args: dict | None = None) -> str:
        result = self.worker.run(
            task=task,
            additional_args=additional_args,
            max_steps=self.max_steps,
            return_full_result=True,
        )
        output = result.output
        return output if isinstance(output, str) else str(output)
