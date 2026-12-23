"""WorkspaceAgent: a ToolCallingAgent assembled by the workspace, with the two
fixes/choices the workbench needs — without touching pyagent/.

1. Generic system prompt (role + tools + operator instructions) instead of the
   coding-agent's workspace template.
2. ``_append_checkpoint_step`` override: the framework's run() writes
   ``memory.steps[0]`` as the first row of EVERY run; with multi-turn chat
   (``reset=False``) that duplicates the FIRST-EVER task step into the new
   run's event stream. Writing ``memory.steps[-1]`` is equivalent for every
   existing call site (the caller always appends the step right before) and
   fixes the multi-turn row.

Also keeps a quiet rich console: UI state comes from the event stream, not
from console rendering.
"""

from __future__ import annotations

import io
import re

from rich.console import Console

from pyagent.context import CondenserBase, ObservationTrimmer, TokenBudget
from pyagent.core.monitor import AgentLogger, LogLevel
from pyagent.model.models import BaseModel
from pyagent.runtime.agents import ToolCallingAgent
from pyagent.runtime.schema import PromptTemplates
from pyagent.state import CheckpointStore
from pyagent.tool import PermissionManager, Tool

_QUIET_CONSOLE = Console(file=io.StringIO(), quiet=True, force_terminal=False)

#: Replies that ANNOUNCE work instead of doing it end the run prematurely —
#: bounce them back through the standard error-feedback channel (same idea as
#: the coding agent's intent gate, kept generic for any workspace role).
_INTENT_PATTERN = re.compile(
    r"(我会|我将|接下来我|现在我会|现在让我|让我来|让我先|下一步我"
    r"|i\s*(will|am going to)|i'll|let me|next,? i\s*(will|'ll))",
    re.IGNORECASE,
)


def _final_answer_not_a_plan(final_answer, memory, agent) -> bool:
    text = final_answer if isinstance(final_answer, str) else str(final_answer)
    head = text.strip()[:160]
    if _INTENT_PATTERN.search(head):
        raise AssertionError(
            "This reply reads like a PLAN for next actions, not a final answer. "
            "Perform the actions with tool calls now, and only reply with a "
            "summary of what you ACTUALLY did once the work is done."
        )
    return True


SYSTEM_PROMPT_TEMPLATE = """You are {{ agent_name }}, an agent in the PyAgent Workspace.
{% if agent_description %}Role: {{ agent_description }}
{% endif %}
{% if custom_instructions %}Operator instructions (highest priority):
{{ custom_instructions }}

{% endif %}Available tools:
{%- for tool in tools.values() %}
- {{ tool.to_tool_calling_prompt() }}
{%- endfor %}
{%- if managed_agents %}

Team members you can delegate to (call them like tools, task must be self-contained):
{%- for worker in managed_agents.values() %}
- {{ worker.name }}: {{ worker.description or "no description" }}
{%- endfor %}
{%- endif %}

Working rules:
1. Solve the task with the tools you have; call a tool whenever action is needed.
2. NEVER reply with an empty message. End the run only with a substantive
   final answer that reports what you did and the result.
3. Do not announce future work ("I will now..."). Act, then summarize what you
   actually did.
"""


class WorkspaceAgent(ToolCallingAgent):
    """A workspace-configured agent instance (one per active chat session)."""

    def __init__(
        self,
        *,
        name: str,
        description: str = "",
        instructions: str = "",
        tools: list[Tool],
        model: BaseModel,
        permission_manager: PermissionManager | None = None,
        checkpoint_store: CheckpointStore | None = None,
        session_id: str | None = None,
        condenser: CondenserBase | None = None,
        observation_trimmer: ObservationTrimmer | None = None,
        token_budget: TokenBudget | None = None,
        max_steps: int = 40,
        tool_timeout: float = 60.0,
        managed_agents: list | None = None,
        strict_completion: bool = True,
    ) -> None:
        system_prompt = SYSTEM_PROMPT_TEMPLATE
        templates = PromptTemplates(
            system_prompt=system_prompt,
            planning={"initial_plan": "", "update_plan_pre_messages": "", "update_plan_post_messages": ""},
            managed_agent={"task": "", "report": ""},
            final_answer={
                "pre_messages": "",
                "post_messages": (
                    "The step budget is exhausted. Summarize the current state of "
                    "the task '{task}' and what remains."
                ),
            },
        )
        super().__init__(
            tools=tools,
            model=model,
            prompt_templates=templates,
            instructions=instructions or None,
            max_steps=max_steps,
            tool_timeout=tool_timeout,
            permission_manager=permission_manager,
            checkpoint_store=checkpoint_store,
            session_id=session_id,
            condenser=condenser,
            observation_trimmer=observation_trimmer,
            token_budget=token_budget,
            managed_agents=managed_agents,
            stream_outputs=True,  # the workbench UI is event-driven end to end
            verbosity_level=LogLevel.ERROR,
            logger=AgentLogger(level=LogLevel.ERROR, console=_QUIET_CONSOLE),
            final_answer_checks=[_final_answer_not_a_plan] if strict_completion else None,
            name=name,
            description=description or None,
        )

    def initialize_system_prompt(self) -> str:
        from pyagent.utils import populate_template

        return populate_template(self.prompt_templates["system_prompt"], variables={
            "agent_name": self.name,
            "agent_description": self.description or "",
            "custom_instructions": self.instructions or "",
            "tools": self.tools,
            "managed_agents": self.managed_agents,
        })

    def _append_checkpoint_step(self, step) -> None:
        """Multi-turn fix (see module docstring): persist the step that was
        JUST appended (steps[-1]), not the run-invariant steps[0]."""
        if self.checkpoint_store is None or self.current_run_id is None:
            return
        self.checkpoint_store.append_step(
            self.current_run_id, self.session_id, len(self.memory.steps) - 1, self.memory.steps[-1]
        )
