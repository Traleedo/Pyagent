"""Supervisor-worker orchestration (M8.2).

The supervisor is a PLAIN ToolCallingAgent — no custom loop. Workers are
exposed to it as tools (M8.1 AgentTool), so delegation, error feedback and
Plan B termination all reuse the M1/M2 machinery:

- decomposition → the supervisor reasons and calls a worker tool with a
  self-contained subtask;
- aggregation    → its final (no-tool-call) reply, as always in Plan B;
- termination    → the dispatch budget: after ``max_worker_calls`` worker
  dispatches the budgeted tool refuses with explicit guidance ("summarize
  and finish now"), which is the autogen termination-condition lesson in
  its minimal form.

Note on cost (Anthropic multi-agent postmortem): every worker dispatch runs
a full agent loop — token consumption multiplies. The budget is therefore
also a cost guardrail, not just a termination guard.
"""

from __future__ import annotations

import logging

from ..core.errors import ToolExecutionError
from ..model.models import BaseModel
from ..runtime.agents import ToolCallingAgent
from ..runtime.schema import PromptTemplates
from .registry import AgentRegistry, AgentTool

logger = logging.getLogger(__name__)

SUPERVISOR_SYSTEM_PROMPT = """You are the supervisor of a team of worker agents.

Workers (each one is a tool below) run their own complete loops and return
their final answers:
{%- for tool in tools.values() %}
- {{ tool.name }}: {{ tool.description }}
{%- endfor %}

Your job:

1. Decompose the task into subtasks that match the workers' descriptions.
2. Delegate ONE subtask per worker-tool call. The task you pass must be
   completely self-contained — the worker sees NOTHING except what you write.
3. Read each worker's answer before deciding the next step. If a worker fails,
   either retry with a clearer task or continue with what you have.
4. Do not do the workers' specialist work yourself unless it is trivial.
5. When every subtask is done, reply with a final summary that merges the
   workers' results (no tool call). Never invent results a worker did not
   report.
{%- if custom_instructions %}

Operator instructions:
{{custom_instructions}}
{%- endif %}
"""


class DispatchBudget:
    """Hard cap on worker dispatches (termination + cost guardrail)."""

    def __init__(self, limit: int):
        if limit <= 0:
            raise ValueError("Dispatch budget limit must be positive.")
        self.limit = limit
        self.used = 0

    @property
    def exhausted(self) -> bool:
        return self.used >= self.limit

    @property
    def remaining(self) -> int:
        return max(self.limit - self.used, 0)

    def consume(self) -> None:
        self.used += 1

    def reset(self) -> None:
        self.used = 0


class _BudgetedAgentTool(AgentTool):
    """AgentTool that consumes dispatch budget; refuses when exhausted.

    The refusal is raised from ``forward`` so the M1 error loop wraps it and
    the supervisor receives the guidance text — pushing it to finalize instead
    of dispatching forever.
    """

    def __init__(self, budget: DispatchBudget, **kwargs):
        super().__init__(**kwargs)
        self.budget = budget

    def forward(self, task: str, additional_args: dict | None = None) -> str:
        if self.budget.exhausted:
            raise ToolExecutionError(
                f"Dispatch budget exhausted ({self.budget.limit} worker calls used). "
                "Do NOT call any more workers: summarize the findings gathered so "
                "far and reply with the final answer now."
            )
        self.budget.consume()
        return super().forward(task, additional_args)


class SupervisorWorker:
    """Wires a supervisor agent to a worker registry with a dispatch budget."""

    def __init__(
        self,
        supervisor: ToolCallingAgent,
        workers: AgentRegistry,
        *,
        max_worker_calls: int = 8,
        default_worker_max_steps: int | None = None,
    ):
        if not workers.names():
            raise ValueError("SupervisorWorker needs at least one registered worker.")
        self.workers = workers
        self.budget = DispatchBudget(max_worker_calls)
        self.supervisor = supervisor

        # Wire the (budgeted) worker tools into the supervisor's registry.
        for registered in workers._agents.values():  # noqa: SLF001 — same-package wiring
            budgeted = _BudgetedAgentTool(
                budget=self.budget,
                agent=registered.agent,
                description=registered.description
                or f"Delegates a subtask to worker '{registered.name}'.",
                expected_output=registered.expected_output,
                max_steps=default_worker_max_steps,
            )
            self.supervisor.tool_registry.register(budgeted)
        self.supervisor.tools = self.supervisor.tool_registry.tools

    # ------------------------------------------------------------------

    @property
    def worker_calls_used(self) -> int:
        return self.budget.used

    def run(self, task: str, **kwargs) -> str:
        """One supervised run: decompose → delegate (≤ max_worker_calls) → aggregate."""
        self.budget.reset()
        result = self.supervisor.run(task, **kwargs)
        output = result if isinstance(result, str) else str(result)
        logger.info(
            "Supervised run finished: worker_calls=%d/%d", self.budget.used, self.budget.limit
        )
        return output


def build_supervisor_agent(
    model: BaseModel,
    *,
    instructions: str | None = None,
    max_steps: int = 24,
    verbosity_level: int = 1,
) -> ToolCallingAgent:
    """Convenience factory: a coordinator agent with the supervisor role prompt.

    Worker tools are registered LATER by SupervisorWorker (they are unknown at
    construction time) — the system prompt is re-rendered at every run start,
    so the worker list appears in the prompt the model actually sees.
    """
    from pyagent.runtime.schema import PromptTemplates

    templates = PromptTemplates(
        system_prompt=SUPERVISOR_SYSTEM_PROMPT,
        planning={"initial_plan": "", "update_plan_pre_messages": "", "update_plan_post_messages": ""},
        managed_agent={"task": "", "report": ""},
        final_answer={"pre_messages": "", "post_messages": ""},
    )
    return ToolCallingAgent(
        tools=[],  # SupervisorWorker registers the worker tools right after
        model=model,
        prompt_templates=templates,
        instructions=instructions,  # rendered via the custom_instructions block
        max_steps=max_steps,
        verbosity_level=verbosity_level,
    )
