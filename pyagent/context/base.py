from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..memory.memory import (
    ActionStep,
    FinalAnswerStep,
    MemoryStep,
    PlanningStep,
    TaskStep,
)
from ..model.schema import ChatMessage, MessageRole

if TYPE_CHECKING:
    pass


SUMMARY_HEADER = "Summary of earlier steps:"


@dataclass
class View:
    """The model-facing projection of the agent's memory.

    The full step history always lives in ``AgentMemory`` ("context is a view,
    not the database"); a View is what actually gets rendered into model
    messages, possibly condensed by a condenser.
    """

    steps: list[MemoryStep] = field(default_factory=list)
    summary: str | None = None
    summary_offset: int = 0
    # Last applied condensation decision, kept for observability and tests.
    condensation: "Condensation | None" = None

    def __len__(self) -> int:
        return len(self.steps)


@dataclass
class Condensation:
    """Record of one condensation decision.

    ``forgotten_step_indices`` are positions in the view AT CONDENSATION TIME
    (steps carry no ids; positions are stable because steps only append).
    """

    forgotten_step_indices: set[int]
    summary: str | None = None
    summary_offset: int | None = None


def view_to_messages(view: View, summary_mode: bool = False) -> list[ChatMessage]:
    """Render a View into model messages, inserting the summary at its offset."""
    messages: list[ChatMessage] = []
    summary_message = (
        ChatMessage(
            role=MessageRole.SYSTEM,
            content=[{"type": "text", "text": f"{SUMMARY_HEADER}\n{view.summary}"}],
        )
        if view.summary
        else None
    )
    for index, step in enumerate(view.steps):
        if summary_message is not None and index == view.summary_offset:
            messages.append(summary_message)
        messages.extend(step.to_messages(summary_mode=summary_mode))
    if summary_message is not None and view.summary_offset >= len(view.steps):
        messages.append(summary_message)
    return messages


def step_to_text(step: MemoryStep) -> str:
    """Compact textual rendering of a step, used inside summarization prompts."""
    if isinstance(step, TaskStep):
        return f"Task: {step.task}"
    if isinstance(step, PlanningStep):
        return f"Plan: {step.plan}"
    if isinstance(step, FinalAnswerStep):
        return f"Final answer: {step.output}"
    if isinstance(step, ActionStep):
        parts = [f"Step {step.step_number}:"]
        if step.tool_calls:
            parts.append("actions=" + str([tc.dict() for tc in step.tool_calls]))
        if step.observations:
            parts.append(f"observations={step.observations}")
        if step.error is not None:
            parts.append(f"error={step.error}")
        if step.model_output is not None:
            parts.append(f"model_output={str(step.model_output)[:200]}")
        return " ".join(parts)
    return str(step)
