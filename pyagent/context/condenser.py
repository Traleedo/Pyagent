from __future__ import annotations

import importlib.resources
import logging
from abc import ABC, abstractmethod
from collections.abc import Sequence
from enum import Enum

from ..core.errors import NoCondensationAvailableException
from ..memory.memory import MemoryStep
from ..model.models import BaseModel
from ..model.schema import ChatMessage, MessageRole
from ..utils import populate_template
from .base import Condensation, View, step_to_text
from .tokens import content_text, view_token_count

logger = logging.getLogger(__name__)


def _load_prompt(name: str) -> str:
    # Pin the encoding: locale fallback (GBK on Chinese Windows) chokes on UTF-8 content.
    return (
        importlib.resources.files("pyagent.context.prompts").joinpath(name).read_text(encoding="utf-8")
    )


def maybe_truncate(text: str, truncate_after: int | None = None) -> str:
    if truncate_after is None or len(text) <= truncate_after:
        return text
    return text[:truncate_after] + " …[truncated]"


class Reason(Enum):
    """Reasons for condensation."""

    REQUEST = "request"  # model/user asked for a condensation (event not wired yet)
    TOKENS = "tokens"
    EVENTS = "events"


class CondensationRequirement(Enum):
    """The type of condensation required by a rolling condenser."""

    HARD = "hard"
    """A condensation is required right now: the agent cannot proceed without it."""
    SOFT = "soft"
    """A condensation is desired but not strictly required."""


class CondenserBase(ABC):
    """Turns a View into a (possibly smaller) View.

    Contract: ``condense`` NEVER mutates the input view; it returns a new one
    (or the same object when nothing needs to change). All condensers are sync
    — the runtime is generator-based, not asyncio (yet).
    """

    @abstractmethod
    def condense(self, view: View, agent_llm: BaseModel | None = None) -> View:
        ...

    def handles_condensation_requests(self) -> bool:
        return False


class RollingCondenserBase(CondenserBase):
    """Base for condensers that decide *when* to condense, then delegate *how*.

    SOFT requirements may be skipped when no condensation is available; HARD
    ones fall back to ``hard_context_reset`` and raise if even that fails.
    """

    def hard_context_reset(
        self, view: View, agent_llm: BaseModel | None = None
    ) -> Condensation | None:
        return None

    @abstractmethod
    def condensation_requirement(
        self, view: View, agent_llm: BaseModel | None = None
    ) -> CondensationRequirement | None:
        ...

    @abstractmethod
    def get_condensation(self, view: View, agent_llm: BaseModel | None = None) -> Condensation:
        ...

    def condense(self, view: View, agent_llm: BaseModel | None = None) -> View:
        requirement = self.condensation_requirement(view, agent_llm=agent_llm)
        if requirement is None:
            return view
        try:
            condensation = self.get_condensation(view, agent_llm=agent_llm)
            return self.apply_condensation(view, condensation)
        except NoCondensationAvailableException as e:
            logger.debug(f"No condensation available: {e}")
            if requirement == CondensationRequirement.SOFT:
                return view
            hard_reset = self.hard_context_reset(view, agent_llm=agent_llm)
            if hard_reset is not None:
                return self.apply_condensation(view, hard_reset)
            raise

    @staticmethod
    def apply_condensation(view: View, condensation: Condensation) -> View:
        kept = [
            step
            for index, step in enumerate(view.steps)
            if index not in condensation.forgotten_step_indices
        ]
        summary_offset = (
            condensation.summary_offset if condensation.summary is not None and condensation.summary_offset is not None else 0
        )
        return View(
            steps=kept,
            summary=condensation.summary,
            summary_offset=summary_offset,
            condensation=condensation,
        )


class RecentStepsCondenser(CondenserBase):
    """Keep only the first ``keep_first`` and the last ``keep_last`` steps."""

    def __init__(self, keep_last: int, keep_first: int = 0):
        if keep_last <= 0:
            raise ValueError("keep_last must be positive")
        if keep_first < 0:
            raise ValueError("keep_first must be non-negative")
        self.keep_last = keep_last
        self.keep_first = keep_first

    def condense(self, view: View, agent_llm: BaseModel | None = None) -> View:
        if len(view) <= self.keep_last + self.keep_first:
            return view
        head = view.steps[: self.keep_first]
        tail = view.steps[-self.keep_last :]
        forgotten = set(range(self.keep_first, len(view) - self.keep_last))
        return View(
            steps=head + tail,
            summary=view.summary,
            summary_offset=view.summary_offset,
            condensation=Condensation(forgotten_step_indices=forgotten),
        )


class LLMSummarizingCondenser(RollingCondenserBase):
    """Condense by asking a (possibly cheaper) model to summarize forgotten steps.

    The previous summary (if any) is rolled into the new summarization so
    information survives repeated condensations.
    """

    def __init__(
        self,
        model: BaseModel,
        max_size: int = 240,
        max_tokens: int | None = None,
        keep_first: int = 1,
        minimum_progress: float = 0.1,
        hard_context_reset_max_retries: int = 5,
        hard_context_reset_context_scaling: float = 0.8,
    ):
        if max_size <= 0:
            raise ValueError("max_size must be positive")
        if keep_first < 0 or keep_first >= max_size:
            raise ValueError("keep_first must be non-negative and < max_size (room for recent steps)")
        if not 0.0 < minimum_progress < 1.0:
            raise ValueError("minimum_progress must be in (0, 1)")
        self.model = model
        self.max_size = max_size
        self.max_tokens = max_tokens
        self.keep_first = keep_first
        self.minimum_progress = minimum_progress
        self.hard_context_reset_max_retries = hard_context_reset_max_retries
        self.hard_context_reset_context_scaling = hard_context_reset_context_scaling

    def handles_condensation_requests(self) -> bool:
        return True

    def get_model(self) -> BaseModel:
        return self.model

    def _effective_max_tokens(self, agent_llm: BaseModel | None) -> int | None:
        limits = [
            limit
            for limit in (self.max_tokens, getattr(agent_llm, "effective_max_input_tokens", None))
            if limit is not None
        ]
        return min(limits) if limits else None

    def get_condensation_reasons(self, view: View, agent_llm: BaseModel | None = None) -> set[Reason]:
        reasons = set()
        max_tokens = self._effective_max_tokens(agent_llm)
        if max_tokens is not None and view_token_count(view) > max_tokens:
            logger.info(
                "Condenser token limit exceeded: total_tokens=%d max_tokens=%d steps=%d",
                view_token_count(view),
                max_tokens,
                len(view),
            )
            reasons.add(Reason.TOKENS)
        if len(view) > self.max_size:
            reasons.add(Reason.EVENTS)
        return reasons

    def condensation_requirement(
        self, view: View, agent_llm: BaseModel | None = None
    ) -> CondensationRequirement | None:
        reasons = self.get_condensation_reasons(view, agent_llm)
        if not reasons:
            return None
        # Token pressure is HARD: sending an oversized request can fail the
        # next model call outright. Event-count pressure is only a heuristic.
        if Reason.TOKENS in reasons or Reason.REQUEST in reasons:
            return CondensationRequirement.HARD
        if reasons.issubset({Reason.EVENTS}):
            return CondensationRequirement.SOFT
        return CondensationRequirement.HARD

    def get_condensation(self, view: View, agent_llm: BaseModel | None = None) -> Condensation:
        keep_first = self.keep_first
        keep_recent = max(self.max_size // 2 - keep_first, 1)
        forgotten_indices = list(range(keep_first, len(view) - keep_recent))
        if not forgotten_indices:
            raise NoCondensationAvailableException(
                f"View has only {len(view)} steps: nothing to forget between "
                f"keep_first={keep_first} and keep_recent={keep_recent}."
            )
        progress = len(forgotten_indices) / len(view)
        if progress < self.minimum_progress:
            raise NoCondensationAvailableException(
                f"Condensation would only drop {len(forgotten_indices)}/{len(view)} steps, "
                f"below minimum_progress={self.minimum_progress}."
            )
        forgotten_steps = [view.steps[i] for i in forgotten_indices]
        return self._generate_condensation(
            forgotten_indices=forgotten_indices,
            forgotten_steps=forgotten_steps,
            summary_offset=keep_first,
            prior_summary=view.summary,
        )

    def _build_summary_messages(self, event_strings: Sequence[str]) -> list[ChatMessage]:
        system_prompt = _load_prompt("summary_system.j2")
        step_template = _load_prompt("summary_step.j2")
        return [
            ChatMessage(role=MessageRole.SYSTEM, content=system_prompt),
            ChatMessage(
                role=MessageRole.USER,
                content=populate_template(step_template, {"events": list(event_strings)}),
            ),
        ]

    def _generate_condensation(
        self,
        forgotten_indices: list[int],
        forgotten_steps: Sequence[MemoryStep],
        summary_offset: int,
        prior_summary: str | None = None,
        max_event_str_length: int | None = None,
    ) -> Condensation:
        assert forgotten_steps, "No steps to condense."
        event_strings = [
            maybe_truncate(step_to_text(step), truncate_after=max_event_str_length)
            for step in forgotten_steps
        ]
        if prior_summary:
            event_strings.insert(0, f"Previous summary:\n{prior_summary}")

        messages = self._build_summary_messages(event_strings)
        try:
            response = self.model.generate(messages)
        except Exception as e:
            raise NoCondensationAvailableException(f"Summarization model call failed: {e}") from e

        summary = content_text(response.content).strip()
        if not summary:
            raise NoCondensationAvailableException("Summarization model returned no content.")

        return Condensation(
            forgotten_step_indices=set(forgotten_indices),
            summary=summary,
            summary_offset=summary_offset,
        )
