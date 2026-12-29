"""Oversized tool-output handling (M3): trimming and masking.

Two complementary strategies, both non-mutating (memory is the database —
the view is where shrinkage is allowed to happen):

* :class:`ObservationTrimmer` — a single huge observation is *cut*:
  keep the head and the tail (stack traces and logs put the important
  part at both ends), drop the middle. Bounded per-observation size.
* :class:`MaskingCondenser` — old observations are *replaced* by a
  placeholder once they age out of the recent window. Step structure
  (tool calls, errors, final answers) is preserved; only verbosity dies.
* :class:`TokenAwareMaskingCondenser` — the same placeholder, but aging is
  driven by a token budget: nothing is masked while the request still fits,
  then the oldest observations go first.

Trimming bounds per-item size; masking/summarizing bound total size.
Use them together: trim at ingestion-pressure, mask/summarize for history.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import replace

from ..memory.memory import ActionStep, MemoryStep
from ..model.schema import ChatMessage, MessageRole
from .base import View
from .condenser import CondenserBase
from .tokens import MESSAGE_OVERHEAD_TOKENS, content_text, estimate_tokens_cjk_aware

logger = logging.getLogger(__name__)

#: Defaults sized for typical log/stack-trace outputs (~1k tokens each).
DEFAULT_MAX_OBSERVATION_CHARS = 4000
DEFAULT_KEEP_HEAD_CHARS = 1500
DEFAULT_KEEP_TAIL_CHARS = 1500

OMISSION_MARKER = "[... {} characters omitted ...]"
MASK_MARKER = "[observation omitted"


def trim_middle(text: str, max_chars: int, keep_head: int, keep_tail: int) -> str:
    """Cut ``text`` down to ``max_chars`` keeping head and tail, dropping the middle."""
    omitted = len(text) - keep_head - keep_tail
    return f"{text[:keep_head]}\n{OMISSION_MARKER.format(omitted)}\n{text[-keep_tail:]}"


class ObservationTrimmer:
    """Caps each observation's rendered size with a head+tail cut.

    Works at two levels:
    * ``trim_view`` — returns a new View with copies of oversized
      ActionSteps (originals untouched: non-mutating contract).
    * ``trim_messages`` — post-hoc truncation of TOOL_RESPONSE messages,
      usable on any message list, independent of Views/steps.
    """

    def __init__(
        self,
        max_chars: int = DEFAULT_MAX_OBSERVATION_CHARS,
        keep_head: int = DEFAULT_KEEP_HEAD_CHARS,
        keep_tail: int = DEFAULT_KEEP_TAIL_CHARS,
    ):
        if max_chars <= 0:
            raise ValueError(f"max_chars must be positive, got {max_chars}")
        if keep_head < 0 or keep_tail < 0:
            raise ValueError("keep_head and keep_tail must be non-negative")
        if keep_head + keep_tail >= max_chars:
            raise ValueError(
                f"keep_head ({keep_head}) + keep_tail ({keep_tail}) must leave room "
                f"under max_chars ({max_chars}) for an omission marker"
            )
        self.max_chars = max_chars
        self.keep_head = keep_head
        self.keep_tail = keep_tail

    def trim_text(self, text: str | None) -> str | None:
        """Pass through short/None text; trim oversized text head+tail."""
        if text is None or len(text) <= self.max_chars:
            return text
        return trim_middle(text, self.max_chars, self.keep_head, self.keep_tail)

    def trim_view(self, view: View) -> View:
        """Return a new View whose oversized observations are trimmed.

        Never mutates the input view or its steps (they are shared with
        ``AgentMemory``, the database).
        """
        new_steps = []
        for step in view.steps:
            if isinstance(step, ActionStep) and step.observations:
                trimmed = self.trim_text(step.observations)
                if trimmed != step.observations:
                    step = replace(step, observations=trimmed)
            new_steps.append(step)
        return View(
            steps=new_steps,
            summary=view.summary,
            summary_offset=view.summary_offset,
            condensation=view.condensation,
        )

    def trim_messages(self, messages: list[ChatMessage]) -> list[ChatMessage]:
        """Truncate oversized TOOL_RESPONSE message contents in place-free fashion.

        Returns a new list; messages of other roles (and short tool responses)
        are passed through unchanged.
        """
        trimmed_messages = []
        for message in messages:
            if message.role != MessageRole.TOOL_RESPONSE:
                trimmed_messages.append(message)
                continue
            text = content_text(message.content)
            trimmed = self.trim_text(text)
            if trimmed == text:
                trimmed_messages.append(message)
                continue
            trimmed_messages.append(
                ChatMessage(
                    role=message.role,
                    content=[{"type": "text", "text": trimmed}],
                )
            )
        return trimmed_messages


class MaskingCondenser(CondenserBase):
    """No-LLM condenser: observations older than the recent window become placeholders.

    Steps themselves are kept (structure preserved: tool calls, errors, final
    answers stay visible); only their bulky observation text is masked. This
    makes it the cheap complement to :class:`LLMSummarizingCondenser` — use it
    when you want bounded context without paying a summarization call.

    Idempotent: already-masked observations are never re-masked, so repeated
    ``condense`` calls on the rolling view are stable.
    """

    def __init__(self, keep_recent: int = 2):
        if keep_recent <= 0:
            raise ValueError(f"keep_recent must be positive, got {keep_recent}")
        self.keep_recent = keep_recent

    def condense(self, view: View, agent_llm=None) -> View:
        # Indices of steps that actually carry an observation worth masking.
        observable = [
            index
            for index, step in enumerate(view.steps)
            if isinstance(step, ActionStep)
            and step.observations
            and not step.observations.startswith(MASK_MARKER)
        ]
        # All but the most recent `keep_recent` observations get masked.
        to_mask = set(observable[: -self.keep_recent]) if len(observable) > self.keep_recent else set()

        if not to_mask:
            return view

        masked_count = 0
        new_steps: list[MemoryStep] = []
        for index, step in enumerate(view.steps):
            if index in to_mask:
                placeholder = (
                    f"{MASK_MARKER}: step {getattr(step, 'step_number', index)} "
                    f"produced {len(step.observations)} characters]"
                )
                new_steps.append(replace(step, observations=placeholder))
                masked_count += 1
            else:
                new_steps.append(step)

        logger.debug("MaskingCondenser masked %d observations (keep_recent=%d)", masked_count, self.keep_recent)
        return View(
            steps=new_steps,
            summary=view.summary,
            summary_offset=view.summary_offset,
            condensation=view.condensation,
        )


class TokenAwareMaskingCondenser(CondenserBase):
    """Masks the OLDEST observations first — and only once the view outgrows a token budget.

    :class:`MaskingCondenser` keeps a fixed recent window, which for a coding
    agent means a file read four steps ago is gone: the model re-reads the same
    files in circles and never holds enough state to finish the job. This
    variant keeps the WHOLE history visible until the estimated request size
    crosses ``max_tokens`` (or the attached :class:`TokenBudget`), then masks
    aged observations oldest-first until it fits again — bounded, but never
    smaller than the budget allows. The ``keep_recent`` newest observations
    are never masked, so the current step's evidence always survives.

    Idempotent like its sibling: already-masked observations are skipped.
    """

    def __init__(
        self,
        max_tokens: int | None = None,
        keep_recent: int = 4,
        trimmer: ObservationTrimmer | None = None,
        counter: Callable[[str | None], int] = estimate_tokens_cjk_aware,
    ):
        if max_tokens is not None and max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {max_tokens}")
        if keep_recent <= 0:
            raise ValueError(f"keep_recent must be positive, got {keep_recent}")
        self.max_tokens = max_tokens
        self.keep_recent = keep_recent
        # Size each observation the way the model will actually see it (after
        # the builder's trimming), or the budget is spent on text never sent.
        self.trimmer = trimmer
        self.counter = counter

    def _limit(self) -> int | None:
        if self.max_tokens is not None:
            return self.max_tokens
        if self.budget is not None:
            return self.budget.effective_input_limit()
        return None

    def _step_tokens(self, step: MemoryStep) -> int:
        if self.trimmer is not None:
            step = self.trimmer.trim_view(View(steps=[step])).steps[0]
        return sum(MESSAGE_OVERHEAD_TOKENS + self.counter(content_text(m.content)) for m in step.to_messages())

    def condense(self, view: View, agent_llm=None) -> View:
        limit = self._limit()
        if limit is None:
            return view

        # Measure once: masking a step only swaps its own contribution, so the
        # running total never needs a re-render of the whole view.
        sizes = [self._step_tokens(step) for step in view.steps]
        total = sum(sizes)
        if view.summary:
            total += MESSAGE_OVERHEAD_TOKENS + self.counter(view.summary)
        if total <= limit:
            return view

        observable = [
            index
            for index, step in enumerate(view.steps)
            if isinstance(step, ActionStep)
            and step.observations
            and not step.observations.startswith(MASK_MARKER)
        ]
        candidates = observable[: -self.keep_recent] if len(observable) > self.keep_recent else []
        if not candidates:
            return view

        new_steps = list(view.steps)
        masked = 0
        for index in candidates:  # oldest first
            step = new_steps[index]
            placeholder = (
                f"{MASK_MARKER}: step {getattr(step, 'step_number', index)} "
                f"produced {len(step.observations)} characters]"
            )
            new_steps[index] = replace(step, observations=placeholder)
            total -= sizes[index] - self._step_tokens(new_steps[index])
            masked += 1
            if total <= limit:
                break

        logger.debug(
            "TokenAwareMaskingCondenser masked %d/%d aged observations (limit=%d est=%d)",
            masked, len(candidates), limit, total,
        )
        return View(
            steps=new_steps,
            summary=view.summary,
            summary_offset=view.summary_offset,
            condensation=view.condensation,
        )
