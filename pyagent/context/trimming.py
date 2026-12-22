"""Oversized tool-output handling (M3): trimming and masking.

Two complementary strategies, both non-mutating (memory is the database —
the view is where shrinkage is allowed to happen):

* :class:`ObservationTrimmer` — a single huge observation is *cut*:
  keep the head and the tail (stack traces and logs put the important
  part at both ends), drop the middle. Bounded per-observation size.
* :class:`MaskingCondenser` — old observations are *replaced* by a
  placeholder once they age out of the recent window. Step structure
  (tool calls, errors, final answers) is preserved; only verbosity dies.

Trimming bounds per-item size; masking/summarizing bound total size.
Use them together: trim at ingestion-pressure, mask/summarize for history.
"""

from __future__ import annotations

import logging
from dataclasses import replace

from ..memory.memory import ActionStep, MemoryStep
from ..model.schema import ChatMessage, MessageRole
from .base import View
from .condenser import CondenserBase
from .tokens import content_text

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
