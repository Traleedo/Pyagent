"""LLM-backed summarization of forgotten steps (M3).

Separated from the condensers on purpose: a condenser decides *when* and
*what* to forget; a summarizer decides *how* forgotten content is compacted.
The summarizer is reusable by any future condensation strategy (M7 memory
digests, M6 workflow checkpoints) and is independently testable.
"""

from __future__ import annotations

import importlib.resources
import logging
from collections.abc import Sequence

from ..core.errors import NoCondensationAvailableException
from ..memory.memory import MemoryStep
from ..model.models import BaseModel
from ..model.schema import ChatMessage, MessageRole
from ..utils import populate_template
from .base import step_to_text
from .tokens import content_text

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


class LLMSummarizer:
    """Compacts a sequence of forgotten steps (plus any prior summary) into
    one summary string, using a — possibly cheaper — model.

    Raises :class:`NoCondensationAvailableException` when the model call fails
    or returns nothing usable, so rolling condensers can treat summarization
    as "best effort" (SOFT) or fall back to a hard reset.
    """

    def __init__(self, model: BaseModel):
        self.model = model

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

    def summarize(
        self,
        steps: Sequence[MemoryStep],
        prior_summary: str | None = None,
        max_event_str_length: int | None = None,
    ) -> str:
        """Summarize ``steps`` into compact text.

        Args:
            steps: The forgotten steps to compact.
            prior_summary: A previous summary to roll forward (information
                must survive repeated condensations).
            max_event_str_length: Per-step character cap inside the prompt.
        """
        assert steps, "No steps to summarize."
        event_strings = [
            maybe_truncate(step_to_text(step), truncate_after=max_event_str_length)
            for step in steps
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
        return summary
