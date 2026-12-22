"""ContextBuilder (M3): the single composition point for model-facing context.

Pipeline (in order):

1. **sync** — pull newly appended memory steps into the rolling view and let
   the condenser shrink it when thresholds trip (incremental: steps already
   condensed are never re-processed);
2. **trim** — cap per-observation size (:class:`ObservationTrimmer`);
3. **render** — system prompt + (summary at offset) + view steps → messages;
4. **check** — measure the result against the :class:`TokenBudget` and warn
   when it still does not fit (the budget never silently drops content;
   shrinking is the condenser's responsibility).

The builder owns the rolling view state; the agent delegates to it. The
full history always stays in ``AgentMemory`` — "context is a view, not the
database".
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from .base import View, view_to_messages
from .budget import TokenBudget
from .condenser import CondenserBase
from .trimming import ObservationTrimmer

if TYPE_CHECKING:
    from ..memory.memory import AgentMemory
    from ..model.schema import ChatMessage

logger = logging.getLogger(__name__)


class ContextBuilder:
    """Composes system prompt + condensed/trimmed history under a token budget."""

    def __init__(
        self,
        condenser: CondenserBase | None = None,
        trimmer: ObservationTrimmer | None = None,
        budget: TokenBudget | None = None,
        model=None,
    ):
        self.condenser = condenser
        self.trimmer = trimmer
        self.budget = budget
        # The agent's model, passed to the condenser so it can honor the
        # model's own input-window limit (effective_max_input_tokens).
        self.model = model
        self._view = View()
        self._synced_step_count = 0

    @property
    def view(self) -> View:
        """The current (possibly condensed) rolling view, for observability."""
        return self._view

    def reset(self) -> None:
        """Drop all view state (new run). Memory is reset separately by the agent."""
        self._view = View()
        self._synced_step_count = 0

    def sync(self, memory: "AgentMemory") -> View:
        """Incrementally sync memory steps into the view, then condense.

        Only *newly appended* steps enter the view; a condenser that shrank
        the view earlier is asked to shrink it again (its thresholds decide
        whether anything more happens). Without a condenser the view simply
        accumulates the full history.
        """
        new_steps = memory.steps[self._synced_step_count :]
        self._synced_step_count = len(memory.steps)
        self._view.steps.extend(new_steps)
        if self.condenser is not None:
            self._view = self.condenser.condense(self._view, agent_llm=self.model)
        return self._view

    def build(self, memory: "AgentMemory", summary_mode: bool = False) -> "list[ChatMessage]":
        """Build the model-facing message list for the next request."""
        view = self.sync(memory)
        if self.trimmer is not None:
            view = self.trimmer.trim_view(view)

        messages: list[ChatMessage] = memory.system_prompt.to_messages(summary_mode=summary_mode)
        messages.extend(view_to_messages(view, summary_mode=summary_mode))

        if self.budget is not None and self.budget.exceeds(messages):
            logger.warning(
                "Context exceeds token budget after condensation: used=%d effective_limit=%d "
                "(request will still be sent; consider a smaller keep window or summarizer)",
                self.budget.used(messages),
                self.budget.effective_input_limit(),
            )
        return messages

    def headroom(self, messages: "list[ChatMessage]") -> int | None:
        """Tokens still available under the budget (``None`` = unlimited)."""
        if self.budget is None:
            return None
        return self.budget.headroom(messages)
