"""Token budget for model requests (M3).

A budget answers one question: *how much room is left for history?*
It never drops content itself — shrinking is the condenser's job. The budget
only (a) measures, (b) reports headroom, and (c) is consulted by rolling
condensers as a HARD pressure signal (Reason.TOKENS).

Counting is pluggable: the default is the chars/4 estimator from ``tokens.py``;
M5 can swap in tiktoken without touching call sites.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, TYPE_CHECKING

from .tokens import count_messages_tokens

if TYPE_CHECKING:
    from ..model.schema import ChatMessage

#: Tokens reserved for the model's reply (and any provider-side overhead)
#: so a budget-passing request can still finish its turn.
DEFAULT_OUTPUT_RESERVE_TOKENS = 1024


@dataclass
class TokenBudget:
    """Input-side token budget for one model request.

    Attributes:
        input_limit: Hard ceiling on *input* tokens per request. ``None``
            disables budget enforcement (measure-only mode).
        output_reserve: Tokens subtracted from ``input_limit`` and kept for
            the model's reply, so ``effective_input_limit`` is what history
            may actually occupy.
        counter: Maps a message list to an estimated token count.
    """

    input_limit: int | None = None
    output_reserve: int = DEFAULT_OUTPUT_RESERVE_TOKENS
    counter: Callable[[list["ChatMessage"]], int] = field(default=count_messages_tokens)

    def __post_init__(self) -> None:
        if self.input_limit is not None and self.input_limit <= 0:
            raise ValueError(f"input_limit must be positive, got {self.input_limit}")
        if self.output_reserve < 0:
            raise ValueError(f"output_reserve must be non-negative, got {self.output_reserve}")
        if self.input_limit is not None and self.output_reserve >= self.input_limit:
            raise ValueError(
                f"output_reserve ({self.output_reserve}) leaves no room for input "
                f"under input_limit ({self.input_limit})"
            )

    def effective_input_limit(self) -> int | None:
        """Maximum tokens the *history* part of a request may occupy."""
        if self.input_limit is None:
            return None
        return max(self.input_limit - self.output_reserve, 1)

    def used(self, messages: list["ChatMessage"]) -> int:
        return self.counter(messages)

    def headroom(self, messages: list["ChatMessage"]) -> int | None:
        """Tokens still available for history. ``None`` = unlimited."""
        limit = self.effective_input_limit()
        if limit is None:
            return None
        return limit - self.used(messages)

    def exceeds(self, messages: list["ChatMessage"]) -> bool:
        """True when these messages no longer fit the budget."""
        limit = self.effective_input_limit()
        if limit is None:
            return False
        return self.used(messages) > limit
