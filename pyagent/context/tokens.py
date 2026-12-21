from __future__ import annotations

from ..model.schema import ChatMessage
from .base import View, view_to_messages

#: Heuristic: ~4 characters per token for English/mixed text. Chinese runs
#: closer to ~1.5-2 chars/token, so this UNDER-estimates CJK-heavy contexts —
#: safe direction for a budget check (we condense slightly late).
#: Swap for tiktoken in M5 once exactness starts to matter.
CHARS_PER_TOKEN = 4
#: Fixed structural overhead per message (role, separators).
MESSAGE_OVERHEAD_TOKENS = 4


def estimate_tokens(text: str | None) -> int:
    """Estimate the token count of a text chunk."""
    if not text:
        return 0
    return (len(text) + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN


def content_text(content: str | list[dict] | None) -> str:
    """Flatten message content (string or text blocks) to plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "\n".join(block.get("text", "") for block in content if isinstance(block, dict))


def message_tokens(message: ChatMessage) -> int:
    return MESSAGE_OVERHEAD_TOKENS + estimate_tokens(content_text(message.content))


def count_messages_tokens(messages: list[ChatMessage]) -> int:
    """Estimated size of a request built from these messages."""
    return sum(message_tokens(message) for message in messages)


def view_token_count(view: View) -> int:
    """Estimated input size of the next request when sending this view."""
    return count_messages_tokens(view_to_messages(view))


#: OpenHands-compatible alias used by condenser call sites.
def get_total_token_count(view: View) -> int:
    return view_token_count(view)
