from __future__ import annotations

import math
import re

from ..model.schema import ChatMessage
from .base import View, view_to_messages

#: Heuristic: ~4 characters per token for English/mixed text. Chinese runs
#: closer to ~1.5-2 chars/token, so this UNDER-estimates CJK-heavy contexts —
#: safe direction for a budget check (we condense slightly late).
#: Swap for tiktoken in M5 once exactness starts to matter.
CHARS_PER_TOKEN = 4
#: Fixed structural overhead per message (role, separators).
MESSAGE_OVERHEAD_TOKENS = 4

#: CJK ideographs/kana/hangul/fullwidth forms — ~1.5 characters per token
#: (versus 4 for Latin text), so a chars/4 estimate sells them 2.5x short.
_CJK_RUN = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef]")
CJK_CHARS_PER_TOKEN = 1.5


def estimate_tokens(text: str | None) -> int:
    """Estimate the token count of a text chunk."""
    if not text:
        return 0
    return (len(text) + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN


def estimate_tokens_cjk_aware(text: str | None) -> int:
    """Like :func:`estimate_tokens`, but counts CJK runs at their real density.

    For a hard "does this request still fit the context window" decision the
    plain chars/4 estimate is NOT a safe under-estimate: a Chinese-heavy view
    can be 2.5x bigger than it reports and still get sent."""
    if not text:
        return 0
    cjk = len(_CJK_RUN.findall(text))
    other = len(text) - cjk
    return (other + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN + math.ceil(cjk / CJK_CHARS_PER_TOKEN)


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
