"""OpenAI-compatible embeddings client.

Sits next to :class:`~pyagent.model.models.OpenAIModel` but deliberately does
NOT subclass ``ApiModel``: that base is shaped around chat completions
(messages, tools, streaming). An embeddings client only needs the same three
plumbing pieces — client creation, rate limiting, retrying — so it borrows
those directly (``create_client`` pattern, ``Retrying``/``RateLimiter``,
``is_transient_provider_error``) and stays a ~50-line thin wrapper.

Errors propagate to the caller: the memory store decides how to degrade
(write still succeeds with NULL embedding; search falls back to keywords),
so this class reports failures honestly instead of swallowing them.
"""

from __future__ import annotations

import logging
from typing import Any

from ..utils import RateLimiter, Retrying
from .models import (
    RETRY_EXPONENTIAL_BASE,
    RETRY_JITTER,
    RETRY_MAX_ATTEMPTS,
    RETRY_WAIT,
    is_transient_provider_error,
    retry_wait_for,
)

logger = logging.getLogger(__name__)


class OpenAIEmbedder:
    """Thin wrapper over ``client.embeddings.create()`` for any
    OpenAI-compatible endpoint (SiliconFlow, Zhipu, Ollama, OpenAI, …).

    Args:
        model_id: Embedding model name, e.g. ``"text-embedding-3-small"``.
        api_base: Provider base URL (``None`` = the SDK default).
        api_key: Provider API key (``None`` = the SDK default resolution).
        requests_per_minute: Optional client-side rate limit.
        retry: Retry transient provider errors (429 / connection / timeout / 5xx).
        client: Pre-built OpenAI client (test injection), mirrors ``ApiModel``.
    """

    def __init__(
        self,
        model_id: str,
        api_base: str | None = None,
        api_key: str | None = None,
        requests_per_minute: float | None = None,
        retry: bool = True,
        client: Any | None = None,
    ):
        self.model_id = model_id
        self.client = client or self.create_client(api_base=api_base, api_key=api_key)
        self.rate_limiter = RateLimiter(requests_per_minute)
        self.retryer = Retrying(
            max_attempts=RETRY_MAX_ATTEMPTS if retry else 1,
            wait_seconds=RETRY_WAIT,
            exponential_base=RETRY_EXPONENTIAL_BASE,
            jitter=RETRY_JITTER,
            retry_predicate=is_transient_provider_error,
            wait_for=retry_wait_for,
            reraise=True,
            before_sleep_logger=(logger, logging.INFO),
            after_logger=(logger, logging.INFO),
        )

    @staticmethod
    def create_client(api_base: str | None = None, api_key: str | None = None):
        try:
            import openai
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError(
                "Please install 'openai' extra to use OpenAIEmbedder: `pip install 'pyagent[openai]'`"
            ) from e
        kwargs: dict[str, Any] = {}
        if api_base is not None:
            kwargs["base_url"] = api_base
        if api_key is not None:
            kwargs["api_key"] = api_key
        return openai.OpenAI(**kwargs)

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed ``texts`` and return one vector per input, in input order.

        One API call per invocation (batching is the caller's choice). The
        response rows are sorted by their ``index`` field before unpacking:
        the API is specified to preserve order, but sorting makes the
        contract explicit instead of trusting every compatible provider.
        """
        if not texts:
            return []
        self.rate_limiter.throttle()
        response = self.retryer(self.client.embeddings.create, model=self.model_id, input=texts)
        data = sorted(getattr(response, "data", []), key=lambda row: getattr(row, "index", 0))
        if len(data) != len(texts):
            raise ValueError(f"Embeddings API returned {len(data)} vectors for {len(texts)} inputs.")
        return [list(row.embedding) for row in data]
