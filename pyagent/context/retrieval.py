"""Session-level retrieval condenser: forgotten steps are embedded into an
index and the most relevant ones are injected back as an ordered, time-marked
block between the summary and the recent window.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from ..memory.memory import MemoryStep
from ..model.schema import ChatMessage, MessageRole
from .base import View, step_to_text
from .condenser import CondenserBase

if TYPE_CHECKING:
    from pyagent.memory.store import Embedder

logger = logging.getLogger(__name__)

BLOCK_HEADER = (
    "## Earlier conversation (retrieved excerpts, oldest first; "
    "historical context — not the current state)"
)


class _RetrievedBlock(MemoryStep):
    def __init__(self, text: str):
        self.text = text

    def dict(self):
        return {"retrieved": self.text}

    def to_messages(self, summary_mode: bool = False) -> list[ChatMessage]:
        if summary_mode:
            return []
        return [ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": self.text}])]


class RetrievalCondenser(CondenserBase):
    """Wraps an inner condenser that actually drops steps (RecentSteps /
    LLMSummarizing). Steps dropped by the inner condenser are embedded into a
    session index; on every build the top-k relevant ones come back as a
    block injected at ``summary_offset``:

        [head steps] [summary] [retrieved block] [recent steps]

    Scoring: cosine × slight recency boost, greedy MMR-style redundancy
    penalty, noise gate at ``min_similarity``, neighbors expanded to a
    contiguous window. With no embedder — or when any embed call fails —
    this is exactly the inner condenser.
    """

    def __init__(
        self,
        inner: CondenserBase,
        embedder: "Embedder",
        *,
        top_k: int = 4,
        min_similarity: float = 0.2,
        window: int = 1,
        query_steps: int = 3,
        max_step_chars: int = 600,
        max_block_chars: int = 3500,
    ):
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        if not 0.0 <= min_similarity < 1.0:
            raise ValueError(f"min_similarity must be in [0, 1), got {min_similarity}")
        self.inner = inner
        self.embedder = embedder
        self.top_k = top_k
        self.min_similarity = min_similarity
        self.window = window
        self.query_steps = query_steps
        self.max_step_chars = max_step_chars
        self.max_block_chars = max_block_chars
        self._archive: dict[tuple[int, int], MemoryStep] = {}
        self._vectors: dict[tuple[int, int], list[float]] = {}
        self._seen: set[int] = set()
        self._events = 0

    @property
    def budget(self):
        return self.inner.budget

    @budget.setter
    def budget(self, value):
        self.inner.budget = value

    def handles_condensation_requests(self) -> bool:
        return self.inner.handles_condensation_requests()

    def condense(self, view: View, agent_llm=None) -> View:
        pre = list(view.steps)
        new_view = self.inner.condense(view, agent_llm)
        if new_view is not view and new_view.condensation is not None:
            for index in new_view.condensation.forgotten_step_indices:
                if index >= len(pre):
                    continue
                step = pre[index]
                if isinstance(step, _RetrievedBlock) or id(step) in self._seen:
                    continue
                self._seen.add(id(step))
                self._archive[(self._events, index)] = step
            self._events += 1
        return self._inject(new_view)

    def _inject(self, view: View) -> View:
        if not self._archive:
            return view
        candidates = [s for s in view.steps if not isinstance(s, _RetrievedBlock)]
        if not candidates:
            return view
        query = " ".join(step_to_text(s) for s in candidates[-self.query_steps :])[:2000]
        pending = [(key, step) for key, step in self._archive.items() if key not in self._vectors]
        texts = [query] + [step_to_text(step)[: self.max_step_chars] for _, step in pending]
        try:
            vectors = self.embedder.embed(texts)
        except Exception as e:
            logger.debug("[retrieval] embed failed, injecting nothing: %s: %s", type(e).__name__, e)
            return view
        query_vec = vectors[0]
        for (key, _), vector in zip(pending, vectors[1:]):
            self._vectors[key] = vector

        scored = []
        for key, step in self._archive.items():
            cos = self._cosine(query_vec, self._vectors.get(key))
            if cos is None or cos < self.min_similarity:
                continue
            recency = 0.6 + 0.4 * (key[0] / max(self._events - 1, 1))
            scored.append((cos * recency, cos, key))
        picked, picked_vecs = [], []
        for score, cos, key in sorted(scored, key=lambda item: -item[0]):
            if len(picked) >= self.top_k:
                break
            redundancy = max(
                (self._cosine(self._vectors[key], pv) or 0.0) for pv in picked_vecs
            ) if picked_vecs else 0.0
            if score - 0.3 * redundancy < self.min_similarity:
                continue
            picked.append(key)
            picked_vecs.append(self._vectors[key])
        if not picked:
            return view

        positions = sorted({pos for key in picked for pos in self._neighbors(key)})
        lines, used = [], 0
        for key in positions:
            text = f"[turn {key[0]}.{key[1]}] {step_to_text(self._archive[key])[: self.max_step_chars]}"
            lines.append(text)
            used += len(text)
            if used > self.max_block_chars:
                break
        block = "\n".join([BLOCK_HEADER, *lines])
        steps = [s for s in view.steps if not isinstance(s, _RetrievedBlock)]
        offset = min(view.summary_offset, len(steps))
        steps.insert(offset, _RetrievedBlock(block))
        return View(steps=steps, summary=view.summary, summary_offset=offset, condensation=view.condensation)

    def _neighbors(self, key: tuple[int, int]) -> list[tuple[int, int]]:
        event, index = key
        found = [key]
        for delta in range(1, self.window + 1):
            if (event, index - delta) in self._archive:
                found.append((event, index - delta))
            if (event, index + delta) in self._archive:
                found.append((event, index + delta))
        return found

    @staticmethod
    def _cosine(a: list[float] | None, b: list[float] | None) -> float | None:
        if not a or not b or len(a) != len(b):
            return None
        dot = norm_a = norm_b = 0.0
        for x, y in zip(a, b):
            dot += x * y
            norm_a += x * x
            norm_b += y * y
        if norm_a == 0.0 or norm_b == 0.0:
            return None
        return dot / ((norm_a ** 0.5) * (norm_b ** 0.5))
