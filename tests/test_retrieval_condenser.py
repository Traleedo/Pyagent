"""RetrievalCondenser tests: forgotten steps come back as an ordered block."""

import pytest

from pyagent.context import ContextBuilder, RecentStepsCondenser
from pyagent.context.base import step_to_text
from pyagent.context.retrieval import BLOCK_HEADER, RetrievalCondenser
from pyagent.context.trimming import MaskingCondenser
from pyagent.core.monitor import Timing
from pyagent.memory.memory import ActionStep, AgentMemory, TaskStep

V_DB = [1.0, 0.0, 0.0, 0.0]
V_DEPLOY = [0.0, 1.0, 0.0, 0.0]
V_OTHER = [0.0, 0.0, 0.0, 1.0]


class FakeEmbedder:
    """Scripted exact vectors over substring-topic vectors; texts matching no
    topic land on an orthogonal 'other' direction. ``fail`` simulates outage."""

    def __init__(self, exact: dict[str, list[float]] | None = None):
        self.topics = {"迁移": V_DB, "migration": V_DB, "部署": V_DEPLOY, "deploy": V_DEPLOY}
        self.exact = dict(exact or {})
        self.fail = False
        self.calls: list[list[str]] = []

    def embed(self, texts):
        if self.fail:
            raise RuntimeError("embedder down")
        self.calls.append(list(texts))
        out = []
        for text in texts:
            if text in self.exact:
                out.append(list(self.exact[text]))
                continue
            vector = [0.0, 0.0, 0.0, 0.0]
            matched = False
            for word, topic_vec in self.topics.items():
                if word in text:
                    for i, v in enumerate(topic_vec):
                        vector[i] += v
                    matched = True
            if not matched:
                vector = list(V_OTHER)
            out.append(vector)
        return out


def make_step(number: int, observation: str) -> ActionStep:
    return ActionStep(step_number=number, timing=Timing(start_time=1.0), observations=observation)


def build_memory() -> AgentMemory:
    memory = AgentMemory("system prompt")
    memory.steps.append(TaskStep(task="回归验收"))
    memory.steps.append(make_step(1, "部署前的登录模块修复完成"))
    memory.steps.append(make_step(2, "数据库迁移已完成"))
    memory.steps.append(make_step(3, "部署脚本已更新到新版"))
    memory.steps.append(make_step(4, "the migration result was verified"))
    memory.steps.append(make_step(5, "冒烟测试全部通过"))
    return memory


def make_builder(embedder, **kwargs) -> ContextBuilder:
    condenser = RetrievalCondenser(RecentStepsCondenser(keep_first=1, keep_last=2), embedder, **kwargs)
    return ContextBuilder(condenser=condenser, model=None)


def flatten(builder: ContextBuilder, memory: AgentMemory) -> str:
    messages = builder.build(memory)
    return "\n".join(
        block["text"] for message in messages for block in message.content if block["type"] == "text"
    )


class TestRetrieval:
    def test_forgotten_steps_retrieved_in_order(self):
        builder = make_builder(FakeEmbedder(), query_steps=3)
        text = flatten(builder, build_memory())

        assert BLOCK_HEADER in text
        assert "数据库迁移已完成" in text and "部署脚本已更新" in text
        assert text.index("[turn 0.2]") < text.index("[turn 0.3]")
        assert text.index(BLOCK_HEADER) < text.index("the migration result was verified")

    def test_no_relevant_archive_injects_nothing(self):
        builder = make_builder(FakeEmbedder(), query_steps=3)
        memory = build_memory()
        memory.steps[4] = make_step(4, "完全无关的收尾工作")
        assert BLOCK_HEADER not in flatten(builder, memory)

    def test_embedder_failure_degrades_to_inner(self):
        embedder = FakeEmbedder()
        embedder.fail = True
        builder = make_builder(embedder, query_steps=3)
        assert BLOCK_HEADER not in flatten(builder, build_memory())

    def test_no_duplicate_blocks_across_builds(self):
        builder = make_builder(FakeEmbedder(), query_steps=3)
        memory = build_memory()
        builder.build(memory)
        text = flatten(builder, memory)
        assert text.count(BLOCK_HEADER) == 1

    def test_block_survives_following_steps(self):
        builder = make_builder(FakeEmbedder(), query_steps=3)
        memory = build_memory()
        builder.build(memory)
        memory.steps.append(make_step(6, "another migration check"))
        text = flatten(builder, memory)
        assert BLOCK_HEADER in text

    def test_default_single_step_query_still_retrieves(self):
        """Default query_steps=1: the last step alone must carry enough signal."""
        embedder = FakeEmbedder()
        embedder.topics["冒烟"] = V_DB
        embedder.topics["smoke"] = V_DB
        builder = make_builder(embedder)
        memory = build_memory()
        memory.steps[5] = make_step(5, "smoke tests passed after migration")
        text = flatten(builder, memory)
        assert BLOCK_HEADER in text and "数据库迁移已完成" in text


class TestSelection:
    """Selection-algorithm behavior: inject floor, relative gate, latest-wins."""

    @staticmethod
    def seven_step_memory(first: str, second: str) -> AgentMemory:
        """fact_old at view idx 1, fact_new at idx 4 (non-adjacent: window
        expansion cannot re-add a replaced fact)."""
        memory = AgentMemory("system prompt")
        memory.steps.append(TaskStep(task="背景任务"))
        memory.steps.append(make_step(1, first))
        memory.steps.append(make_step(2, "过渡垫场一"))
        memory.steps.append(make_step(3, "过渡垫场二"))
        memory.steps.append(make_step(4, second))
        memory.steps.append(make_step(5, "收尾垫场一"))
        memory.steps.append(make_step(6, "收尾垫场二"))
        return memory

    @classmethod
    def exact_vectors(cls, first: str, second: str, old_vec: list[float], new_vec: list[float]) -> dict[str, list[float]]:
        memory = cls.seven_step_memory(first, second)
        query = step_to_text(memory.steps[6])[:2000]  # default query_steps=1
        return {
            query: [1.0, 0.0],
            step_to_text(memory.steps[1]): old_vec,
            step_to_text(memory.steps[4]): new_vec,
        }

    def run_selection(self, first: str, second: str, old_vec: list[float], new_vec: list[float]) -> str:
        embedder = FakeEmbedder(self.exact_vectors(first, second, old_vec, new_vec))
        return flatten(make_builder(embedder), self.seven_step_memory(first, second))

    def test_latest_wins_replaces_stale_duplicate(self):
        """A later near-duplicate replaces the earlier one — the update survives
        even though the stale twin scored higher."""
        text = self.run_selection("旧方案说明", "新方案说明", [1.0, 0.0], [0.9, 0.436])
        assert "[turn 0.4]" in text and "[turn 0.1]" not in text

    def test_older_duplicate_stays_suppressed(self):
        """When the near-duplicate is the earlier fact, it stays suppressed and
        the kept (later) fact is not displaced."""
        text = self.run_selection("旧方案说明", "新方案说明", [0.9, 0.436], [1.0, 0.0])
        assert "[turn 0.4]" in text and "[turn 0.1]" not in text

    def test_relative_gate_drops_weak_candidates(self):
        text = self.run_selection("强相关事实", "弱相关事实", [1.0, 0.0], [0.35, 0.937])
        assert "[turn 0.1]" in text and "[turn 0.4]" not in text

    def test_inject_floor_blocks_mediocre_archive(self):
        """Everything mildly related but below the block-level floor → no
        injection at all (abstention protection)."""
        embedder = FakeEmbedder(self.exact_vectors("平庸事实甲", "平庸事实乙", [0.35, 0.937], [0.3, 0.954]))
        assert BLOCK_HEADER not in flatten(make_builder(embedder), self.seven_step_memory("平庸事实甲", "平庸事实乙"))

    def test_moderately_similar_facts_do_not_cascade(self):
        """Facts that merely resemble each other (cos ~0.4-0.65, the normal
        band for real embeddings) must all survive selection: redundancy
        collapsing must only trigger on true near-duplicates, never cascade
        through a run of moderately related items."""
        memory = self.seven_step_memory("金色事实", "银色事实")
        q_key = step_to_text(memory.steps[6])[:2000]
        embedder = FakeEmbedder(exact={
            q_key: [1.0, 0.0, 0.0],
            step_to_text(memory.steps[1]): [1.0, 0.0, 0.0],
            step_to_text(memory.steps[4]): [0.65, 0.76, 0.0],
        })
        # third archived fact (idx 2) has a different vector: patch via exact on
        # its own step text
        embedder.exact[step_to_text(memory.steps[2])] = [0.65, 0.0, 0.76]
        text = flatten(make_builder(embedder, top_k=6), memory)
        assert "[turn 0.1]" in text and "[turn 0.2]" in text and "[turn 0.4]" in text


class TestWiring:
    def test_budget_forwarded_to_inner(self):
        class Inner:
            budget = None

        wrapper = RetrievalCondenser(Inner(), FakeEmbedder())
        wrapper.budget = "B"
        assert wrapper.inner.budget == "B"

    def test_validation(self):
        with pytest.raises(ValueError):
            RetrievalCondenser(RecentStepsCondenser(keep_last=1), FakeEmbedder(), top_k=0)
        with pytest.raises(ValueError):
            RetrievalCondenser(RecentStepsCondenser(keep_last=1), FakeEmbedder(), min_similarity=1.5)
        with pytest.raises(ValueError):
            RetrievalCondenser(RecentStepsCondenser(keep_last=1), FakeEmbedder(), relative_gate=0)

    def test_default_condenser_selection(self):
        from applications.coding_agent.agent import default_condenser

        assert isinstance(default_condenser(None, None), MaskingCondenser)
        wrapper = default_condenser(FakeEmbedder(), model="m")
        assert isinstance(wrapper, RetrievalCondenser)
        assert wrapper.inner.__class__.__name__ == "LLMSummarizingCondenser"

    def test_embedder_from_env(self, monkeypatch):
        from applications.coding_agent.agent import embedder_from_env

        monkeypatch.delenv("PYAGENT_EMBEDDING_MODEL_ID", raising=False)
        monkeypatch.delenv("PYAGENT_EMBEDDING_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        assert embedder_from_env() is None
        monkeypatch.setenv("PYAGENT_EMBEDDING_MODEL_ID", "text-embedding-3-small")
        assert embedder_from_env() is None  # no key yet
        monkeypatch.setenv("PYAGENT_EMBEDDING_API_KEY", "sk-test")
        embedder = embedder_from_env()
        assert embedder is not None and embedder.model_id == "text-embedding-3-small"
