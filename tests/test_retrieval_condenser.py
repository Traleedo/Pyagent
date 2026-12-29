"""RetrievalCondenser tests: forgotten steps come back as an ordered block."""

import pytest

from pyagent.context import ContextBuilder, RecentStepsCondenser
from pyagent.context.retrieval import BLOCK_HEADER, RetrievalCondenser
from pyagent.context.trimming import MaskingCondenser
from pyagent.core.monitor import Timing
from pyagent.memory.memory import ActionStep, AgentMemory, TaskStep

V_DB = [1.0, 0.0, 0.0, 0.0]
V_DEPLOY = [0.0, 1.0, 0.0, 0.0]
V_OTHER = [0.0, 0.0, 0.0, 1.0]


class FakeEmbedder:
    """Substring-topic vectors with synonym families; texts matching no topic
    land on an orthogonal 'other' direction. ``fail`` simulates an outage."""

    def __init__(self):
        self.topics = {"迁移": V_DB, "migration": V_DB, "部署": V_DEPLOY, "deploy": V_DEPLOY}
        self.fail = False
        self.calls: list[list[str]] = []

    def embed(self, texts):
        if self.fail:
            raise RuntimeError("embedder down")
        self.calls.append(list(texts))
        out = []
        for text in texts:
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


def make_builder(embedder) -> ContextBuilder:
    condenser = RetrievalCondenser(RecentStepsCondenser(keep_first=1, keep_last=2), embedder)
    return ContextBuilder(condenser=condenser, model=None)


def flatten(builder: ContextBuilder, memory: AgentMemory) -> str:
    messages = builder.build(memory)
    return "\n".join(
        block["text"] for message in messages for block in message.content if block["type"] == "text"
    )


class TestRetrieval:
    def test_forgotten_steps_retrieved_in_order(self):
        builder = make_builder(FakeEmbedder())
        text = flatten(builder, build_memory())

        assert BLOCK_HEADER in text
        assert "数据库迁移已完成" in text and "部署脚本已更新" in text
        assert text.index("[turn 0.2]") < text.index("[turn 0.3]")  # original order
        assert text.index(BLOCK_HEADER) < text.index("the migration result was verified")
    def test_no_relevant_archive_injects_nothing(self):
        builder = make_builder(FakeEmbedder())
        memory = build_memory()
        memory.steps[4] = make_step(4, "完全无关的收尾工作")
        assert BLOCK_HEADER not in flatten(builder, memory)

    def test_embedder_failure_degrades_to_inner(self):
        embedder = FakeEmbedder()
        embedder.fail = True
        builder = make_builder(embedder)
        assert BLOCK_HEADER not in flatten(builder, build_memory())

    def test_no_duplicate_blocks_across_builds(self):
        builder = make_builder(FakeEmbedder())
        memory = build_memory()
        builder.build(memory)
        text = flatten(builder, memory)
        assert text.count(BLOCK_HEADER) == 1

    def test_block_survives_following_steps(self):
        builder = make_builder(FakeEmbedder())
        memory = build_memory()
        builder.build(memory)
        memory.steps.append(make_step(6, "another migration check"))
        text = flatten(builder, memory)
        assert BLOCK_HEADER in text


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
