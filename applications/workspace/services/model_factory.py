"""Build OpenAI-compatible model instances from workspace configuration."""

from __future__ import annotations

import threading

from pyagent.model.models import OpenAIModel

from .. import config


class ModelFactory:
    """Cached OpenAIModel instances keyed by model_id (agents and workflow LLM
    nodes share them). The API key never leaves the server process."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._models: dict[str, OpenAIModel] = {}

    def get(self, model_id: str | None = None, model_config: config.ModelConfig | None = None) -> OpenAIModel:
        cfg = model_config or config.ModelConfig.from_env()
        key = model_id or cfg.model_id
        with self._lock:
            model = self._models.get(key)
            if model is None:
                if not cfg.api_key:
                    raise RuntimeError(
                        "PYAGENT_API_KEY 未设置：无法创建模型实例。请在启动工作台前设置环境变量。"
                    )
                model = OpenAIModel(model_id=key, api_base=cfg.api_base, api_key=cfg.api_key)
                self._models[key] = model
            return model
