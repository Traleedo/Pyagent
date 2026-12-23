"""Build OpenAI-compatible model instances from workspace configuration.

The factory reads its provider config through ``config_provider`` (wired to
``ModelSettings.effective()``): saved UI override > environment fallback.
``invalidate()`` is called whenever the provider settings change so live
agents pick up new credentials on their next run without a restart."""

from __future__ import annotations

import threading
from collections.abc import Callable

from pyagent.model.models import OpenAIModel

from .. import config


class ModelFactory:
    """Cached OpenAIModel instances keyed by model_id (agents and workflow LLM
    nodes share them). The API key never leaves the server process."""

    def __init__(self, config_provider: Callable[[], config.ModelConfig] | None = None):
        self._config_provider = config_provider or config.ModelConfig.from_env
        self._lock = threading.Lock()
        self._models: dict[str, OpenAIModel] = {}

    def invalidate(self) -> None:
        """Drop cached instances (provider settings changed)."""
        with self._lock:
            self._models.clear()

    def get(self, model_id: str | None = None, model_config: config.ModelConfig | None = None) -> OpenAIModel:
        cfg = model_config or self._config_provider()
        key = model_id or cfg.model_id
        with self._lock:
            model = self._models.get(key)
            if model is None:
                if not cfg.api_key:
                    raise RuntimeError(
                        "模型 API Key 未配置：请在 Settings 页填写 API Key（或启动前设置环境变量 PYAGENT_API_KEY）。"
                    )
                model = OpenAIModel(model_id=key, api_base=cfg.api_base, api_key=cfg.api_key)
                self._models[key] = model
            return model
