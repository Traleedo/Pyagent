"""Workspace application configuration.

Everything is path/env driven so the workbench can run from a repo checkout
(``python -m applications.workspace.main``) without installation, mirroring
the coding-agent CLI's environment conventions (PYAGENT_API_KEY /
PYAGENT_API_BASE / PYAGENT_MODEL_ID).

Metadata lives in one SQLite database under the workspace home (default
``<repo>/.workspace``). Per-workspace agent run checkpoints stay where the
framework already expects them: ``<workspace_root>/.pyagent/checkpoints.db``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

#: Repository root (this file is applications/workspace/config.py).
REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_API_BASE = "https://api.deepseek.com"
DEFAULT_MODEL_ID = "deepseek-chat"
#: Estimated tokens of conversation history an agent may carry before its
#: oldest tool observations are masked. Deliberately well under a 128k context
#: window: the system prompt, tool schemas and the reply are added on top.
DEFAULT_CONTEXT_TOKENS = 60_000


def context_token_budget() -> int:
    """History budget in estimated tokens (env ``PYAGENT_CONTEXT_TOKENS``)."""
    raw = os.environ.get("PYAGENT_CONTEXT_TOKENS", "").strip()
    try:
        value = int(raw) if raw else DEFAULT_CONTEXT_TOKENS
    except ValueError:
        return DEFAULT_CONTEXT_TOKENS
    return value if value > 0 else DEFAULT_CONTEXT_TOKENS


#: Seconds one shell / python_exec call may run. 60 was too tight for real
#: test suites — in a tracked session a coordinator's ``python -m pytest`` was
#: killed at 60 s and both agents then spent steps working around the limit.
EXECUTION_TIMEOUT_S = 300.0


def execution_timeout() -> float:
    """Per-call bound for shell / python_exec in seconds (env ``PYAGENT_TOOL_TIMEOUT``)."""
    raw = os.environ.get("PYAGENT_TOOL_TIMEOUT", "").strip()
    try:
        value = float(raw) if raw else EXECUTION_TIMEOUT_S
    except ValueError:
        return EXECUTION_TIMEOUT_S
    return value if value > 0 else EXECUTION_TIMEOUT_S


def workspace_home() -> Path:
    """Root directory for workbench metadata and exports."""
    env = os.environ.get("PYAGENT_WORKSPACE_HOME")
    return Path(env).resolve() if env else (REPO_ROOT / ".workspace")


def metadata_db_path() -> Path:
    return workspace_home() / "workspace.db"


def mcp_catalog_autoseed() -> bool:
    """Boot-time seeding/reconnection of the verified MCP catalog (disabled
    under tests — spawning a dozen child servers has no place in unit tests;
    tests exercise seed_mcp_workspace directly)."""
    return os.environ.get("PYAGENT_MCP_CATALOG_AUTOSEED", "1").strip().lower() not in (
        "0", "false", "no", "off",
    )


def static_dir() -> Path:
    return Path(__file__).resolve().parent / "static"


@dataclass
class ModelConfig:
    """Model provider settings resolved from the environment (Phase 3 uses
    these to build an ``OpenAIModel``; never exports the raw key)."""

    api_key: str | None = None
    api_base: str = DEFAULT_API_BASE
    model_id: str = DEFAULT_MODEL_ID

    @classmethod
    def from_env(cls) -> "ModelConfig":
        return cls(
            api_key=os.environ.get("PYAGENT_API_KEY"),
            api_base=os.environ.get("PYAGENT_API_BASE", DEFAULT_API_BASE),
            model_id=os.environ.get("PYAGENT_MODEL_ID", DEFAULT_MODEL_ID),
        )

    def as_dict(self) -> dict:
        """UI-safe view: presence of the key, never the key itself."""
        return {
            "api_key_set": bool(self.api_key),
            "api_key_masked": mask_key(self.api_key),
            "api_base": self.api_base,
            "model_id": self.model_id,
        }


def mask_key(key: str | None) -> str | None:
    """UI-safe preview of a stored key: first 3 + last 4 characters."""
    if not key:
        return None
    if len(key) <= 8:
        return "***"
    return f"{key[:3]}***{key[-4:]}"


class ModelSettings:
    """Effective model configuration = saved override (workspace DB) > env.

    Lives on app.state so the UI can reconfigure the provider at runtime —
    the platform supports flexible invocation without restarting with new
    environment variables. The key is stored locally in SQLite (single-user
    local workbench, same trust level as a .env file) and NEVER returned to
    the browser — only a masked preview."""

    MODEL_KEY = "model"

    def __init__(self, store=None):
        self.store = store

    def effective(self) -> ModelConfig:
        base = ModelConfig.from_env()
        if self.store is None:
            return base
        override = self.store.get_app_setting(self.MODEL_KEY) or {}
        if not override:
            return base
        return ModelConfig(
            api_key=override.get("api_key") or base.api_key,
            api_base=override.get("api_base") or base.api_base,
            model_id=override.get("model_id") or base.model_id,
        )

    def override(self) -> dict:
        if self.store is None:
            return {}
        return self.store.get_app_setting(self.MODEL_KEY) or {}

    def save_override(self, *, api_key: str | None = None, api_base: str | None = None,
                      model_id: str | None = None, clear_key: bool = False,
                      reset: bool = False) -> dict:
        """Merge a partial override. ``None`` keeps the current value; ``""``
        clears a field (falls back to env); ``clear_key`` drops the stored
        key; ``reset`` removes the whole override."""
        if reset:
            self.store.set_app_setting(self.MODEL_KEY, None)
            return {}
        current = self.override()
        if clear_key or api_key == "":
            current.pop("api_key", None)
        elif api_key:
            current["api_key"] = api_key
        if api_base == "":
            current.pop("api_base", None)
        elif api_base:
            current["api_base"] = api_base
        if model_id == "":
            current.pop("model_id", None)
        elif model_id:
            current["model_id"] = model_id
        self.store.set_app_setting(self.MODEL_KEY, current or None)
        return current


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8787

    @classmethod
    def from_env(cls) -> "ServerConfig":
        return cls(
            host=os.environ.get("PYAGENT_WORKSPACE_HOST", "127.0.0.1"),
            port=int(os.environ.get("PYAGENT_WORKSPACE_PORT", "8787")),
        )
