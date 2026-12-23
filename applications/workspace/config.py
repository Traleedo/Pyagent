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


def workspace_home() -> Path:
    """Root directory for workbench metadata and exports."""
    env = os.environ.get("PYAGENT_WORKSPACE_HOME")
    return Path(env).resolve() if env else (REPO_ROOT / ".workspace")


def metadata_db_path() -> Path:
    return workspace_home() / "workspace.db"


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
            "api_base": self.api_base,
            "model_id": self.model_id,
        }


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
