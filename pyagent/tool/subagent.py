"""Subagent delegation tool (M10): ``task``.

Product-grade agents split work: a parent dispatches an isolated sub-agent
with a focused prompt and a RESTRICTED toolset, absorbs its final answer as
an observation, and stays the sole interlocutor of the user. The framework
already has persistent ``managed_agents`` (workers-as-tools); ``task`` adds
the ephemeral variant — spawned per call, gone after it.

The TOOL defines the contract; the SPAWNING is host policy (which agent
config, which sandbox, which checkpoint namespace), supplied as an injected
``runner(prompt, description, allowed_tools) -> str``. The core ships a
``NullRunner`` so the tool fails with structured text instead of crashing
when no host wiring exists.
"""

from __future__ import annotations

from collections.abc import Callable

from .tool import Tool

#: (prompt, description, allowed_tools) -> subagent final answer text.
SubagentRunner = Callable[[str, "str | None", "list[str] | None"], str]

MAX_PROMPT_CHARS = 20_000


class NullRunner:
    """Placeholder for hosts that do not wire ephemeral subagents."""

    def __call__(self, prompt: str, description: str | None,
                 allowed_tools: list[str] | None) -> str:
        raise RuntimeError("no subagent runner is wired for this host")


class TaskTool(Tool):
    name = "task"
    description = (
        "Spawns an ephemeral sub-agent to handle a self-contained subtask "
        "(research, exploration, a scoped refactor) and returns its final "
        "answer. The sub-agent shares this agent's tool catalog but only the "
        "tools you allow; it cannot ask the user questions. Give it a "
        "complete prompt — it sees nothing else from this conversation."
    )
    inputs = {
        "description": {"type": "string", "description": "Short label of the subtask (for the run log)."},
        "prompt": {"type": "string", "description": "Complete, self-contained instructions for the sub-agent."},
        "allowed_tools": {
            "type": "array",
            "description": "Tool names the sub-agent may use. Default: a read-only subset.",
            "optional": True,
            "nullable": True,
        },
    }
    output_type = "string"

    #: A delegation is a whole agent run (many model calls), not a quick
    #: function: without its own budget it dies on the executor's default
    #: 30-60s timeout before the sub-agent can report anything.
    execution_timeout = 900.0

    #: Default allow-list when the caller does not restrict: exploration
    #: without side effects. Hosts may reinterpret unknown names defensively.
    DEFAULT_READ_ONLY_TOOLS = ["read_file", "list_dir", "glob", "grep"]

    def __init__(self, runner: SubagentRunner | None = None):
        super().__init__()
        self.runner = runner or NullRunner()

    def forward(self, description: str, prompt: str,
                allowed_tools: list[str] | None = None) -> str:
        description = (description or "").strip() or "(untitled subtask)"
        prompt = (prompt or "").strip()
        if not prompt:
            raise ValueError("prompt must be a non-empty string")
        if len(prompt) > MAX_PROMPT_CHARS:
            raise ValueError(f"prompt too long ({len(prompt)} chars; cap {MAX_PROMPT_CHARS})")
        clean_tools = [str(t).strip() for t in (allowed_tools or []) if str(t).strip()] or None
        try:
            result = self.runner(prompt, description, clean_tools)
        except RuntimeError as e:
            return f"[task] subagent unavailable ({e})."
        return f"[task: {description}] {result}".strip()
