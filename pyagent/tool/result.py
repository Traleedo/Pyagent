from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class ToolResult:
    """Normalized outcome of one tool execution (M2 contract).

    The tool runtime never raises for tool-side failures: validation errors,
    permission denials, timeouts and tool exceptions are all folded into this
    object, so every consumer (agent loop, persistence, UI) sees one shape.

    ``error`` carries a ready-to-raise ``AgentError`` for failures — the
    runtime decides whether to raise it, log it, or feed it back to the model.
    """

    tool_name: str
    call_id: str = ""
    output: Any = None
    error: Exception | None = None
    denied: bool = False
    timed_out: bool = False
    duration: float | None = None

    @property
    def success(self) -> bool:
        return self.error is None

    def observation(self) -> str:
        """The text fed back to the model for this call."""
        if self.success:
            return str(self.output).strip()
        return str(self.error).strip() if self.error else ""

    def dict(self) -> dict:
        return {
            "tool_name": self.tool_name,
            "call_id": self.call_id,
            "output": self.output,
            "error": str(self.error) if self.error else None,
            "error_class": type(self.error).__name__ if self.error else None,
            "denied": self.denied,
            "timed_out": self.timed_out,
            "duration": self.duration,
        }
