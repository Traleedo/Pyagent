"""Human-in-the-loop interaction tool (M10): ``ask_user``.

A coding agent that can ask a clarifying question mid-run instead of
guessing wastes far fewer tokens and edits. The TOOL is framework-level; the
TRANSPORT is host-level: ``AskUserTool`` forwards to an injected
``responder(question, options, timeout) -> str | None`` — the workspace app
bridges it to a pending SSE event + a respond endpoint, the CLI can bridge
it to stdin, tests inject a canned responder. ``None`` means "timed out with
no answer" and is fed back as plain text so the model can proceed
autonomously with its best judgment.
"""

from __future__ import annotations

from collections.abc import Callable

from .tool import Tool

#: (question, options, timeout_seconds) -> user's answer, or None on timeout.
Responder = Callable[[str, list[str], float], "str | None"]

DEFAULT_ASK_TIMEOUT_S = 120.0
MAX_OPTIONS = 8


class NullResponder:
    """Placeholder for hosts without an interaction transport."""

    def __call__(self, question: str, options: list[str], timeout: float) -> str | None:
        raise RuntimeError("no interaction transport is wired for this host")


class AskUserTool(Tool):
    name = "ask_user"
    description = (
        "Asks the human operator a question mid-run and waits for their "
        "answer (up to the timeout). Use for genuine ambiguity that changes "
        "the work — not for updates or questions you can answer yourself. "
        "Returns the user's reply, or a timeout notice: proceed autonomously "
        "with your best judgment in that case."
    )
    inputs = {
        "question": {"type": "string", "description": "The question, self-contained and specific."},
        "options": {
            "type": "array",
            "description": "Optional short answer choices the user can pick from.",
            "optional": True,
            "nullable": True,
        },
        "timeout": {
            "type": "integer",
            "description": f"Seconds to wait. Default {int(DEFAULT_ASK_TIMEOUT_S)}.",
            "optional": True,
        },
    }
    output_type = "string"

    def __init__(self, responder: Responder | None = None):
        super().__init__()
        self.responder = responder or NullResponder()

    def forward(self, question: str, options: list[str] | None = None,
                timeout: int = int(DEFAULT_ASK_TIMEOUT_S)) -> str:
        question = (question or "").strip()
        if not question:
            raise ValueError("question must be a non-empty string")
        clean_options = [str(o).strip() for o in (options or []) if str(o).strip()][:MAX_OPTIONS]
        try:
            answer = self.responder(question, clean_options, float(timeout))
        except RuntimeError as e:
            return f"[ask_user] this host does not support mid-run interaction ({e}); decide and continue on your own."
        if answer is None:
            return (
                "[ask_user] no answer arrived before the timeout — the operator may be away. "
                "Proceed with the most reasonable assumption and state it in your final answer."
            )
        answer = str(answer).strip()
        if not answer:
            return "[ask_user] the operator dismissed the question without an answer; proceed on your own."
        return f"[ask_user] operator's answer: {answer}"
