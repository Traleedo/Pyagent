"""Task-list (todo) tools (M10): a persistent checklist the agent maintains.

Product-grade coding agents keep an explicit, visible plan while they work
(Claude Code's TodoWrite). Here the plan lives in
``<root>/.pyagent/todos/<scope>.json`` — the same ``.pyagent`` convention as
checkpoints and traces — so the workspace UI can render it next to the chat
and it survives restarts like every other durable artifact.

Write is full-list replacement (simplest correct contract for an LLM: state
the whole plan, not a diff of it). Exactly one ``in_progress`` item is the
recommended discipline, enforced as tool feedback rather than an error.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .tool import Tool

VALID_STATUSES = ("pending", "in_progress", "completed")
MAX_ITEMS = 100
_STATUS_MARKS = {"pending": "[ ]", "in_progress": "[~]", "completed": "[x]"}


class TodoStore:
    """JSON-backed checklist scoped to one workspace (+ optional sub-scope)."""

    def __init__(self, root: str | Path, scope: str = "default"):
        self.root = Path(root)
        safe_scope = re.sub(r"[^A-Za-z0-9._-]+", "_", scope)[:80] or "default"
        self.path = self.root / ".pyagent" / "todos" / f"{safe_scope}.json"

    def read(self) -> list[dict]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        items = data.get("items", []) if isinstance(data, dict) else []
        return [it for it in items if isinstance(it, dict)]

    def write(self, items: list[dict]) -> list[dict]:
        """Validate + persist the full list; returns the normalized items."""
        if not isinstance(items, list):
            raise ValueError("todos must be an array of {content, status} objects")
        if len(items) > MAX_ITEMS:
            raise ValueError(f"too many items ({len(items)}); cap is {MAX_ITEMS}")
        normalized: list[dict] = []
        for i, item in enumerate(items):
            content = str(item.get("content", "")).strip() if isinstance(item, dict) else ""
            status = item.get("status", "pending") if isinstance(item, dict) else "pending"
            if not content:
                raise ValueError(f"item {i}: content must be a non-empty string")
            if status not in VALID_STATUSES:
                raise ValueError(
                    f"item {i}: unknown status {status!r} (valid: {', '.join(VALID_STATUSES)})"
                )
            normalized.append({"content": content, "status": status})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"items": normalized}, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        tmp.replace(self.path)
        return normalized

    def render(self) -> str:
        items = self.read()
        if not items:
            return "(task list is empty)"
        in_progress = sum(1 for it in items if it.get("status") == "in_progress")
        lines = [f"Task list ({sum(1 for it in items if it.get('status') == 'completed')}"
                 f"/{len(items)} done):"]
        for it in items:
            mark = _STATUS_MARKS.get(it.get("status", "pending"), "[ ]")
            lines.append(f"- {mark} {it.get('content', '')}")
        if in_progress > 1:
            lines.append(
                "Note: more than one task is in_progress — keep exactly one at a time."
            )
        return "\n".join(lines)


class TodoWriteTool(Tool):
    """Writes the full task list (replacement, not append) and renders it."""

    name = "todo_write"
    description = (
        "Writes the session task list (full replacement) and returns the "
        "rendered checklist. Keep exactly one task in_progress at a time; "
        "mark completed as soon as a task is done."
    )
    inputs = {
        "todos": {
            "type": "array",
            "description": 'Full task list, e.g. [{"content": "…", "status": "pending"}]. '
                           "Statuses: pending | in_progress | completed.",
        },
    }
    output_type = "string"

    def __init__(self, store: TodoStore):
        super().__init__()
        self.store = store

    def forward(self, todos: list[dict]) -> str:
        self.store.write(todos)
        return self.store.render()


class TodoReadTool(Tool):
    """Returns the current checklist (use before updating it)."""

    name = "todo_read"
    description = "Reads the current task list as a rendered checklist."
    inputs = {}
    output_type = "string"

    def __init__(self, store: TodoStore):
        super().__init__()
        self.store = store

    def forward(self) -> str:
        return self.store.render()
