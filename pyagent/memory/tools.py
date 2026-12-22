"""Agent-facing memory tools (M7.4): the model manages its own long-term memory.

Three thin Tools wrapping :class:`~pyagent.memory.store.MemoryStore` — the
letta/MemGPT pattern: memory is something the agent itself reads and writes
via tool calls, not an invisible mechanism. store-side protections (read_only,
max_chars, dedup-by-title) come back to the model as tool errors, which the
M1 error loop feeds back so the model can correct itself.
"""

from __future__ import annotations

from ..tool import Tool
from .store import MemoryStore, SCOPE_PROJECT


class _MemoryToolBase(Tool):
    def __init__(self, store: MemoryStore, scope: str = SCOPE_PROJECT):
        super().__init__()
        self.store = store
        self.scope = scope


class MemoryAddTool(_MemoryToolBase):
    name = "memory_add"
    description = (
        "Saves a durable fact to long-term memory (survives future sessions). "
        "Use for project conventions, root causes, environment quirks and user "
        "preferences — NOT for transient task state. Re-adding the same title "
        "updates the existing memory."
    )
    inputs = {
        "title": {"type": "string", "description": "Short unique label, e.g. 'test command' or 'encoding rule'."},
        "content": {"type": "string", "description": "The fact itself, concise and self-contained."},
    }
    output_type = "string"

    def forward(self, title: str, content: str) -> str:
        entry = self.store.add(self.scope, title, content)
        return f"Saved memory '{entry.title}' (id {entry.memory_id[:8]}…)."


class MemorySearchTool(_MemoryToolBase):
    name = "memory_search"
    description = "Searches long-term memory by keywords. Use at task start to recall relevant facts."
    inputs = {"query": {"type": "string", "description": "Space-separated keywords."}}
    output_type = "string"

    def forward(self, query: str) -> str:
        hits = self.store.search(query, scope=self.scope)
        if not hits:
            return "No matching memories."
        lines = [f"- {h.title}: {h.content}" for h in hits]
        return "\n".join(lines)


class MemoryForgetTool(_MemoryToolBase):
    name = "memory_forget"
    description = "Deletes one long-term memory by id (operator-written read-only memories are protected)."
    inputs = {"memory_id": {"type": "string", "description": "The memory id (from memory_search results)."}}
    output_type = "string"

    def forward(self, memory_id: str) -> str:
        self.store.forget(memory_id)
        return f"Forgot memory {memory_id[:8]}…."


def make_memory_tools(store: MemoryStore, scope: str = SCOPE_PROJECT) -> list[Tool]:
    return [
        MemoryAddTool(store, scope=scope),
        MemorySearchTool(store, scope=scope),
        MemoryForgetTool(store, scope=scope),
    ]
