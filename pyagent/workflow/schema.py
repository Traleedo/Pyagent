"""Workflow definition schemas (M6.1).

Two faces, deliberately split:
- :class:`Graph` (graph.py) — the BUILDER humans and the Planner write with
  (add_* methods + validate). Mutable by design.
- :class:`WorkflowSpec` (this file) — the COMPILED artifact the engine,
  checkpoint store and JSON round-trips speak. Immutable by convention.

``Graph.to_spec()`` bridges the two. WorkflowSpec can come from anywhere
(hand-written, planner JSON, checkpoint blob) — the engine only ever sees a
validated spec.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

NODE_TOOL = "tool"
NODE_CONDITION = "condition"


@dataclass
class NodeSpec:
    """One node of the workflow graph.

    - ``type="tool"``: runs ``tool_name`` through the M2 dispatcher with
      ``arguments`` (values may be jinja templates over ``outputs.*``).
    - ``type="condition"``: declarative routing — resolve ``when_path`` (dot
      path into the workflow state, e.g. ``outputs.fetch``), compare with
      ``equals``, continue at ``then`` or ``otherwise``. NEVER an eval: specs
      are model-produced untrusted input.
    """

    id: str
    type: Literal["tool", "condition"]
    next: list[str] = field(default_factory=list)  # unconditional successors
    retries: int = 0
    optional: bool = False  # True = on failure, downstream is SKIPPED (not aborted)

    # type == "tool"
    tool_name: str | None = None
    arguments: dict[str, str] = field(default_factory=dict)

    # type == "condition"
    when_path: str | None = None
    equals: str | None = None
    then: str | None = None
    otherwise: str | None = None

    def successors(self) -> list[str]:
        """All direct successors (deduplicated, order-preserving)."""
        if self.type == NODE_CONDITION:
            targets = [self.then, self.otherwise]
            seen: list[str] = []
            for t in targets:
                if t and t not in seen:
                    seen.append(t)
            return seen
        return list(dict.fromkeys(self.next))

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": self.id,
            "type": self.type,
            "next": list(self.next),
            "retries": self.retries,
            "optional": self.optional,
        }
        if self.type == NODE_TOOL:
            data["tool_name"] = self.tool_name
            data["arguments"] = dict(self.arguments)
        else:
            data["when_path"] = self.when_path
            data["equals"] = self.equals
            data["then"] = self.then
            data["otherwise"] = self.otherwise
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NodeSpec":
        return cls(
            id=data["id"],
            type=data["type"],
            next=list(data.get("next", [])),
            retries=int(data.get("retries", 0)),
            optional=bool(data.get("optional", False)),
            tool_name=data.get("tool_name"),
            arguments=dict(data.get("arguments", {})),
            when_path=data.get("when_path"),
            equals=data.get("equals"),
            then=data.get("then"),
            otherwise=data.get("otherwise"),
        )


@dataclass
class WorkflowSpec:
    """Compiled workflow: what the engine executes (never mutated in flight)."""

    id: str
    name: str
    entry: str
    nodes: list[NodeSpec] = field(default_factory=list)

    def node(self, node_id: str) -> NodeSpec | None:
        for node in self.nodes:
            if node.id == node_id:
                return node
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "entry": self.entry,
            "nodes": [node.to_dict() for node in self.nodes],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorkflowSpec":
        return cls(
            id=data["id"],
            name=data.get("name", data["id"]),
            entry=data["entry"],
            nodes=[NodeSpec.from_dict(n) for n in data.get("nodes", [])],
        )
