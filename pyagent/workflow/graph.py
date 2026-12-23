"""Workflow graph: the BUILDER and VALIDATOR (M6.1).

``Graph`` is the authoring surface (humans and the Planner write here):
typed ``add_*`` methods instead of dict-poking, ``validate()`` in-class, and
``to_spec()`` to compile into the artifact the engine executes. This mirrors
langgraph's ``StateGraph ... compile()`` shape.

Pure helpers (``validate_workflow`` / ``topological_levels``) live at module
level so tests can run them against bare specs without building a Graph.
"""

from __future__ import annotations

from collections import defaultdict, deque

from ..core.errors import WorkflowValidationError
from .schema import NODE_CONDITION, NODE_TOOL, NodeSpec, WorkflowSpec

#: Successor lookup that treats every node uniformly (tool → next, condition → then/otherwise).
def successors_of(node: NodeSpec) -> list[str]:
    return node.successors()


class Graph:
    """Builder + validator for one workflow definition."""

    def __init__(self, id: str, name: str | None = None, entry: str | None = None):
        self.id = id
        self.name = name or id
        self.entry = entry
        self.nodes: dict[str, NodeSpec] = {}

    # -- authoring --------------------------------------------------------

    def add_tool_node(
        self,
        id: str,
        tool_name: str,
        arguments: dict[str, str] | None = None,
        *,
        next: list[str] | None = None,
        retries: int = 0,
        optional: bool = False,
    ) -> NodeSpec:
        if id in self.nodes:
            raise WorkflowValidationError(f"Duplicate node id: {id!r}")
        node = NodeSpec(
            id=id,
            type=NODE_TOOL,
            next=list(next or []),
            retries=retries,
            optional=optional,
            tool_name=tool_name,
            arguments=dict(arguments or {}),
        )
        self.nodes[id] = node
        return node

    def add_condition_node(
        self,
        id: str,
        when_path: str,
        equals: str,
        then: str,
        otherwise: str,
        *,
        retries: int = 0,
        optional: bool = False,
    ) -> NodeSpec:
        if id in self.nodes:
            raise WorkflowValidationError(f"Duplicate node id: {id!r}")
        node = NodeSpec(
            id=id,
            type=NODE_CONDITION,
            retries=retries,
            optional=optional,
            when_path=when_path,
            equals=equals,
            then=then,
            otherwise=otherwise,
        )
        self.nodes[id] = node
        return node

    def add_edge(self, from_id: str, to_id: str) -> None:
        """Append an unconditional edge (node_to's id must already exist)."""
        if to_id not in self.nodes:
            raise WorkflowValidationError(
                f"add_edge target {to_id!r} does not exist yet — add nodes before edges."
            )
        self.nodes[from_id].next.append(to_id)

    def set_entry(self, id: str) -> None:
        self.entry = id

    # -- validation ---------------------------------------------------------

    def validate(self, registry=None) -> list[str]:
        """Return the list of definition errors (empty = valid)."""
        return validate_workflow(self.to_spec(), registry=registry)

    def validate_strict(self, registry=None) -> None:
        errors = self.validate(registry=registry)
        if errors:
            raise WorkflowValidationError("; ".join(errors))

    def topological_levels(self, registry=None) -> list[list[str]]:
        """Execution levels (same-level nodes may run concurrently)."""
        return topological_levels(self.to_spec(), registry=registry)

    # -- compile ------------------------------------------------------------

    def to_spec(self) -> WorkflowSpec:
        entry = self.entry or (next(iter(self.nodes), ""))
        return WorkflowSpec(id=self.id, name=self.name, entry=entry, nodes=list(self.nodes.values()))

    @classmethod
    def from_spec(cls, spec: WorkflowSpec) -> "Graph":
        """Inverse of to_spec — rebuild a mutable builder from a compiled spec."""
        graph = cls(id=spec.id, name=spec.name, entry=spec.entry)
        for node in spec.nodes:
            graph.nodes[node.id] = node
        return graph


# ---------------------------------------------------------------------------
# Pure helpers (operate on WorkflowSpec; no builder state)
# ---------------------------------------------------------------------------


def validate_workflow(spec: WorkflowSpec, registry=None) -> list[str]:
    """All definition errors, in check order (empty list = valid).

    Checks: id uniqueness, entry existence, dangling references (next /
    then / otherwise), tool existence (when a registry is provided),
    cycles (Kahn), and unreachable-from-entry nodes.
    """
    errors: list[str] = []
    nodes: dict[str, NodeSpec] = {}

    for node in spec.nodes:
        if node.id in nodes:
            errors.append(f"duplicate node id: {node.id!r}")
        nodes[node.id] = node

    if spec.entry not in nodes:
        errors.append(f"entry {spec.entry!r} does not exist")

    for node in spec.nodes:
        for target in node.successors():
            if target not in nodes:
                errors.append(f"node {node.id!r} references missing node {target!r}")
        if node.type == NODE_TOOL and not node.tool_name:
            errors.append(f"tool node {node.id!r} has no tool_name")
        if node.type == NODE_CONDITION:
            if not node.when_path:
                errors.append(f"condition node {node.id!r} has no when_path")
            if not node.then or not node.otherwise:
                errors.append(f"condition node {node.id!r} needs both then and otherwise")

    if registry is not None:
        for node in spec.nodes:
            if node.type == NODE_TOOL and node.tool_name and node.tool_name not in registry:
                errors.append(f"tool node {node.id!r} references unknown tool {node.tool_name!r}")

    # Cycles: Kahn's algorithm — leftovers form cycles.
    if not errors:  # only meaningful on a reference-clean graph
        indegree = {nid: 0 for nid in nodes}
        succ: dict[str, list[str]] = defaultdict(list)
        for node in spec.nodes:
            for target in node.successors():
                succ[node.id].append(target)
                indegree[target] += 1
        queue = deque([nid for nid, deg in indegree.items() if deg == 0])
        visited = 0
        while queue:
            nid = queue.popleft()
            visited += 1
            for target in succ[nid]:
                indegree[target] -= 1
                if indegree[target] == 0:
                    queue.append(target)
        cyclic = sorted(nid for nid, deg in indegree.items() if deg > 0)
        if cyclic:
            errors.append(f"cycle detected involving nodes: {cyclic}")

    # Reachability from entry.
    if spec.entry in nodes:
        reached: set[str] = set()
        queue = deque([spec.entry])
        while queue:
            nid = queue.popleft()
            if nid in reached:
                continue
            reached.add(nid)
            for target in nodes[nid].successors():
                if target in nodes:
                    queue.append(target)
        unreachable = sorted(set(nodes) - reached)
        if unreachable:
            errors.append(f"nodes unreachable from entry: {unreachable}")

    return errors


def topological_levels(spec: WorkflowSpec, registry=None) -> list[list[str]]:
    """Kahn levels: each level's nodes may run concurrently. Raises on cycles."""
    errors = validate_workflow(spec, registry=registry)
    cycle_errors = [e for e in errors if e.startswith("cycle detected")]
    if cycle_errors:
        raise WorkflowValidationError(cycle_errors[0])

    indegree: dict[str, int] = {node.id: 0 for node in spec.nodes}
    succ: dict[str, list[str]] = defaultdict(list)
    for node in spec.nodes:
        for target in node.successors():
            succ[node.id].append(target)
            indegree[target] += 1

    current = [nid for nid, deg in indegree.items() if deg == 0]
    levels: list[list[str]] = []
    while current:
        levels.append(sorted(current))
        nxt: list[str] = []
        for nid in current:
            for target in succ[nid]:
                indegree[target] -= 1
                if indegree[target] == 0:
                    nxt.append(target)
        current = sorted(nxt)
    return levels
