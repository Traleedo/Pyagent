"""Workflow execution engine (M6.2/M6.3).

Level-scheduled concurrent execution: ``topological_levels`` groups nodes so
every level's dependencies are already satisfied; tools of one level run
concurrently on a thread pool (M2 style), condition nodes are evaluated
inline (cheap, deterministic). After every level the snapshot is persisted
(M6.3), so a crash loses at most the current level.

Failure semantics (deliberate, small):
- A tool node that fails after its ``retries``:
  - ``optional=False`` → the whole workflow aborts with status "error".
  - ``optional=True``  → ``outputs[id]`` is set to the sentinel ``"__failed__"``
    and downstream CONTINUES — condition nodes can branch on the sentinel.
- Conditions are declarative (``when_path``/``equals``) — never ``eval``;
  specs are model-produced untrusted input.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from ..core.errors import WorkflowValidationError
from ..tool import ToolDispatcher, ToolRegistry
from ..utils import populate_template
from .graph import Graph, topological_levels, validate_workflow
from .schema import NODE_CONDITION, NODE_TOOL, WorkflowSpec
from .store import WorkflowState, WorkflowStore

logger = logging.getLogger(__name__)

#: Sentinel written into ``outputs`` when an optional node failed downstream
#: may branch on it with a condition node.
FAILED_SENTINEL = "__failed__"

_MISSING = object()


def _resolve_path(state: dict, path: str) -> Any:
    """Resolve a dot path ("outputs.fetch") against the workflow state."""
    current: Any = state
    for part in path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return _MISSING
    return current


@dataclass
class WorkflowResult:
    workflow_id: str
    status: str  # "success" | "error"
    outputs: dict = field(default_factory=dict)
    node_timings: dict[str, float] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)


class WorkflowEngine:
    """Executes a validated WorkflowSpec (or a compiled Graph) level by level."""

    def __init__(
        self,
        registry: ToolRegistry,
        dispatcher: ToolDispatcher | None = None,
        max_workers: int = 4,
        checkpoint: WorkflowStore | None = None,
    ):
        self.registry = registry
        self.dispatcher = dispatcher if dispatcher is not None else ToolDispatcher(registry)
        self.max_workers = max_workers
        self.checkpoint = checkpoint

    # ------------------------------------------------------------------

    def run(
        self,
        graph_or_spec: Graph | WorkflowSpec,
        inputs: dict | None = None,
        resume: WorkflowState | None = None,
    ) -> WorkflowResult:
        spec = graph_or_spec.to_spec() if isinstance(graph_or_spec, Graph) else graph_or_spec

        errors = validate_workflow(spec, registry=self.registry)
        if errors:
            raise WorkflowValidationError("; ".join(errors))
        levels = topological_levels(spec, registry=self.registry)

        # Resume (M6.3): outputs/completed come from the snapshot; completed
        # nodes are NOT re-executed — their results already live in outputs.
        outputs: dict[str, Any] = dict(resume.outputs) if resume else {}
        completed: set[str] = set(resume.completed) if resume else set()
        state = {"inputs": dict(inputs or {}), "outputs": outputs}

        status = "success"
        node_errors: dict[str, str] = {}
        timings: dict[str, float] = {}

        pool = ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix="wf-node")
        try:
            for level in levels:
                ready = [nid for nid in level if nid not in completed]
                if not ready:
                    continue

                # 1. Condition nodes first: inline, deterministic, cheap.
                for nid in ready:
                    node = spec.node(nid)
                    if node is None or node.type != NODE_CONDITION:
                        continue
                    start = time.perf_counter()
                    try:
                        chosen = self._evaluate_condition(node, state)
                    except Exception as e:
                        node_errors[nid] = f"{type(e).__name__}: {e}"
                        status = "error"
                        break  # abort this level; outer loop stops on error
                    outputs[nid] = chosen  # the decision itself is the output
                    completed.add(nid)
                    timings[nid] = time.perf_counter() - start

                if status == "error":
                    break

                # 2. Tool nodes: concurrent within the level.
                tool_nodes = [
                    spec.node(nid) for nid in ready
                    if nid not in completed and spec.node(nid).type == NODE_TOOL
                ]
                futures = {
                    pool.submit(self._run_tool_node, node, state): node
                    for node in tool_nodes
                }
                abort = False
                for future, node in futures.items():
                    start = time.perf_counter()
                    try:
                        result = future.result()
                    except Exception as e:
                        # Retries exhausted.
                        node_errors[node.id] = f"{type(e).__name__}: {e}"
                        if node.optional:
                            outputs[node.id] = FAILED_SENTINEL  # downstream may branch on it
                            completed.add(node.id)
                            timings[node.id] = time.perf_counter() - start
                            continue
                        status = "error"
                        abort = True
                        break
                    outputs[node.id] = result
                    completed.add(node.id)
                    timings[node.id] = time.perf_counter() - start

                if self.checkpoint is not None:
                    self.checkpoint.save(spec, outputs, completed, status)
                if abort:
                    status = "error"
                    break
        finally:
            pool.shutdown(wait=True)

        if status == "error" and self.checkpoint is not None:
            self.checkpoint.save(spec, outputs, completed, status)

        return WorkflowResult(
            workflow_id=spec.id,
            status=status,
            outputs=outputs,
            node_timings=timings,
            errors=node_errors,
        )

    # ------------------------------------------------------------------
    # Node execution
    # ------------------------------------------------------------------

    def _run_tool_node(self, node, state: dict) -> Any:
        """Dispatch one tool node with retries (retries=0 → single attempt)."""
        last_error: Exception | None = None
        for attempt in range(node.retries + 1):
            try:
                arguments = {
                    key: populate_template(
                        value,
                        {"outputs": state["outputs"], "inputs": state["inputs"]},
                    )
                    for key, value in node.arguments.items()
                }
                result = self.dispatcher.dispatch(
                    node.tool_name, arguments, call_id=f"{node.id}-a{attempt}"
                )
                if result.error is not None:
                    raise result.error
                return result.output
            except Exception as e:
                last_error = e
                if attempt < node.retries:
                    time.sleep(0.5 * (attempt + 1))
        assert last_error is not None
        raise last_error

    @staticmethod
    def _evaluate_condition(node, state: dict) -> str:
        value = _resolve_path(state, node.when_path)
        if value is _MISSING:
            value = ""
        match = str(value).strip() == str(node.equals)
        return node.then if match else node.otherwise
