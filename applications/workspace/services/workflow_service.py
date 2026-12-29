"""Workflow service: definitions → instances (frozen snapshots) → executions.

Extends the framework's M6 workflow ideas (level scheduling, declarative
conditions, snapshot-per-node persistence, resume-without-replay) with the
node vocabulary the workbench UI needs — WITHOUT touching pyagent/:

    start · end · agent (real WorkspaceAgent) · tool (real ToolDispatcher)
    llm (direct model call) · condition · router · transform (jinja via
    pyagent render_state_template) · human_input (pause → resume)

Graph document (definitions.graph)::

    {"nodes": [{"id", "type", "x", "y", "config", "next": [ids]}],
     "viewport": {...}}

Instances FREEZE the graph at creation (definition edits never mutate
existing instances); executions persist per-node state + a replayable event
log (persist BEFORE publish, same contract as chat).

Execution semantics:
- Kahn levels; nodes of one level run concurrently (thread pool).
- condition/router re-route: the chosen target must be one of node.next.
- optional nodes: config.optional → failure yields sentinel "__failed__",
  downstream continues (branchable via condition); otherwise the execution
  fails at that node.
- stop: flag checked at node boundaries → status=interrupted, resumable
  (completed nodes are skipped, their outputs live in the snapshot).
- human_input: the executor blocks; POST /input unblocks it.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from pyagent.tool import ToolDispatcher
from pyagent.utils import render_state_template

from ..events import (
    Event,
    EventBroker,
    INPUT_RECEIVED,
    NODE_COMPLETED,
    NODE_FAILED,
    NODE_SKIPPED,
    NODE_STARTED,
    RUN_INTERRUPTED,
    STREAM_CLOSED,
    WAITING_INPUT,
    WORKFLOW_COMPLETED,
    WORKFLOW_FAILED,
    WORKFLOW_STARTED,
    execution_channel,
)
from ..store import WorkspaceStore
from .agent_factory import AgentFactory

FAILED_SENTINEL = "__failed__"

NODE_TYPES = {"start", "end", "agent", "tool", "llm", "condition", "router", "transform", "human_input"}


class WorkflowError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# compile + validate (pure functions over the graph document)
# ---------------------------------------------------------------------------

def compile_graph(graph: dict) -> dict:
    """Validate and index a graph document. Returns
    ``{"nodes", "entry", "levels", "errors"}`` — errors empty means runnable."""
    errors: list[str] = []
    nodes: dict[str, dict] = {}

    for node in graph.get("nodes", []):
        nid = node.get("id")
        if not nid:
            errors.append("存在缺少 id 的节点")
            continue
        if nid in nodes:
            errors.append(f"节点 id 重复: {nid!r}")
            continue
        nodes[nid] = node
        if node.get("type") not in NODE_TYPES:
            errors.append(f"节点 {nid!r} 类型未知: {node.get('type')!r}")

    for nid, node in nodes.items():
        for target in node.get("next", []):
            if target not in nodes:
                errors.append(f"节点 {nid!r} 连接到不存在的节点 {target!r}")
        config = node.get("config") or {}
        ntype = node.get("type")
        if ntype == "tool" and not config.get("tool_name"):
            errors.append(f"工具节点 {nid!r} 未选择工具")
        if ntype == "condition":
            if not config.get("when_path"):
                errors.append(f"条件节点 {nid!r} 缺少 when_path")
            for key in ("then", "otherwise"):
                target = config.get(key)
                if not target or target not in nodes:
                    errors.append(f"条件节点 {nid!r} 的 {key} 目标无效: {target!r}")
        if ntype == "router":
            if not config.get("when_path"):
                errors.append(f"路由节点 {nid!r} 缺少 when_path")
            for route in config.get("routes", []):
                target = route.get("target")
                if not target or target not in nodes:
                    errors.append(f"路由节点 {nid!r} 存在无效目标: {target!r}")
            if config.get("fallback") and config["fallback"] not in nodes:
                errors.append(f"路由节点 {nid!r} 的 fallback 无效: {config['fallback']!r}")
        if ntype == "agent" and not config.get("task"):
            errors.append(f"Agent 节点 {nid!r} 缺少 task 模板")
        if ntype == "llm" and not config.get("prompt"):
            errors.append(f"LLM 节点 {nid!r} 缺少 prompt")

    starts = [nid for nid, n in nodes.items() if n.get("type") == "start"]
    if len(starts) != 1:
        errors.append(f"需要恰好 1 个 Start 节点，当前 {len(starts)} 个")
    entry = starts[0] if starts else (next(iter(nodes), ""))

    if not errors:
        # reachability from entry
        reached: set[str] = set()
        queue = deque([entry])
        while queue:
            nid = queue.popleft()
            if nid in reached:
                continue
            reached.add(nid)
            for target in nodes[nid].get("next", []):
                if target in nodes:
                    queue.append(target)
        unreachable = sorted(set(nodes) - reached)
        if unreachable:
            errors.append(f"存在从 Start 不可达的节点: {unreachable}")

        # cycle detection (Kahn)
        indegree = {nid: 0 for nid in nodes}
        succ: dict[str, list[str]] = defaultdict(list)
        for node in nodes.values():
            for target in node.get("next", []):
                succ[node["id"]].append(target)
                indegree[target] += 1
        current = deque(nid for nid, deg in indegree.items() if deg == 0)
        visited = 0
        levels: list[list[str]] = []
        while current:
            levels.append(sorted(current))
            nxt: list[str] = []
            for nid in current:
                for target in succ[nid]:
                    indegree[target] -= 1
                    if indegree[target] == 0:
                        nxt.append(target)
            current = nxt
            visited += len(levels[-1])
        if visited < len(nodes):
            cyclic = sorted(nid for nid, deg in indegree.items() if deg > 0)
            errors.append(f"检测到环，涉及节点: {cyclic}")
    else:
        levels = []

    return {"nodes": nodes, "entry": entry, "levels": levels, "errors": errors}


def _resolve_path(state: dict, path: str) -> Any:
    current: Any = state
    for part in (path or "").split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return None
    return current


def _render(value: Any, state: dict) -> Any:
    if isinstance(value, str):
        return render_state_template(value, state)
    if isinstance(value, dict):
        return {k: _render(v, state) for k, v in value.items()}
    return value


def _effective_next(node: dict, state: dict) -> list[str]:
    """Successors after condition/router decisions (all nexts otherwise)."""
    config = node.get("config") or {}
    if node["type"] == "condition":
        return [config.get("then") or config.get("otherwise")]
    if node["type"] == "router":
        value = str(_resolve_path(state, config.get("when_path")) or "").strip()
        for route in config.get("routes", []):
            if str(route.get("equals", "")).strip() == value:
                return [route["target"]]
        if config.get("fallback"):
            return [config["fallback"]]
        return node.get("next", [])
    return node.get("next", [])


# ---------------------------------------------------------------------------
# execution handle
# ---------------------------------------------------------------------------

@dataclass
class ExecutionHandle:
    execution_id: str
    instance_id: str
    workspace_id: str
    graph: dict
    thread: threading.Thread
    stop_flag: threading.Event = field(default_factory=threading.Event)
    input_event: threading.Event = field(default_factory=threading.Event)
    input_value: Any = None


class WorkflowService:
    def __init__(self, store: WorkspaceStore, broker: EventBroker,
                 agent_factory: AgentFactory = None, plugin_service=None):
        self.store = store
        self.broker = broker
        self.agent_factory = agent_factory
        self.plugin_service = plugin_service
        self._lock = threading.Lock()
        self._handles: dict[str, ExecutionHandle] = {}

    def plugin_registry(self, workspace_id: str):
        workspace = self.store.get_workspace(workspace_id)
        if workspace is None or self.plugin_service is None:
            from pyagent.tool import ToolRegistry

            return ToolRegistry()
        return self.plugin_service.master_registry(workspace_id, workspace["root_path"])

    # ------------------------------------------------------------------
    # instances (frozen snapshots)
    # ------------------------------------------------------------------

    def create_instance(self, definition_id: str, name: str | None = None,
                        params: dict | None = None) -> dict:
        definition = self.store.get_definition(definition_id)
        if definition is None:
            raise WorkflowError("工作流定义不存在")
        snapshot = {
            "graph": definition["graph"],
            "variables": definition["variables"],
            "name": definition["name"],
            "version": definition["version"],
        }
        return self.store.create_instance(
            definition["workspace_id"], snapshot,
            name=name or f"{definition['name']} 实例",
            definition_id=definition_id, params=params or {},
        )

    # ------------------------------------------------------------------
    # runs
    # ------------------------------------------------------------------

    def start_run(self, instance_id: str, inputs: dict | None = None) -> dict:
        instance = self.store.get_instance(instance_id)
        if instance is None:
            raise WorkflowError("工作流实例不存在")
        execution = self.store.create_execution(instance_id, instance["workspace_id"],
                                                inputs=dict(inputs or {}))
        handle = self._launch(execution, instance, resume=False)
        self.store.update_instance(instance_id, status="running")
        return {"execution_id": execution["execution_id"], "run_id": handle.execution_id}

    def resume(self, execution_id: str) -> dict:
        execution = self.store.get_execution(execution_id)
        if execution is None:
            raise WorkflowError("执行记录不存在")
        if execution["status"] not in ("interrupted", "error", "waiting_input"):
            raise WorkflowError(f"状态为 {execution['status']} 的执行不可恢复")
        instance = self.store.get_instance(execution["instance_id"])
        handle = self._launch(execution, instance, resume=True)
        return {"execution_id": execution_id}

    def provide_input(self, execution_id: str, value: Any) -> dict:
        handle = self._handles.get(execution_id)
        if handle is None or not handle.thread.is_alive():
            raise WorkflowError("执行不在等待输入状态")
        handle.input_value = value
        handle.input_event.set()
        self._persist_event(handle, INPUT_RECEIVED, {"preview": str(value)[:200]})
        return {"received": True}

    def stop(self, execution_id: str) -> dict:
        handle = self._handles.get(execution_id)
        if handle is None or not handle.thread.is_alive():
            return {"stopped": False, "reason": "no active execution"}
        handle.stop_flag.set()
        handle.input_event.set()  # unblock human_input waits
        return {"stopped": True}

    def shutdown(self) -> None:
        """Stop every live execution (app shutdown / test teardown)."""
        for execution_id in list(self._handles):
            self.stop(execution_id)
        deadline = time.time() + 3
        for handle in list(self._handles.values()):
            while handle.thread.is_alive() and time.time() < deadline:
                handle.thread.join(timeout=0.2)

    def active(self, execution_id: str) -> dict | None:
        handle = self._handles.get(execution_id)
        if handle is not None and handle.thread.is_alive():
            return {"started": True}
        return None

    # ------------------------------------------------------------------

    def _launch(self, execution: dict, instance: dict, resume: bool) -> ExecutionHandle:
        compiled = compile_graph(instance["definition_snapshot"]["graph"])
        if compiled["errors"]:
            raise WorkflowError("工作流快照无效: " + "; ".join(compiled["errors"]))

        execution_id = execution["execution_id"]
        if resume:
            self.store.update_execution(execution_id, status="running", error_text=None)
        handle = ExecutionHandle(
            execution_id=execution_id,
            instance_id=execution["instance_id"],
            workspace_id=execution["workspace_id"],
            graph=compiled,
            thread=threading.Thread(
                target=self._execute,
                args=(execution, instance, compiled, resume),
                name=f"wf-{execution_id[:8]}",
                daemon=True,
            ),
        )
        with self._lock:
            self._handles[execution_id] = handle
        handle.thread.start()
        return handle

    # ------------------------------------------------------------------
    # the executor (level scheduling + events + snapshot persistence)
    # ------------------------------------------------------------------

    def _execute(self, execution: dict, instance: dict, compiled: dict, resume: bool) -> None:
        execution_id = execution["execution_id"]
        handle = self._handles[execution_id]
        state = {"inputs": dict(execution["inputs"]), "outputs": {}}
        node_states: dict[str, str] = {}
        completed: set[str] = set()
        if resume:
            state["outputs"] = dict(execution["outputs"])
            node_states = dict(execution["node_states"])
            completed = {nid for nid, st in node_states.items() if st in ("success", "skipped")}

        started = time.time()
        self._persist_event(handle, WORKFLOW_STARTED, {
            "instance": instance["name"], "resume": resume,
            "levels": [len(l) for l in compiled["levels"]],
        })

        status = "success"
        error_text = None
        pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="wf-node")
        try:
            for level in compiled["levels"]:
                ready = [nid for nid in level if nid not in completed]
                if not ready:
                    continue
                if handle.stop_flag.is_set():
                    status = "interrupted"
                    break

                # human_input nodes run alone (they block)
                blocking = [nid for nid in ready if compiled["nodes"][nid]["type"] == "human_input"]
                parallel = [nid for nid in ready if nid not in blocking]
                if parallel:
                    futures = {pool.submit(self._run_node, handle, compiled, node_states,
                                           state, completed, nid): nid for nid in parallel}
                    for future, nid in futures.items():
                        future.result()
                for nid in blocking:
                    if handle.stop_flag.is_set():
                        status = "interrupted"
                        break
                    self._run_node(handle, compiled, node_states, state, completed, nid)
                if status == "interrupted":
                    break

                # persist the level snapshot (crash loses at most this level)
                self.store.update_execution(execution_id, node_states=node_states,
                                            outputs=state["outputs"])
        except NodeFailure as e:
            status = "error"
            error_text = e.error_text
        except Exception as e:
            status = "error"
            error_text = f"{type(e).__name__}: {e}"
        finally:
            pool.shutdown(wait=False)

        duration_ms = round((time.time() - started) * 1000, 1)
        timing = {"total_ms": duration_ms, "ended_at": time.time()}

        if status == "success" and error_text is None:
            self.store.update_execution(execution_id, status="success", outputs=state["outputs"],
                                        node_states=node_states, timing=timing)
            self.store.update_instance(handle.instance_id, status="success")
            self._persist_event(handle, WORKFLOW_COMPLETED, {
                "duration_ms": duration_ms,
                "node_states": node_states,
            })
        elif status == "interrupted":
            self.store.update_execution(execution_id, status="interrupted",
                                        outputs=state["outputs"], node_states=node_states,
                                        timing=timing, error_text="interrupted")
            self.store.update_instance(handle.instance_id, status="interrupted")
            self._persist_event(handle, RUN_INTERRUPTED, {"reason": "stopped by user",
                                                          "resumable": True})
        else:
            self.store.update_execution(execution_id, status="error", outputs=state["outputs"],
                                        node_states=node_states, timing=timing,
                                        error_text=error_text)
            self.store.update_instance(handle.instance_id, status="error")
            self._persist_event(handle, WORKFLOW_FAILED, {"error": error_text})

        self._persist_event(handle, STREAM_CLOSED, {"closed_by": status})
        with self._lock:
            self._handles.pop(execution_id, None)

    def _persist_event(self, handle: ExecutionHandle, event_name: str, data: dict) -> None:
        """Persist BEFORE fanout (the on_seq hook runs inside the broker lock),
        so a reconnecting client can replay the exact sequence from the DB."""
        event = Event(event=event_name, execution_id=handle.execution_id, data=data)
        execution_id = handle.execution_id
        self.broker.publish(
            execution_channel(execution_id), event,
            on_seq=lambda seq: self.store.append_execution_event(
                execution_id, seq, event_name, data),
        )

    def _run_node(self, handle: ExecutionHandle, compiled: dict, node_states: dict,
                  state: dict, completed: set[str], node_id: str) -> None:
        node = compiled["nodes"][node_id]
        node_states[node_id] = "running"
        self._persist_event(handle, NODE_STARTED, {
            "node": node_id, "type": node["type"], "config_preview": _config_preview(node),
        })
        start = time.perf_counter()
        try:
            output = _execute_node(self, handle, node, state)
            state["outputs"][node_id] = output
            completed.add(node_id)
            duration_ms = round((time.perf_counter() - start) * 1000, 1)
            node_states[node_id] = "success"
            self._persist_event(handle, NODE_COMPLETED, {
                "node": node_id, "type": node["type"],
                "duration_ms": duration_ms,
                "output_preview": _preview(output),
                "next": _effective_next(node, state),
            })
        except Exception as e:
            duration_ms = round((time.perf_counter() - start) * 1000, 1)
            error_text = f"{type(e).__name__}: {e}"
            if (node.get("config") or {}).get("optional"):
                state["outputs"][node_id] = FAILED_SENTINEL
                completed.add(node_id)
                node_states[node_id] = "skipped"
                self._persist_event(handle, NODE_SKIPPED, {
                    "node": node_id, "type": node["type"],
                    "error": error_text, "duration_ms": duration_ms,
                })
            else:
                node_states[node_id] = "failed"
                self._persist_event(handle, NODE_FAILED, {
                    "node": node_id, "type": node["type"],
                    "error": error_text, "duration_ms": duration_ms,
                })
                raise NodeFailure(node_id, error_text) from e


class NodeFailure(Exception):
    def __init__(self, node_id: str, error_text: str):
        super().__init__(f"节点 {node_id} 失败: {error_text}")
        self.node_id = node_id
        self.error_text = error_text


# ---------------------------------------------------------------------------
# node handlers (all real execution paths)
# ---------------------------------------------------------------------------

def _config_preview(node: dict) -> dict:
    config = node.get("config") or {}
    keys = {
        "tool": ["tool_name", "arguments"],
        "agent": ["task", "agent_name"],
        "llm": ["prompt"],
        "condition": ["when_path", "equals"],
        "router": ["when_path"],
        "transform": ["mappings"],
        "human_input": ["prompt"],
    }.get(node["type"], [])
    return {k: _preview(config.get(k)) for k in keys if k in config}


def _preview(value: Any, limit: int = 300) -> Any:
    text = value if isinstance(value, str) else str(value)
    return text[:limit]


def _execute_service_node(service: "WorkflowService", handle: ExecutionHandle,
                          node: dict, state: dict) -> Any:
    """Instance-method handlers needing the service (agent/llm/human)."""
    config = node.get("config") or {}
    ntype = node["type"]

    if ntype == "agent":
        model = service.agent_factory.model_factory.get(config.get("model_id") or None)
        workspace = service.store.get_workspace(handle.workspace_id)
        agent_row = {
            "agent_id": f"wf-{node['id']}", "updated_at": 0,
            "name": config.get("agent_name") or f"wf_{node['id']}",
            "description": config.get("description") or f"工作流节点 {node['id']} 的执行 Agent",
            "instructions": config.get("instructions") or "",
            "model_id": config.get("model_id"),
            "max_steps": int(config.get("max_steps") or 12),
            "tool_names": config.get("tool_names") or [],
            "worker_ids": [],
            "enable_file_tools": bool(config.get("enable_file_tools")),
            "enable_shell": bool(config.get("enable_shell")),
            "enable_memory": False,
        }
        agent = service.agent_factory.get_agent(agent_row, workspace)
        task = _render(config.get("task", ""), state)
        result = agent.run(task=task, stream=False, reset=True, return_full_result=True)
        return result.output if isinstance(result.output, str) else str(result.output)

    if ntype == "llm":
        model = service.agent_factory.model_factory.get(config.get("model_id") or None)
        from pyagent.model.schema import ChatMessage, MessageRole

        messages = []
        if config.get("system"):
            messages.append(ChatMessage(role=MessageRole.SYSTEM,
                                        content=_render(config["system"], state)))
        messages.append(ChatMessage(role=MessageRole.USER,
                                    content=_render(config.get("prompt", ""), state)))
        response = model.generate(messages)
        return response.content or ""

    if ntype == "human_input":
        handle.input_event.clear()
        service._persist_event(handle, WAITING_INPUT, {
            "node": node["id"], "prompt": _render(config.get("prompt", ""), state),
        })
        service.store.update_execution(handle.execution_id, status="waiting_input")
        while not handle.input_event.wait(timeout=0.5):
            if handle.stop_flag.is_set():
                raise NodeFailure(node["id"], "interrupted while waiting for input")
        service.store.update_execution(handle.execution_id, status="running")
        value = handle.input_value
        handle.input_value = None
        state["outputs"]["__human_input__"] = value
        return value

    raise WorkflowError(f"节点类型 {ntype} 不由 service 处理")


def _execute_node(service: "WorkflowService", handle: ExecutionHandle,
                  node: dict, state: dict) -> Any:
    """Static handlers (start/end/tool/condition/router/transform) + delegate."""
    config = node.get("config") or {}
    ntype = node["type"]

    if ntype == "start":
        return dict(state["inputs"])
    if ntype == "end":
        return "workflow finished"
    if ntype in ("agent", "llm", "human_input"):
        return _execute_service_node(service, handle, node, state)

    if ntype == "tool":
        registry = service.plugin_registry(handle.workspace_id)
        dispatcher = ToolDispatcher(registry)
        arguments = {k: _render(v, state) for k, v in (config.get("arguments") or {}).items()}
        result = dispatcher.dispatch(config["tool_name"], arguments,
                                     call_id=f"wf-{node['id']}")
        if result.error is not None:
            raise result.error
        return result.output

    if ntype == "condition":
        value = _resolve_path(state, config.get("when_path"))
        match = str(value if value is not None else "").strip() == str(config.get("equals", "")).strip()
        return config.get("then") if match else config.get("otherwise")

    if ntype == "router":
        return _effective_next(node, state)[0] if _effective_next(node, state) else None

    if ntype == "transform":
        mappings = config.get("mappings") or {}
        return {k: _render(v, state) for k, v in mappings.items()}

    raise WorkflowError(f"未知节点类型 {ntype}")
