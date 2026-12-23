"""The Planner (M6.4): turns a natural-language task into a validated WorkflowSpec.

Contract: the model sees the registry's tool catalog and the workflow JSON
format, produces JSON, and the result is parsed, compiled and VALIDATED with
the M6.1 validator (tool whitelist, cycles, dangling refs, node cap). Every
failure is fed back into the next attempt with the exact error text — the
same generate→check→bounce loop as the agent's error feedback (M1). Retries
exhausted → :class:`WorkflowValidationError`.

Security stance: the spec is model-produced UNTRUSTED input. Conditions are
declarative (no eval), tool names are checked against the registry whitelist,
and the node count is capped. Jinja rendering of ``arguments`` happens in the
engine against internal state only.
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any

from .core.errors import WorkflowValidationError
from .context.tokens import content_text
from .model.schema import ChatMessage, MessageRole
from .tool import ToolRegistry
from .workflow import WorkflowSpec, validate_workflow

logger = logging.getLogger(__name__)

_PLANNER_TEMPLATE = """You are a workflow planner. Convert the user's task into a JSON workflow definition that a workflow engine will execute step by step.

## Available tools (tool_name MUST be one of these exact names)
@@TOOL_LIST@@

## Output format
Return ONE JSON object — no markdown fences, no commentary — exactly this shape:

{
  "id": "short-kebab-id",
  "name": "Short name",
  "entry": "first-node-id",
  "nodes": [
    {"id": "node-1", "type": "tool", "tool_name": "one-of-the-tools",
     "arguments": {"arg": "value or {{ outputs.node-1 }}"},
     "next": ["node-2"], "retries": 0, "optional": false},
    {"id": "node-2", "type": "condition",
     "when_path": "outputs.node-1", "equals": "expected value",
     "then": "node-3", "otherwise": "node-4"}
  ]
}

## Rules
- "entry" must be the id of the first node to run; the graph must be acyclic.
- "arguments" values may reference an earlier node's result with the jinja
  expression {{ outputs.<node-id> }}.
- Condition nodes compare a state path ("outputs.<node-id>") against a literal
  string in "equals", then route to "then" or "otherwise" (both required).
- Inside "arguments" templates you may use these jinja filters ONLY: trim,
  length, upper, lower, splitlines (e.g. {{ outputs.list | splitlines | length }}).
- At most @@MAX_NODES@@ nodes. Use ONLY the listed tool_name values.
- Every node must be reachable from entry.

## Task
@@TASK@@
"""

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def _extract_json(text: str) -> Any:
    """Pull the first JSON object out of a (possibly fenced) planner reply."""
    text = text.strip()
    fence = _JSON_FENCE_RE.search(text)
    if fence:
        text = fence.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("no JSON object found in the planner reply")
    return json.loads(text[start : end + 1])


def plan_workflow(
    model,
    task: str,
    registry: ToolRegistry,
    *,
    workflow_id: str | None = None,
    max_retries: int = 2,
    max_nodes: int = 12,
) -> WorkflowSpec:
    """Plan a validated WorkflowSpec for ``task`` over ``registry``'s tools."""
    tool_lines = []
    for tool in registry:
        args = ", ".join(tool.inputs.keys()) or "no arguments"
        tool_lines.append(f"- {tool.name}: {tool.description} (arguments: {args})")

    base_prompt = (
        _PLANNER_TEMPLATE
        .replace("@@TOOL_LIST@@", "\n".join(tool_lines))
        .replace("@@MAX_NODES@@", str(max_nodes))
        .replace("@@TASK@@", task)
    )
    workflow_id = workflow_id or f"planned-{int(time.time())}"

    feedback = ""
    last_errors: list[str] = []
    attempts = max_retries + 1
    for attempt in range(1, attempts + 1):
        prompt = base_prompt
        if feedback:
            prompt += (
                "\n\n## Your previous attempt was INVALID. Fix these exact problems:\n- "
                + "\n- ".join(last_errors)
            )
        messages = [ChatMessage(role=MessageRole.USER, content=prompt)]
        response = model.generate(messages)

        try:
            data = _extract_json(content_text(response.content))
            nodes = data.get("nodes", [])
            if not isinstance(nodes, list) or len(nodes) > max_nodes:
                raise ValueError(f"too many nodes ({len(nodes) if isinstance(nodes, list) else '?'} > {max_nodes})")
            spec = WorkflowSpec.from_dict(data)
            spec.id = workflow_id
            problems = validate_workflow(spec, registry=registry)
            if problems:
                raise ValueError("; ".join(problems))
            logger.info("Planner produced a valid workflow on attempt %d (%d nodes).", attempt, len(spec.nodes))
            return spec
        except (ValueError, KeyError, TypeError) as e:
            feedback = f"{type(e).__name__}: {e}"
            last_errors = [str(e)]
            logger.info("Planner attempt %d/%d invalid: %s", attempt, attempts, feedback)

    raise WorkflowValidationError(
        f"Planner could not produce a valid workflow after {attempts} attempts. "
        f"Last problems: {'; '.join(last_errors)}"
    )
