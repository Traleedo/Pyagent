"""Bridge: MCP tool descriptors become ordinary PyAgent Tools.

Once wrapped, an MCP tool is indistinguishable from any local tool to the
runtime: it registers into ``ToolRegistry``, its arguments are validated by
the standard schema validation, and model-requested calls pass through the
same permission gate as every other tool. No special-casing downstream.

Mapping notes:

- Tool names must be Python identifiers (Tool contract), so MCP names like
  ``read_file.http`` are sanitized; the original wire name is kept for the
  ``tools/call`` request.
- JSON Schema types are flattened to a single PyAgent type (the model
  adapters generate single-type OpenAI schemas). ``null`` in a type list
  becomes ``nullable``; unknown types fall back to ``any``.
- Server-reported tool errors (``isError: true``) raise ``McpRemoteToolError``
  inside ``forward`` — the executor wraps it, and the error text flows back
  to the model through the normal feedback channel.
"""

from __future__ import annotations

import re

from ...tool.registry import ToolRegistry
from ...tool.tool import Tool
from .contract import (
    McpError,
    McpRemoteToolError,
    McpToolDescriptor,
    McpTransport,
)

# JSON Schema type -> PyAgent AUTHORIZED_TYPES entry.
_TYPE_MAP = {
    "string": "string",
    "integer": "integer",
    "number": "number",
    "boolean": "boolean",
    "array": "array",
    "object": "object",
    "null": "null",
}


def sanitize_tool_name(name: str, prefix: str = "") -> str:
    """Turn a wire tool name into a valid Python identifier.

    The registry keys tools by name and the Tool contract requires
    identifiers, so "read_file.http" becomes "read_file_http". Pass
    ``name_prefix`` when connecting several servers whose tool names
    might collide (it is sanitized the same way).
    """
    raw = f"{prefix}{name}" if prefix else name
    cleaned = re.sub(r"\W", "_", raw)
    if not cleaned:
        cleaned = "mcp_tool"
    if cleaned[0].isdigit():
        cleaned = f"_{cleaned}"
    return cleaned


def json_schema_to_inputs(schema: dict) -> dict[str, dict]:
    """Convert a tool's JSON Schema into the PyAgent ``inputs`` contract.

    Every property becomes one input with the mandatory ``type`` and
    ``description`` keys; properties absent from ``required`` are optional.
    List types keep the first non-null member (marked ``nullable`` when
    null was present) to stay compatible with the OpenAI schema generators.
    """
    properties = schema.get("properties") if isinstance(schema, dict) else None
    if not isinstance(properties, dict):
        return {}
    required = set(schema.get("required") or [])

    inputs: dict[str, dict] = {}
    for prop_name, prop_spec in properties.items():
        prop_spec = prop_spec if isinstance(prop_spec, dict) else {}
        json_type = prop_spec.get("type")
        nullable = False
        if isinstance(json_type, list):
            nullable = "null" in json_type
            mapped = [_TYPE_MAP.get(t) for t in json_type if _TYPE_MAP.get(t) not in (None, "null")]
            json_type = mapped[0] if mapped else None
        mapped_type = _TYPE_MAP.get(json_type) if isinstance(json_type, str) else None
        if mapped_type is None:
            mapped_type = "any"
        description = prop_spec.get("description") or prop_spec.get("title") or (
            f"JSON Schema: {prop_spec}" if prop_spec else ""
        )
        inputs[str(prop_name)] = {
            "type": mapped_type,
            "description": str(description),
            "optional": prop_name not in required,
        }
        if nullable:
            inputs[str(prop_name)]["nullable"] = True
    return inputs


class McpTool(Tool):
    """A remote MCP tool exposed as a first-class PyAgent Tool."""

    # forward(**kwargs) is generic; the per-tool contract lives in the
    # JSON Schema-derived ``inputs`` instance attribute instead.
    skip_forward_signature_validation = True
    output_type = "string"

    def __init__(self, descriptor: McpToolDescriptor, transport: McpTransport, name_prefix: str = ""):
        super().__init__()
        self._descriptor = descriptor
        self._transport = transport
        self._remote_name = descriptor.name
        self.name = sanitize_tool_name(descriptor.name, name_prefix)
        self.description = descriptor.description or (
            f"Remote MCP tool '{descriptor.name}' (server provided no description)."
        )
        self.inputs = json_schema_to_inputs(descriptor.input_schema)

    def forward(self, **kwargs) -> str:
        result = self._transport.call_tool(self._remote_name, kwargs)
        if result.is_error:
            raise McpRemoteToolError(
                f"MCP tool '{self._remote_name}' reported an error: {result.to_text()}"
            )
        return result.to_text()


def register_mcp_server(
    registry: ToolRegistry,
    transport: McpTransport,
    name_prefix: str = "",
) -> list[McpTool]:
    """Initialize ``transport``, wrap every advertised tool, register it.

    Returns the registered tools. Raises ``McpError`` subtypes for transport
    failures and ``ToolDefinitionError`` on name collisions (use
    ``name_prefix`` when two servers expose the same tool name). The caller
    owns ``transport``'s lifecycle: use it as a context manager or call
    ``close()`` when the server is no longer needed.
    """
    transport.initialize()
    descriptors = transport.list_tools()
    tools = [McpTool(descriptor, transport, name_prefix) for descriptor in descriptors]
    registry.register_tools(tools)
    return tools
