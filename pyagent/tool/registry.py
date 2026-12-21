from __future__ import annotations

from typing import Iterator

from ..core.errors import ToolDefinitionError
from .tool import Tool


def tool_to_schema(tool: Tool) -> dict:
    """OpenAI-compatible function schema for a Tool.

    NOTE: the OpenAI adapter (model/models.py) has its own conversion for the
    same format — the model layer must not import the tool layer, so the two
    implementations live apart by design. tests/test_tool_runtime.py asserts
    they stay byte-identical.
    """
    properties: dict = {}
    required: list[str] = []
    for arg_name, arg_spec in tool.inputs.items():
        properties[arg_name] = {
            "type": arg_spec["type"],
            "description": arg_spec.get("description", ""),
        }
        if not (arg_spec.get("optional") or arg_spec.get("nullable")):
            required.append(arg_name)

    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description or "",
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


class ToolRegistry:
    """Tool registration and discovery: the single tool store (M2).

    The agent's ``self.tools`` mapping is this registry's live view, so prompt
    rendering, dispatch and schema generation all read the same source.
    """

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ToolDefinitionError(
                f"Tool '{tool.name}' is already registered. Tool names must be unique."
            )
        self._tools[tool.name] = tool

    def register_tools(self, tools: list[Tool]) -> None:
        for tool in tools:
            self.register(tool)

    def get(self, name: str) -> Tool | None:
        """Return the registered tool, or None if the name is unknown."""
        return self._tools.get(name)

    def get_tool_schemas(self) -> list[dict]:
        """OpenAI-compatible schemas for every registered tool."""
        return [tool_to_schema(tool) for tool in self._tools.values()]

    @property
    def tools(self) -> dict[str, Tool]:
        """Live name -> Tool mapping (the store itself, not a copy)."""
        return self._tools

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def __iter__(self) -> Iterator[Tool]:
        return iter(self._tools.values())
