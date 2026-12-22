from __future__ import annotations

from typing import Any

from ..utils import _get_json_schema_type
from .tool import Tool


def validate_tool_arguments(tool: Tool, arguments: Any) -> None:
    """Validate model-supplied (untrusted) arguments against a tool's schema.

    Raises ValueError (missing/unknown keys) or TypeError (wrong types) —
    both map to AgentToolCallError, i.e. model-caused feedback.
    """

    if isinstance(arguments, dict):
        for key, value in arguments.items():
            if key not in tool.inputs:
                raise ValueError(f"Argument {key} is not in the tool's input schema")

            actual_type = _get_json_schema_type(type(value))["type"]
            expected_type = tool.inputs[key]["type"]
            expected_type_is_nullable = tool.inputs[key].get("nullable", False)

            # Type is valid if it matches, is "any", or is null for nullable parameters
            if (
                (actual_type != expected_type if isinstance(expected_type, str) else actual_type not in expected_type)
                and expected_type != "any"
                and not (actual_type == "null" and expected_type_is_nullable)
            ):
                if actual_type == "integer" and expected_type == "number":
                    continue
                raise TypeError(f"Argument {key} has type '{actual_type}' but should be '{tool.inputs[key]['type']}'")

        for key, schema in tool.inputs.items():
            # "Not required" = optional OR nullable — MUST match the schema
            # generators (tool_to_schema / _convert_tool_to_schema), which
            # treat both flags as "excluded from required". Otherwise the
            # model is told an arg is optional, omits it, and gets rejected.
            key_is_optional = schema.get("nullable", False) or schema.get("optional", False)
            if key not in arguments and not key_is_optional:
                raise ValueError(f"Argument {key} is required")
        return None
    else:
        if not tool.inputs:
            # No-argument tool: any positional payload is a schema violation,
            # reported as a validation error instead of crashing on inputs[0].
            raise ValueError(f"Tool '{tool.name}' takes no arguments, got a positional argument: {arguments!r}")
        expected_type = list(tool.inputs.values())[0]["type"]
        if _get_json_schema_type(type(arguments))["type"] != expected_type and not expected_type == "any":
            raise TypeError(f"Argument has type '{type(arguments).__name__}' but should be '{expected_type}'")
