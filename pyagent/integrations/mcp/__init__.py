"""MCP (Model Context Protocol) integration — two interchangeable backends
behind one PyAgent-owned contract (M9.2).

Zero-dependency path (always available)::

    from pyagent.integrations.mcp import StdioMcpTransport, register_mcp_server

    transport = StdioMcpTransport("python", ["-m", "some_mcp_server"])
    tools = register_mcp_server(registry, transport)
    ...
    transport.close()

Official SDK path (optional, ``pip install pyagent[mcp]``)::

    from pyagent.integrations.mcp import SdkStdioTransport, register_mcp_server

Both backends implement the same ``McpTransport`` interface and can be
swapped without touching any other code.
"""

from .contract import (
    MCP_PROTOCOL_VERSION,
    McpCallResult,
    McpContent,
    McpError,
    McpConnectionError,
    McpDependencyError,
    McpProtocolError,
    McpRemoteToolError,
    McpServerInfo,
    McpTimeoutError,
    McpToolDescriptor,
    McpTransport,
)
from .jsonrpc_client import StdioMcpTransport
from .sdk_client import SdkStdioTransport
from .tools import McpTool, json_schema_to_inputs, register_mcp_server, sanitize_tool_name

__all__ = [
    "MCP_PROTOCOL_VERSION",
    "McpCallResult",
    "McpContent",
    "McpError",
    "McpConnectionError",
    "McpDependencyError",
    "McpProtocolError",
    "McpRemoteToolError",
    "McpServerInfo",
    "McpTimeoutError",
    "McpToolDescriptor",
    "McpTransport",
    "McpTool",
    "StdioMcpTransport",
    "SdkStdioTransport",
    "json_schema_to_inputs",
    "register_mcp_server",
    "sanitize_tool_name",
]
