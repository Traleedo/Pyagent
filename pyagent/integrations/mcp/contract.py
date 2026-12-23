"""PyAgent-owned MCP contract: the stable core of the integration.

This module is deliberately free of any third-party imports. It defines:

- the wire-level data model PyAgent speaks (descriptors, content blocks,
  call results, server info);
- the transport interface every backend implements (``McpTransport``);
- the error hierarchy callers can rely on.

Two backends live behind this contract:

- ``jsonrpc_client.StdioMcpTransport`` — self-written JSON-RPC 2.0 over
  stdio, zero dependencies, always available;
- ``sdk_client.SdkStdioTransport`` — adapter for the official ``mcp``
  package, optional (``pip install pyagent[mcp]``), import-guarded.

Upstream SDK releases can only ever touch the adapter file; the contract
here is versioned by PyAgent, not by the MCP SDK.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from ...core.errors import PyAgentError

# Protocol revision this client proposes during the ``initialize`` handshake.
# The server answers with the revision it will actually use; per spec the
# negotiation makes additive spec changes non-breaking, so we accept whatever
# comes back and surface it in McpServerInfo instead of hard-failing.
MCP_PROTOCOL_VERSION = "2025-06-18"

# JSON-RPC standard error codes we may surface verbatim.
JSONRPC_PARSE_ERROR = -32700
JSONRPC_METHOD_NOT_FOUND = -32601


class McpError(PyAgentError):
    """Base class for every MCP integration failure."""


class McpDependencyError(McpError):
    """The optional official SDK backend was requested but ``mcp`` is not installed."""


class McpConnectionError(McpError):
    """The MCP server process could not be started or closed the pipe early."""


class McpTimeoutError(McpError):
    """The server did not answer a request within the allotted timeout."""


class McpProtocolError(McpError):
    """The server answered with a JSON-RPC error response (or garbage)."""

    def __init__(self, message: str, code: int | None = None, data: Any = None):
        super().__init__(message)
        self.code = code
        self.data = data


class McpRemoteToolError(McpError):
    """The server executed the tool but reported ``isError: true``.

    Raised by the tool bridge (not the transport) so the runtime feeds the
    server's message back to the model through the normal error channel.
    """


@dataclass
class McpServerInfo:
    """What the server declared during ``initialize``."""

    server_name: str
    server_version: str = ""
    protocol_version: str = ""

    def dict(self) -> dict:
        return {
            "server_name": self.server_name,
            "server_version": self.server_version,
            "protocol_version": self.protocol_version,
        }


@dataclass
class McpToolDescriptor:
    """One tool advertised by ``tools/list`` (wire: ``inputSchema``)."""

    name: str
    description: str = ""
    input_schema: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict) -> "McpToolDescriptor":
        if not isinstance(data, dict) or not data.get("name"):
            raise McpProtocolError(f"tools/list returned a tool without a name: {data!r}")
        schema = data.get("inputSchema")
        return cls(
            name=str(data["name"]),
            description=str(data.get("description") or ""),
            input_schema=schema if isinstance(schema, dict) else {},
        )

    def dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }


@dataclass
class McpContent:
    """One content block of a tool result (text/image/audio/resource/...).

    Binary payloads are kept out of ``to_text()`` on purpose — tool output
    flows into the context engine, and megabytes of base64 would blow the
    token budget.
    """

    type: str = "text"
    text: str | None = None
    data: str | None = None  # base64, when applicable
    mime_type: str | None = None
    uri: str | None = None

    @classmethod
    def from_dict(cls, block: Any) -> "McpContent":
        if not isinstance(block, dict):
            return cls(type="text", text=str(block))
        return cls(
            type=str(block.get("type") or "text"),
            text=block.get("text"),
            data=block.get("data"),
            mime_type=block.get("mimeType") or block.get("mime_type"),
            uri=block.get("uri") or (block.get("resource") or {}).get("uri"),
        )

    def to_text(self) -> str:
        if self.type == "text" and self.text is not None:
            return self.text
        if self.type in ("image", "audio") and self.data is not None:
            approx_kb = max(1, len(self.data) * 3 // 4 // 1024)
            mime = self.mime_type or "unknown"
            return f"[{self.type} content: {mime}, ~{approx_kb} KB binary payload omitted]"
        if self.uri:
            return f"[{self.type} content: {self.uri}]"
        return f"[{self.type} content]"


@dataclass
class McpCallResult:
    """Faithful ``tools/call`` result: what the server executed and reported."""

    content: list[McpContent] = field(default_factory=list)
    is_error: bool = False

    @classmethod
    def from_dict(cls, result: dict) -> "McpCallResult":
        blocks = result.get("content") or []
        return cls(
            content=[McpContent.from_dict(b) for b in blocks],
            is_error=bool(result.get("isError", False)),
        )

    def to_text(self) -> str:
        """Flatten content blocks into one model-safe string."""
        if not self.content:
            return "(empty result)"
        return "\n".join(block.to_text() for block in self.content)


class McpTransport(ABC):
    """Interface every MCP backend implements.

    Sync by design: the PyAgent runtime is thread-based, and backends that
    are asynchronous internally (the official SDK) bridge to a private event
    loop inside their own adapter. Callers never see asyncio.

    Lifecycle: ``initialize()`` before use (``register_mcp_server`` does it
    for you), ``close()`` when done. ``close`` must be idempotent.
    """

    @abstractmethod
    def initialize(self) -> McpServerInfo:
        """Perform the MCP ``initialize`` handshake. Idempotent."""

    @abstractmethod
    def list_tools(self) -> list[McpToolDescriptor]:
        """All tools the server advertises, following pagination."""

    @abstractmethod
    def call_tool(self, name: str, arguments: dict | None) -> McpCallResult:
        """Execute a remote tool. Returns the result; ``is_error`` is NOT
        raised here — the tool bridge decides the error policy."""

    @abstractmethod
    def close(self) -> None:
        """Terminate the server connection. Idempotent."""

    def __enter__(self) -> "McpTransport":
        self.initialize()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
