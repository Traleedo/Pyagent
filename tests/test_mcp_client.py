"""MCP integration tests (M9.2).

Strategy: a fake MCP server is spawned as a real subprocess speaking
newline-delimited JSON-RPC 2.0 over stdio, so the self-written transport is
tested end-to-end (handshake, listing, calls, timeouts, dead pipes) without
any network or third-party dependency. The official-SDK transport is tested
only when ``mcp`` is importable; otherwise its install-guard error is
asserted instead.
"""

import sys

import pytest

from pyagent.integrations.mcp import (
    McpConnectionError,
    McpContent,
    McpDependencyError,
    McpProtocolError,
    McpRemoteToolError,
    McpTimeoutError,
    SdkStdioTransport,
    StdioMcpTransport,
    json_schema_to_inputs,
    register_mcp_server,
    sanitize_tool_name,
)
from pyagent.integrations.mcp.contract import MCP_PROTOCOL_VERSION
from pyagent.core.errors import ToolExecutionError
from pyagent.tool.registry import ToolRegistry
from pyagent.tool.validation import validate_tool_arguments

# ------------------------------------------------------------------------- #
# Fake MCP server: exercises the full wire surface we rely on.
# - sends a notification BEFORE the initialize response (drain path)
# - echo/add (happy path), fail_tool (isError), slow_tool (timeout)
# - "weird-name.dotted" (non-identifier wire name, nullable list schema)
# ------------------------------------------------------------------------- #

FAKE_SERVER = r"""
import json, sys, time
sys.stdin.reconfigure(encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8")

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

TOOLS = [
    {"name": "echo", "description": "Echo back the given text.",
     "inputSchema": {"type": "object",
                     "properties": {"text": {"type": "string", "description": "Text to echo."}},
                     "required": ["text"]}},
    {"name": "add", "description": "Add two integers.",
     "inputSchema": {"type": "object",
                     "properties": {"a": {"type": "integer", "description": "First."},
                                    "b": {"type": "integer", "description": "Second."}},
                     "required": ["a", "b"]}},
    {"name": "fail_tool", "description": "Always reports an error.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "slow_tool", "description": "Sleeps before replying.",
     "inputSchema": {"type": "object",
                     "properties": {"seconds": {"type": "number", "description": "Sleep duration."}},
                     "required": ["seconds"]}},
    {"name": "weird-name.dotted", "description": "Name that is not a Python identifier.",
     "inputSchema": {"type": "object",
                     "properties": {"x": {"type": ["integer", "null"], "description": "Number or null."}}}},
]

notification = {"jsonrpc": "2.0", "method": "notifications/message",
                "params": {"data": "hello from fake server"}}

for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    req = json.loads(raw)
    method, rid = req.get("method"), req.get("id")
    if method == "initialize":
        send(notification)  # notification ahead of the response: exercises the drain path
        send({"jsonrpc": "2.0", "id": rid,
              "result": {"protocolVersion": req["params"]["protocolVersion"],
                         "capabilities": {"tools": {}},
                         "serverInfo": {"name": "fake-mcp", "version": "0.1.0"}}})
    elif method == "notifications/initialized":
        pass
    elif method == "tools/list":
        send({"jsonrpc": "2.0", "id": rid, "result": {"tools": TOOLS}})
    elif method == "tools/call":
        name = req["params"]["name"]
        args = req["params"].get("arguments") or {}
        if name == "slow_tool":
            time.sleep(float(args.get("seconds", 2)))
        if name == "fail_tool":
            send({"jsonrpc": "2.0", "id": rid,
                  "result": {"content": [{"type": "text", "text": "boom"}], "isError": True}})
        elif name == "add":
            send({"jsonrpc": "2.0", "id": rid,
                  "result": {"content": [{"type": "text", "text": str(args["a"] + args["b"])}],
                             "isError": False}})
        else:  # echo and the dotted-name tool both echo their single argument
            value = args.get("text", args.get("x"))
            send({"jsonrpc": "2.0", "id": rid,
                  "result": {"content": [{"type": "text", "text": "echo: " + str(value)}],
                             "isError": False}})
    elif rid is not None:
        send({"jsonrpc": "2.0", "id": rid,
              "error": {"code": -32601, "message": "method not found: " + str(method)}})
"""


def make_transport(**overrides) -> StdioMcpTransport:
    kwargs = {
        "request_timeout": 15.0,
        "tool_call_timeout": 5.0,
    }
    kwargs.update(overrides)
    return StdioMcpTransport(sys.executable, ["-c", FAKE_SERVER], **kwargs)


# ------------------------------------------------------------------------- #
# Transport-level: handshake, listing, calls
# ------------------------------------------------------------------------- #


def test_handshake_and_list_tools():
    transport = make_transport()
    try:
        info = transport.initialize()
        assert info.server_name == "fake-mcp"
        assert info.server_version == "0.1.0"
        assert info.protocol_version  # echoed by the server from what we proposed
        # Idempotent: a second initialize does not re-handshake.
        assert transport.initialize() == info

        descriptors = transport.list_tools()
        names = {d.name for d in descriptors}
        assert names == {"echo", "add", "fail_tool", "slow_tool", "weird-name.dotted"}
        echo = next(d for d in descriptors if d.name == "echo")
        assert echo.description == "Echo back the given text."
        assert echo.input_schema["properties"]["text"]["type"] == "string"
    finally:
        transport.close()


def test_call_roundtrip_after_notification():
    transport = make_transport()
    try:
        transport.initialize()
        echo = transport.call_tool("echo", {"text": "hello"})
        assert echo.is_error is False
        assert echo.to_text() == "echo: hello"
        add = transport.call_tool("add", {"a": 2, "b": 3})
        assert add.to_text() == "5"
    finally:
        transport.close()


def test_empty_arguments_passed_as_object():
    transport = make_transport()
    try:
        transport.initialize()
        result = transport.call_tool("fail_tool", None)
        assert result.is_error is True
        assert result.to_text() == "boom"
    finally:
        transport.close()


def test_remote_tool_error_surfaces_through_bridge():
    registry = ToolRegistry()
    transport = make_transport()
    try:
        register_mcp_server(registry, transport)
        # Tool.__call__ wraps forward() failures in ToolExecutionError so the
        # message flows back to the model; the McpRemoteToolError is the cause.
        with pytest.raises(ToolExecutionError, match="boom") as excinfo:
            registry.get("fail_tool")()
        assert isinstance(excinfo.value.__cause__, McpRemoteToolError)
    finally:
        transport.close()


def test_request_timeout_and_late_response_drain():
    transport = make_transport(tool_call_timeout=0.5)
    try:
        transport.initialize()
        with pytest.raises(McpTimeoutError):
            transport.call_tool("slow_tool", {"seconds": 1.0})
        # The late response must have been drained: the next request works.
        # (Explicit longer timeout: the fake server is single-threaded, so
        # slow_tool's sleep tail would otherwise race this call's budget.)
        result = transport.request(
            "tools/call", {"name": "add", "arguments": {"a": 1, "b": 1}}, timeout=5.0
        )
        assert result["content"][0]["text"] == "2"
    finally:
        transport.close()


def test_jsonrpc_error_response_maps_to_protocol_error():
    transport = make_transport()
    try:
        transport.initialize()
        with pytest.raises(McpProtocolError) as excinfo:
            transport.request("bogus/method", {})
        assert excinfo.value.code == -32601
    finally:
        transport.close()


def test_dead_server_raises_connection_error():
    # The server dies on startup; whichever write/wait step observes it first,
    # the request must fail with a connection error (never hang or respawn).
    transport = StdioMcpTransport(sys.executable, ["-c", "import sys; sys.exit(1)"])
    with pytest.raises(McpConnectionError):
        transport.request("tools/list", {})


def test_close_is_terminal_and_idempotent():
    transport = make_transport()
    transport.initialize()
    transport.close()
    transport.close()  # idempotent
    with pytest.raises(McpConnectionError, match="closed"):
        transport.request("tools/list", {})


def test_context_manager_lifecycle():
    with make_transport() as transport:
        names = {d.name for d in transport.list_tools()}
        assert "echo" in names
    with pytest.raises(McpConnectionError):
        transport.request("tools/list", {})


# ------------------------------------------------------------------------- #
# Bridge: MCP descriptors -> ToolRegistry tools
# ------------------------------------------------------------------------- #


def test_register_mcp_server_and_call_through_registry():
    registry = ToolRegistry()
    transport = make_transport()
    try:
        tools = register_mcp_server(registry, transport)
        assert len(tools) == 5
        assert {"echo", "add", "fail_tool", "slow_tool", "weird_name_dotted"} <= set(registry.names)

        # Call through Tool.__call__ — the same path the executor uses.
        assert registry.get("echo")(text="hello") == "echo: hello"
        assert registry.get("weird_name_dotted")(x=7) == "echo: 7"

        # The generated schema flows through the standard argument validation.
        validate_tool_arguments(registry.get("add"), {"a": 1, "b": 2})
        with pytest.raises(ValueError, match="required"):
            validate_tool_arguments(registry.get("add"), {"a": 1})
    finally:
        transport.close()


def test_bridge_schema_mapping():
    registry = ToolRegistry()
    transport = make_transport()
    try:
        register_mcp_server(registry, transport)
        add = registry.get("add")
        assert add.inputs["a"]["type"] == "integer"
        assert add.inputs["a"]["optional"] is False

        dotted = registry.get("weird_name_dotted")
        assert dotted.inputs["x"]["type"] == "integer"  # ["integer", "null"] -> first non-null
        assert dotted.inputs["x"]["nullable"] is True
        assert dotted.inputs["x"]["optional"] is True  # not in required

        echo = registry.get("echo")
        assert echo.name.isidentifier()
        assert echo.output_type == "string"
    finally:
        transport.close()


def test_name_prefix_avoids_collisions():
    registry = ToolRegistry()
    transport = make_transport()
    try:
        register_mcp_server(registry, transport)
        with pytest.raises(Exception, match="already registered"):
            register_mcp_server(registry, transport)  # same names again
        register_mcp_server(registry, transport, name_prefix="srv_")
        assert "srv_echo" in registry.names
        assert registry.get("srv_echo")(text="hi") == "echo: hi"
    finally:
        transport.close()


# ------------------------------------------------------------------------- #
# Unit: name sanitization, schema mapping, content blocks
# ------------------------------------------------------------------------- #


def test_sanitize_tool_name():
    assert sanitize_tool_name("read_file.http") == "read_file_http"
    assert sanitize_tool_name("echo", "my-server:") == "my_server_echo"
    assert sanitize_tool_name("9lives") == "_9lives"
    assert sanitize_tool_name("///").isidentifier()  # underscore-only names stay valid
    assert sanitize_tool_name("") == "mcp_tool"


def test_json_schema_to_inputs_edge_cases():
    assert json_schema_to_inputs({}) == {}
    assert json_schema_to_inputs({"type": "object"}) == {}  # no properties -> no inputs
    inputs = json_schema_to_inputs(
        {
            "type": "object",
            "properties": {
                "named": {"type": "string", "description": "d"},
                "titled": {"type": "integer", "title": "T"},
                "mystery": {"description": "no type"},
                "union": {"type": ["string", "number", "null"]},
                "exotic": {"type": ["custom", "null"]},
            },
            "required": ["named"],
        }
    )
    assert inputs["named"]["optional"] is False
    assert inputs["titled"]["description"] == "T"
    assert inputs["mystery"]["type"] == "any"
    assert inputs["union"]["type"] == "string"  # first non-null member
    assert inputs["union"]["nullable"] is True
    assert inputs["exotic"]["type"] == "any"
    assert inputs["exotic"]["nullable"] is True


def test_content_block_rendering_keeps_binary_out():
    text = McpContent.from_dict({"type": "text", "text": "hello"}).to_text()
    assert text == "hello"
    image = McpContent.from_dict({"type": "image", "data": "A" * 4096, "mimeType": "image/png"})
    rendered = image.to_text()
    assert "image/png" in rendered and "omitted" in rendered
    assert "A" * 100 not in rendered  # base64 must not leak into the context
    resource = McpContent.from_dict({"type": "resource", "uri": "file:///tmp/x"}).to_text()
    assert "file:///tmp/x" in resource
    assert McpContent.from_dict([]).to_text() == "[]"


# ------------------------------------------------------------------------- #
# Official SDK transport: behaviour when installed, install-guard otherwise
# ------------------------------------------------------------------------- #


def test_sdk_transport_or_install_guard():
    try:
        import mcp  # noqa: F401
    except ImportError:
        with pytest.raises(McpDependencyError, match=r"pyagent\[mcp\]"):
            SdkStdioTransport("python", ["-c", "pass"])
        return

    transport = SdkStdioTransport(
        sys.executable, ["-c", FAKE_SERVER], request_timeout=20.0, tool_call_timeout=10.0
    )
    try:
        info = transport.initialize()
        assert info.server_name == "fake-mcp"
        assert {"echo", "add"} <= {d.name for d in transport.list_tools()}
        result = transport.call_tool("echo", {"text": "sdk"})
        assert result.to_text() == "echo: sdk"
    finally:
        transport.close()
