"""Official MCP SDK adapter — optional backend behind the same contract.

Everything SDK-specific lives in this file. If the upstream ``mcp`` package
renames or restructures its API in a future major version, this is the only
file that may need a change; the contract (``contract.py``), the self-written
transport (``jsonrpc_client.py``) and the tool bridge (``tools.py``) are
unaffected.

The SDK is asyncio-based while the PyAgent runtime is sync/thread-based, so
this adapter runs a private event loop on a daemon thread and bridges calls
with ``run_coroutine_threadsafe``. Callers stay synchronous.

Requires ``pip install pyagent[mcp]``. Note: recent SDK majors require
Python >= 3.11; on older interpreters pip resolves an older compatible SDK,
or you simply use the always-available ``StdioMcpTransport`` instead.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import threading
import time
from contextlib import AsyncExitStack

from .contract import (
    McpCallResult,
    McpConnectionError,
    McpContent,
    McpDependencyError,
    McpServerInfo,
    McpTimeoutError,
    McpToolDescriptor,
    McpTransport,
)


def _import_sdk():
    try:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
    except ImportError as e:
        raise McpDependencyError(
            "The official MCP SDK backend requires the 'mcp' package, which is not installed. "
            "Install it with: pip install pyagent[mcp]  "
            "(or use the zero-dependency StdioMcpTransport instead)."
        ) from e
    return ClientSession, StdioServerParameters, stdio_client


class SdkStdioTransport(McpTransport):
    """Same wire behavior as ``StdioMcpTransport``, powered by the official SDK."""

    def __init__(
        self,
        command: str,
        args: list[str] | tuple[str, ...] = (),
        *,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        request_timeout: float = 30.0,
        tool_call_timeout: float = 120.0,
    ):
        (
            self._ClientSession,
            self._StdioServerParameters,
            self._stdio_client,
        ) = _import_sdk()  # fail fast at construction with a clear install hint
        self.command = command
        self.args = list(args)
        self.env = env
        self.cwd = cwd
        self.request_timeout = request_timeout
        self.tool_call_timeout = tool_call_timeout

        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._open_task: concurrent.futures.Future | None = None
        self._session = None
        self._init_result = None
        self._ready = threading.Event()
        self._stop_event: asyncio.Event | None = None
        self._server_info: McpServerInfo | None = None
        self._closed = False

    # ------------------------------------------------------------------ #
    # Event loop plumbing (asyncio never leaks past this boundary)
    # ------------------------------------------------------------------ #

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        if self._loop is not None:
            return self._loop
        if self._closed:
            raise McpConnectionError("Transport is closed; create a new SdkStdioTransport to reconnect.")
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._loop.run_forever, name="pyagent-mcp-sdk-loop", daemon=True
        )
        self._thread.start()
        return self._loop

    def _run_async(self, coroutine, timeout: float):
        loop = self._ensure_loop()
        future = asyncio.run_coroutine_threadsafe(coroutine, loop)
        try:
            return future.result(timeout)
        except concurrent.futures.TimeoutError:
            future.cancel()
            raise McpTimeoutError(f"MCP SDK operation did not finish within {timeout}s.") from None

    async def _open_session(self):
        # Created inside the loop's thread: Python 3.10 removed Event(loop=...),
        # so the event must bind to the running loop implicitly.
        self._stop_event = asyncio.Event()
        params = self._StdioServerParameters(
            command=self.command,
            args=self.args,
            env=self.env,
            cwd=self.cwd,
        )
        async with AsyncExitStack() as stack:
            read, write = await stack.enter_async_context(self._stdio_client(params))
            session = await stack.enter_async_context(self._ClientSession(read, write))
            self._session = session
            self._init_result = await session.initialize()
            self._ready.set()
            await self._stop_event.wait()
            # AsyncExitStack unwinds the client contexts on exit.

    # ------------------------------------------------------------------ #
    # Wire helpers (defensive attribute access across SDK generations)
    # ------------------------------------------------------------------ #

    @staticmethod
    def _dump(value):
        """Pydantic model -> dict when possible, passthrough otherwise."""
        dump = getattr(value, "model_dump", None)
        return dump() if callable(dump) else value

    @staticmethod
    def _attr(value, camel: str, snake: str):
        """SDK generations renamed wire fields: camelCase attributes in older
        releases, snake_case in current ones. Try both."""
        found = getattr(value, camel, None)
        if found is None:
            found = getattr(value, snake, None)
        return found

    def _parse_server_info(self, result) -> McpServerInfo:
        info = self._attr(result, "serverInfo", "server_info") or {}
        if isinstance(info, dict):
            name = info.get("name") or info.get("Name") or "unknown"
            version = info.get("version") or ""
        else:
            name = self._attr(info, "name", "name") or "unknown"
            version = self._attr(info, "version", "version") or ""
        protocol = self._attr(result, "protocolVersion", "protocol_version") or ""
        return McpServerInfo(server_name=str(name), server_version=str(version), protocol_version=str(protocol))

    def _descriptor_from_sdk_tool(self, tool) -> McpToolDescriptor:
        schema = self._dump(getattr(tool, "inputSchema", None))
        return McpToolDescriptor(
            name=str(getattr(tool, "name", "") or ""),
            description=str(getattr(tool, "description", "") or ""),
            input_schema=schema if isinstance(schema, dict) else {},
        )

    # ------------------------------------------------------------------ #
    # McpTransport interface
    # ------------------------------------------------------------------ #

    def initialize(self) -> McpServerInfo:
        if self._server_info is not None:
            return self._server_info
        loop = self._ensure_loop()
        self._open_task = asyncio.run_coroutine_threadsafe(self._open_session(), loop)
        deadline = time.monotonic() + self.request_timeout
        while not self._ready.wait(0.2):
            if self._open_task.done():
                # Server process died / refused the handshake (missing API key
                # or bad args is the usual cause). Surface it immediately
                # instead of burning the whole timeout on a dead pipe.
                try:
                    exc = self._open_task.exception()
                except concurrent.futures.CancelledError:
                    exc = None
                raise McpConnectionError(
                    f"MCP server '{self.command}' exited before completing the initialize "
                    f"handshake (missing credentials or bad arguments are the usual causes)."
                ) from exc
            if time.monotonic() > deadline:
                raise McpTimeoutError(
                    f"MCP server '{self.command}' did not complete the initialize handshake within "
                    f"{self.request_timeout}s."
                )
        self._server_info = self._parse_server_info(self._init_result)
        return self._server_info

    def _list_tools_page(self, cursor: str | None):
        """Call the SDK's list_tools across generations: older versions take
        ``cursor=`` directly, newer ones wrap it in ``params=PaginatedRequestParams``."""
        if cursor is None:
            try:
                return self._session.list_tools()
            except TypeError:
                return self._session.list_tools(params=None)
        try:
            return self._session.list_tools(cursor=cursor)
        except TypeError:
            import mcp.types as sdk_types

            return self._session.list_tools(params=sdk_types.PaginatedRequestParams(cursor=cursor))

    def list_tools(self) -> list[McpToolDescriptor]:
        if self._session is None:
            raise McpConnectionError("initialize() must be called before list_tools().")

        async def _list():
            tools, cursor = [], None
            while True:
                result = await self._list_tools_page(cursor)
                tools.extend(getattr(result, "tools", None) or [])
                cursor = getattr(result, "nextCursor", None)
                if not cursor:
                    break
            return tools

        # Generous ceiling: pagination may round-trip many times.
        tools = self._run_async(_list(), self.request_timeout * 10)
        return [self._descriptor_from_sdk_tool(t) for t in tools]

    def call_tool(self, name: str, arguments: dict | None) -> McpCallResult:
        if self._session is None:
            raise McpConnectionError("initialize() must be called before call_tool().")

        async def _call():
            return await self._session.call_tool(name, arguments or {})

        result = self._run_async(_call(), self.tool_call_timeout)
        blocks = [McpContent.from_dict(self._dump(b)) for b in (getattr(result, "content", None) or [])]
        return McpCallResult(content=blocks, is_error=bool(getattr(result, "isError", False)))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._loop is None:
            return
        # 1. Ask the session task to exit its contexts cleanly. If the
        # handshake never completed there is no stop event yet — cancel instead.
        if self._stop_event is not None:
            self._loop.call_soon_threadsafe(self._stop_event.set)
        elif self._open_task is not None and not self._open_task.done():
            self._open_task.cancel()
        if self._open_task is not None:
            try:
                self._open_task.result(timeout=5)
            except Exception:
                pass
        # 2. Stop the loop and the thread.
        self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=3)
        self._loop.close()
        self._loop = None
