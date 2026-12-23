"""Self-written MCP client: JSON-RPC 2.0 over stdio, zero dependencies.

Why hand-rolled when an official SDK exists?

- The MCP wire protocol is far more stable than any SDK's Python API: the
  spec negotiates its revision during ``initialize``, so additive changes
  do not break this file.
- Zero dependencies, works on any supported Python, and stays inside the
  runtime's sync/thread model (no asyncio anywhere).

Implementation notes:

- Pipes are binary; UTF-8 is applied explicitly so locale defaults
  (e.g. cp936 on Windows) cannot corrupt payloads.
- A reader thread routes responses to waiters by request id. Notifications
  (no id) and late responses (arriving after a timeout) are drained — a
  timeout must not poison the next request.
- ``stderr`` is inherited so server-side logs stay visible in the CLI.
"""

from __future__ import annotations

import json
import subprocess
import threading

from .contract import (
    MCP_PROTOCOL_VERSION,
    McpCallResult,
    McpConnectionError,
    McpProtocolError,
    McpServerInfo,
    McpTimeoutError,
    McpToolDescriptor,
    McpTransport,
)

_CLIENT_NAME = "pyagent"
_CLIENT_VERSION = "0.0.1"


class StdioMcpTransport(McpTransport):
    """Speaks MCP by spawning the server process and exchanging newline-
    delimited JSON-RPC 2.0 over its stdio."""

    def __init__(
        self,
        command: str,
        args: list[str] | tuple[str, ...] = (),
        *,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        request_timeout: float = 30.0,
        tool_call_timeout: float = 120.0,
        protocol_version: str = MCP_PROTOCOL_VERSION,
    ):
        self.command = command
        self.args = list(args)
        self.env = env
        self.cwd = cwd
        self.request_timeout = request_timeout
        self.tool_call_timeout = tool_call_timeout
        self.protocol_version = protocol_version

        self._proc: subprocess.Popen | None = None
        self._reader_thread: threading.Thread | None = None
        self._send_lock = threading.Lock()
        self._next_id = 1
        self._pending: dict[int, dict] = {}  # id -> {"event", "response"}
        self._server_info: McpServerInfo | None = None
        self._closed = False

    # ------------------------------------------------------------------ #
    # Process + reader thread
    # ------------------------------------------------------------------ #

    def _ensure_started(self) -> subprocess.Popen:
        if self._closed:
            raise McpConnectionError("Transport is closed; create a new StdioMcpTransport to reconnect.")
        if self._proc is None:
            return self._spawn()
        if self._proc.poll() is None:
            return self._proc
        # MCP sessions are stateful (initialize + capability negotiation):
        # silently respawning a dead server would lose that state, so
        # reconnection is always explicit via a new transport.
        raise McpConnectionError(
            f"MCP server '{self.command}' has exited (code {self._proc.returncode}); "
            "create a new transport to reconnect."
        )

    def _spawn(self) -> subprocess.Popen:
        try:
            self._proc = subprocess.Popen(
                [self.command, *self.args],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=None,  # inherit: server logs stay visible
                env=self.env,
                cwd=self.cwd,
            )
        except OSError as e:
            raise McpConnectionError(f"Failed to start MCP server '{self.command}': {e}") from e
        self._reader_thread = threading.Thread(
            target=self._read_loop, name="pyagent-mcp-reader", daemon=True
        )
        self._reader_thread.start()
        return self._proc

    def _read_loop(self) -> None:
        proc = self._proc
        assert proc is not None and proc.stdout is not None
        for raw in proc.stdout:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                continue  # non-protocol noise (misbehaving servers log to stdout)
            if not isinstance(message, dict):
                continue
            request_id = message.get("id")
            waiter = self._pending.pop(request_id, None) if request_id is not None else None
            if waiter is not None:
                waiter["response"] = message
                waiter["event"].set()
            # else: notification or a late response after a timeout — drain.
        # Server closed stdout: wake everyone still waiting with a dead-pipe signal.
        for waiter in list(self._pending.values()):
            waiter["event"].set()

    def _write(self, payload: dict) -> None:
        proc = self._proc
        assert proc is not None and proc.stdin is not None
        data = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        with self._send_lock:
            if self._proc is None or self._proc.poll() is not None:
                raise McpConnectionError(f"MCP server '{self.command}' is not running.")
            try:
                proc.stdin.write(data)
                proc.stdin.flush()
            except (OSError, ValueError) as e:
                raise McpConnectionError(f"Failed to write to MCP server '{self.command}': {e}") from e

    def request(self, method: str, params: dict | None = None, timeout: float | None = None) -> dict:
        """Send one JSON-RPC request and return the ``result`` object.

        Public on purpose: transports expose a protocol passthrough for
        debugging and for methods this client does not wrap natively.
        """
        proc = self._ensure_started()
        waiter = {"event": threading.Event(), "response": None}
        effective_timeout = timeout if timeout is not None else self.request_timeout

        with self._send_lock:
            request_id = self._next_id
            self._next_id += 1
            self._pending[request_id] = waiter
        try:
            self._write({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params or {}})
        except McpConnectionError:
            self._pending.pop(request_id, None)
            raise

        if not waiter["event"].wait(effective_timeout):
            self._pending.pop(request_id, None)
            if proc.poll() is not None:
                raise McpConnectionError(
                    f"MCP server '{self.command}' exited (code {proc.returncode}) before answering '{method}'."
                )
            raise McpTimeoutError(f"No response to '{method}' within {effective_timeout}s.")

        message = waiter["response"]
        if message is None:
            # Reader thread died (server closed stdout) and woke the waiter.
            raise McpConnectionError(
                f"MCP server '{self.command}' closed the pipe before answering '{method}'."
            )
        if "error" in message:
            error = message["error"] or {}
            raise McpProtocolError(
                f"MCP server rejected '{method}': {error.get('message', 'unknown error')}",
                code=error.get("code"),
                data=error.get("data"),
            )
        return message.get("result") or {}

    def _notify(self, method: str, params: dict | None = None) -> None:
        self._write({"jsonrpc": "2.0", "method": method, "params": params or {}})

    # ------------------------------------------------------------------ #
    # McpTransport interface
    # ------------------------------------------------------------------ #

    def initialize(self) -> McpServerInfo:
        if self._server_info is not None:
            return self._server_info
        result = self.request(
            "initialize",
            {
                "protocolVersion": self.protocol_version,
                "capabilities": {},
                "clientInfo": {"name": _CLIENT_NAME, "version": _CLIENT_VERSION},
            },
        )
        self._notify("notifications/initialized")
        server_info = result.get("serverInfo") or {}
        self._server_info = McpServerInfo(
            server_name=str(server_info.get("name") or "unknown"),
            server_version=str(server_info.get("version") or ""),
            protocol_version=str(result.get("protocolVersion") or self.protocol_version),
        )
        return self._server_info

    def list_tools(self) -> list[McpToolDescriptor]:
        tools: list[dict] = []
        cursor: str | None = None
        while True:
            params = {"cursor": cursor} if cursor else {}
            result = self.request("tools/list", params)
            tools.extend(result.get("tools") or [])
            cursor = result.get("nextCursor")
            if not cursor:
                break
        return [McpToolDescriptor.from_dict(t) for t in tools]

    def call_tool(self, name: str, arguments: dict | None) -> McpCallResult:
        result = self.request(
            "tools/call",
            {"name": name, "arguments": arguments or {}},
            timeout=self.tool_call_timeout,
        )
        return McpCallResult.from_dict(result)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        proc, self._proc = self._proc, self._proc  # keep handle; start() refuses after close
        if proc is None:
            return
        # 1. Politely: EOF on stdin makes well-behaved servers exit.
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except OSError:
            pass
        # 2. Firmly: terminate, then kill.
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
        if self._reader_thread is not None:
            self._reader_thread.join(timeout=2)
        # Unblock any request still waiting on a dead server.
        for waiter in list(self._pending.values()):
            waiter["event"].set()
        self._pending.clear()
