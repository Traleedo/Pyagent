from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from typing import Any

from ..core.errors import AgentToolExecutionError
from ..core.monitor import AgentLogger
from .result import ToolResult
from .tool import Tool


class ToolExecutor:
    """Executes validated, authorized tool calls (M2).

    Two execution bounds, both owned by the runtime — never by the model:
    - ``timeout``: each call must finish within N seconds. On timeout the call
      is abandoned and reported as a timed-out ToolResult (Python threads
      cannot be killed, so the worker may still finish in the background —
      its result is discarded).
    - ``max_workers``: the worker pool bounds how many tools run concurrently.
    """

    def __init__(
        self,
        timeout: float | None = 30.0,
        max_workers: int = 8,
        logger: AgentLogger | None = None,
    ) -> None:
        self.timeout = timeout
        self.logger = logger
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="pyagent-tool")

    def execute(self, tool: Tool, arguments: Any, call_id: str = "") -> ToolResult:
        start = time.perf_counter()
        # A tool that legitimately runs long (sub-agent delegation) declares its
        # own budget; everything else gets the executor default.
        timeout = getattr(tool, "execution_timeout", None) or self.timeout
        future = self._pool.submit(self._invoke, tool, arguments)
        try:
            output = future.result(timeout=timeout)
            return ToolResult(
                tool_name=tool.name,
                call_id=call_id,
                output=output,
                duration=time.perf_counter() - start,
            )
        except FuturesTimeoutError:
            error = AgentToolExecutionError(
                f"Tool '{tool.name}' timed out after {timeout} seconds and did not complete.\n"
                "Please try again with a faster tool or a narrower request.",
                self.logger,
            )
            return ToolResult(
                tool_name=tool.name,
                call_id=call_id,
                error=error,
                timed_out=True,
                duration=time.perf_counter() - start,
            )
        except Exception as e:
            error = AgentToolExecutionError(
                f"Error executing tool '{tool.name}' with arguments {str(arguments)}: {type(e).__name__}: {e}\n"
                "Please try again or use another tool",
                self.logger,
            )
            return ToolResult(
                tool_name=tool.name,
                call_id=call_id,
                error=error,
                duration=time.perf_counter() - start,
            )

    @staticmethod
    def _invoke(tool: Tool, arguments: Any) -> Any:
        if isinstance(arguments, dict):
            return tool(**arguments, sanitize_inputs_outputs=True)
        return tool(arguments, sanitize_inputs_outputs=True)

    def shutdown(self) -> None:
        """Stop accepting new work; running calls finish in the background."""
        self._pool.shutdown(wait=False)
