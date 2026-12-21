from __future__ import annotations

from typing import Any

from ..core.errors import AgentToolCallError, AgentToolExecutionError, PermissionDeniedError
from ..core.monitor import AgentLogger
from .executor import ToolExecutor
from .permissions import PermissionDecision, PermissionManager
from .registry import ToolRegistry
from .result import ToolResult
from .validation import validate_tool_arguments


class ToolDispatcher:
    """Orchestrates one tool call: resolve -> validate -> authorize -> execute (M2).

    Contract: ``dispatch`` NEVER raises for tool-side problems. Unknown tools,
    invalid arguments, permission denials, timeouts and tool exceptions all
    come back as a normalized ToolResult whose ``error`` field holds a
    ready-to-raise AgentError — the agent loop decides what to do with it.
    """

    def __init__(
        self,
        registry: ToolRegistry,
        permission_manager: PermissionManager | None = None,
        executor: ToolExecutor | None = None,
        logger: AgentLogger | None = None,
    ) -> None:
        self.registry = registry
        self.permissions = permission_manager if permission_manager is not None else PermissionManager()
        self.executor = executor if executor is not None else ToolExecutor(logger=logger)
        self.logger = logger

    def dispatch(self, tool_name: str, arguments: Any, call_id: str = "") -> ToolResult:
        # 1. Resolve the tool by name.
        tool = self.registry.get(tool_name)
        if tool is None:
            return ToolResult(
                tool_name=tool_name,
                call_id=call_id,
                error=AgentToolExecutionError(
                    f"Unknown tool {tool_name}, should be one of: {', '.join(self.registry.names)}.",
                    self.logger,
                ),
            )

        # 2. Validate the model-supplied arguments (untrusted input).
        try:
            validate_tool_arguments(tool, arguments)
        except (ValueError, TypeError) as e:
            return ToolResult(
                tool_name=tool_name,
                call_id=call_id,
                error=AgentToolCallError(str(e), self.logger),
            )

        # 3. Check the permission policy (possibly consulting the approval handler).
        decision = self.permissions.check(tool_name, tool, arguments)
        if decision is PermissionDecision.DENY:
            return self._denied(tool_name, call_id, "denied by the permission policy")
        if decision is PermissionDecision.NEEDS_APPROVAL:
            approved = self.permissions.request_approval(tool_name, tool, arguments)
            if not approved:
                return self._denied(
                    tool_name, call_id, "blocked because approval was declined or no approver is configured"
                )

        # 4. Execute with timeout enforcement.
        return self.executor.execute(tool, arguments, call_id=call_id)

    def _denied(self, tool_name: str, call_id: str, reason: str) -> ToolResult:
        return ToolResult(
            tool_name=tool_name,
            call_id=call_id,
            denied=True,
            error=PermissionDeniedError(
                f"Permission denied: tool '{tool_name}' was {reason}.\n"
                "Choose a different tool or adjust your approach.",
                self.logger,
            ),
        )
