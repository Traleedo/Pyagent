from __future__ import annotations

from enum import Enum
from typing import Callable

from .tool import Tool


class PermissionDecision(Enum):
    ALLOW = "allow"
    DENY = "deny"
    NEEDS_APPROVAL = "needs_approval"


# A matcher sees (tool_name, tool, arguments) and returns True when the rule applies.
Matcher = Callable[[str, Tool, object], bool]


class PermissionManager:
    """Allow / deny / needs-approval policy for tool calls (M2).

    Rules are evaluated in registration order; the FIRST matching rule wins,
    and tools with no matching rule fall back to ``default`` (ALLOW unless
    configured otherwise).

    Calls that evaluate to NEEDS_APPROVAL are decided by ``approval_handler``
    ``(tool_name, tool, arguments) -> bool``. With no handler configured the
    manager FAILS CLOSED (treats it as declined): approval gates exist to stop
    things, not to be bypassed by a missing configuration.
    """

    def __init__(
        self,
        default: PermissionDecision = PermissionDecision.ALLOW,
        approval_handler: Callable[[str, Tool, object], bool] | None = None,
    ) -> None:
        self.default = default
        self.approval_handler = approval_handler
        self._rules: list[tuple[Matcher, PermissionDecision]] = []

    def add_rule(self, matcher: Matcher | str, decision: PermissionDecision) -> None:
        """Register a rule; ``matcher`` is a tool name or a callable."""
        if isinstance(matcher, str):
            target_name = matcher

            def matcher_fn(name: str, tool: Tool, arguments) -> bool:  # noqa: E306
                return name == target_name

            rule_matcher: Matcher = matcher_fn
        else:
            rule_matcher = matcher
        self._rules.append((rule_matcher, decision))

    def allow(self, tool_name: str) -> None:
        self.add_rule(tool_name, PermissionDecision.ALLOW)

    def deny(self, tool_name: str) -> None:
        self.add_rule(tool_name, PermissionDecision.DENY)

    def require_approval(self, tool_name: str) -> None:
        self.add_rule(tool_name, PermissionDecision.NEEDS_APPROVAL)

    def check(self, tool_name: str, tool: Tool, arguments) -> PermissionDecision:
        """Decide what the runtime may do with this call (no side effects)."""
        for matcher, decision in self._rules:
            if matcher(tool_name, tool, arguments):
                return decision
        return self.default

    def request_approval(self, tool_name: str, tool: Tool, arguments) -> bool:
        """Resolve a NEEDS_APPROVAL decision via the handler; fail closed."""
        if self.approval_handler is None:
            return False
        return bool(self.approval_handler(tool_name, tool, arguments))
