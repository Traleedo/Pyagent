"""PyAgent unified error model.

Taxonomy: the first cut separates errors by *who caused them*, so the runtime
can decide retry / fail / feed-back-to-model behavior:

- ``PyAgentError``: root of the framework-owned exception tree.
- Model errors (interaction with model providers):
  - ``ModelProviderError``: provider returned an error payload or an
    unexpected response shape (communication problem).
  - ``ModelBehaviorError``: the model produced output we cannot parse or trust.
- Tool errors:
  - ``ToolDefinitionError``: invalid tool definition, raised at
    registration/validation time (developer error).
  - ``ToolValidationError``: model-supplied arguments failed schema
    validation (untrusted input, feed back to the model).
  - ``ToolExecutionError``: tool raised while executing forward().
- ``RunControlError``: runtime control problems (iteration limit,
    cancellation, invalid lifecycle transitions).
- ``AgentError`` family: agent-loop errors. They are stitched into the tree
  above via multiple inheritance, e.g. ``AgentMaxStepsError`` IS a
  ``RunControlError`` and ``AgentToolExecutionError`` IS a ``ToolError``.
  All of them accept an optional second ``logger`` argument.
"""

from __future__ import annotations


class PyAgentError(Exception):
    """Root of the PyAgent exception tree."""


# --- Model interaction -------------------------------------------------


class ModelError(PyAgentError):
    """Base for anything related to model-provider interaction."""


class ModelProviderError(ModelError):
    """Provider returned an error payload or an unexpected response."""


class ModelBehaviorError(ModelError):
    """The model produced output we cannot parse or trust."""


# --- Tools ---------------------------------------------------------------


class ToolError(PyAgentError):
    """Base for anything tool-related."""


class ToolDefinitionError(ToolError):
    """Invalid tool definition (raised at registration time)."""


class ToolValidationError(ToolError):
    """Model-supplied tool arguments failed schema validation."""


class ToolExecutionError(ToolError):
    """Tool raised an exception while executing."""


# --- Runtime control ------------------------------------------------------


class RunControlError(PyAgentError):
    """Runtime control problem: limits, cancellation, lifecycle."""


# --- Agent loop (stitched into the tree above) ---------------------------


class AgentError(PyAgentError):
    """Base class for agent-related errors; accepts an optional logger."""

    def __init__(self, message: str = "", logger=None):
        super().__init__(message)
        if logger is not None and hasattr(logger, "log_error"):
            logger.log_error(str(message))


class AgentParsingError(ModelBehaviorError, AgentError):
    """Error raised when the agent fails to parse the LLM output."""


class AgentExecutionError(RunControlError, AgentError):
    """Error raised when the agent fails to execute a tool or action."""


class AgentMaxStepsError(RunControlError, AgentError):
    """Errors raised by the max steps limit."""


class AgentGenerationError(ModelError, AgentError):
    """Errors raised during generation (implementation problems: raise & exit)."""


class AgentToolExecutionError(ToolError, AgentError):
    """Errors raised during tool execution (model-caused: log & iterate)."""


class AgentToolCallError(ToolValidationError, AgentError):
    """Errors raised when the model's tool call is invalid."""


class PermissionDeniedError(ToolError, AgentError):
    """A tool call was blocked by the permission policy (allow/deny/approval).

    This is model-caused feedback, like other AgentErrors: the denial reason is
    fed back to the model so it can pick a different approach, and the loop
    keeps running (fail closed, not crash).
    """

class NoCondensationAvailableException(AgentError):
    """No Condensation Available"""

class WorkflowValidationError(PyAgentError):
    """A workflow definition is invalid (cycles, dangling references, bad nodes)."""


class AgentDefinitionError(PyAgentError):
    """A multi-agent registration is invalid (duplicate name, missing identity)."""
