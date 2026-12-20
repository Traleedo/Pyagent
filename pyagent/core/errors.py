"""PyAgent unified error model (M0 contract).

Taxonomy: the first cut separates errors by *who caused them*,
so the runtime can decide retry / fail / feed-back-to-model behavior:

- ``PyAgentError``: root of the framework-owned exception tree.
- Model errors (interaction with model providers):
  - ``ModelProviderError``: provider returned an error payload or an
    unexpected response shape (communication problem).
  - ``ModelBehaviorError``: the model produced output we cannot parse or
    trust (malformed tool call, no tool call found, ...).
- Tool errors:
  - ``ToolDefinitionError``: invalid tool definition, raised at
    registration/validation time (developer error).
  - ``ToolValidationError``: model-supplied arguments failed schema
    validation (untrusted input, feed back to the model).
  - ``ToolExecutionError``: tool raised while executing forward().
- ``RunControlError``: runtime control problems (iteration limit,
    cancellation, invalid lifecycle transitions) — used from M1 on.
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
