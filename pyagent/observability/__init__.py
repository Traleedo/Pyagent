"""Observability (M9.1): tracing and metrics.

Design rules:

- Pure observer. Nothing here may change runtime control flow; the
  integration points are the existing ``step_callbacks`` hook and the
  event-sourced ``CheckpointStore``.
- Framework-free exports. JSONL traces and Prometheus-style text lines are
  plain files/text — OTel or any other backend can be layered on later
  without touching the runtime.
"""

from .metrics import MetricsRegistry, StepMetricsCollector
from .tracing import (
    InMemoryTraceSink,
    JsonlTraceSink,
    Span,
    StepTraceCollector,
    TraceSink,
    attach_tracing,
    detach_tracing,
    export_run_trace,
)

__all__ = [
    "MetricsRegistry",
    "StepMetricsCollector",
    "Span",
    "TraceSink",
    "InMemoryTraceSink",
    "JsonlTraceSink",
    "StepTraceCollector",
    "attach_tracing",
    "detach_tracing",
    "export_run_trace",
]
