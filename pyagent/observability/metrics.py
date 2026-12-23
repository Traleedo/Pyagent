"""Metrics: labeled counters and duration observations, framework-free.

``MetricsRegistry`` is a plain thread-safe registry with two primitive
operations (``incr``, ``observe_duration``) and two views (``snapshot``
as nested dicts, ``render_text`` as Prometheus-style lines).

``StepMetricsCollector`` is the adapter from the runtime's step callbacks:

- ActionStep   -> ``model_steps_total``, ``model_tokens_*_total``,
                  ``model_tokens_cached_total``, ``tool_calls_total{tool}``,
                  ``step_errors_total``, ``model_step_duration_seconds``
- PlanningStep -> ``planning_steps_total`` + token counters

The cached-token counters are the data behind the prompt-caching argument:
in a 36-step run every step resends the full context, so cached input
tokens are the honest measure of what a caching provider would save.
"""

from __future__ import annotations

import threading
from typing import Any

from ..memory.memory import ActionStep, PlanningStep


class MetricsRegistry:
    """Counters and duration observations with simple label sets."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[str, float] = {}
        self._durations: dict[str, list[float]] = {}

    @staticmethod
    def _key(name: str, labels: dict[str, str] | None) -> str:
        if not labels:
            return name
        rendered = ",".join(f'{k}="{v}"' for k, v in sorted(labels.items()))
        return f"{name}{{{rendered}}}"

    # -- write ------------------------------------------------------------ #

    def incr(self, name: str, labels: dict[str, str] | None = None, value: float = 1) -> None:
        with self._lock:
            key = self._key(name, labels)
            self._counters[key] = self._counters.get(key, 0) + value

    def observe_duration(self, name: str, seconds: float, labels: dict[str, str] | None = None) -> None:
        with self._lock:
            self._durations.setdefault(self._key(name, labels), []).append(seconds)

    # -- read ------------------------------------------------------------- #

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            durations = {
                key: _summarize(values) for key, values in sorted(self._durations.items())
            }
            return {
                "counters": dict(sorted(self._counters.items())),
                "durations": durations,
            }

    def render_text(self, prefix: str = "pyagent") -> str:
        """Prometheus-style exposition (no external dependency).

        Counters -> ``{prefix}_<name> <value>``; durations ->
        ``{prefix}_<name>_seconds{count=...}`` summary lines.
        """
        lines: list[str] = []
        for key, value in self.snapshot()["counters"].items():
            metric = key if key.startswith(prefix + "_") else f"{prefix}_{key}"
            lines.append(f"{metric} {_format_number(value)}")
        for key, stats in self.snapshot()["durations"].items():
            metric = key if key.startswith(prefix + "_") else f"{prefix}_{key}"
            lines.append(f"{metric}_seconds_count {stats['count']}")
            lines.append(f"{metric}_seconds_sum {_format_number(stats['total'])}")
        return "\n".join(lines)


def _summarize(values: list[float]) -> dict[str, Any]:
    return {
        "count": len(values),
        "total": sum(values),
        "min": min(values) if values else 0.0,
        "max": max(values) if values else 0.0,
        "mean": (sum(values) / len(values)) if values else 0.0,
    }


def _format_number(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.6g}"


class StepMetricsCollector:
    """Step-callback adapter feeding a MetricsRegistry during live runs."""

    def __init__(self, registry: MetricsRegistry):
        self.registry = registry

    def on_step(self, step: ActionStep | PlanningStep, agent=None) -> None:
        token_usage = getattr(step, "token_usage", None)
        if isinstance(step, PlanningStep):
            self.registry.incr("planning_steps_total")
        else:
            self.registry.incr("model_steps_total")
            for tool_call in getattr(step, "tool_calls", None) or []:
                tool_name = getattr(tool_call, "name", "") or "unknown"
                self.registry.incr("tool_calls_total", labels={"tool": tool_name})
            timing = getattr(step, "timing", None)
            duration = getattr(timing, "duration", None)
            if duration is not None:
                self.registry.observe_duration("model_step_duration_seconds", duration)
            if getattr(step, "error", None) is not None:
                self.registry.incr("step_errors_total")
        if token_usage is not None:
            self.registry.incr("model_tokens_input_total", value=token_usage.input_tokens)
            self.registry.incr("model_tokens_output_total", value=token_usage.output_tokens)
            cached = getattr(token_usage, "cached_tokens", 0) or 0
            if cached:
                self.registry.incr("model_tokens_cached_total", value=cached)
