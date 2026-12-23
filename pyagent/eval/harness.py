"""Evaluation harness (M9.3).

A small, honest eval loop for agent behavior:

- ``EvalCase`` — one task plus a deterministic checker (rule-first; an
  LLM judge would be a pluggable checker, never the default).
- ``EvalRunner`` — runs each case through a caller-supplied ``task_runner``
  (typically ``lambda task: agent.run(task)``), captures exceptions as
  failed cases, times each run, and aggregates an ``EvalReport``.
- ``EvalReport`` — pass rate, per-case rows, total duration; exports to
  dict/JSON for history and comparison across runs.

The harness is model-agnostic: every test in this suite drives it with a
scripted fake runner, so it adds zero API cost to the test suite. Real
evaluations reuse the ``PYAGENT_API_KEY`` env-guard pattern from
``tests/test_integration_real_model.py``.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

__all__ = [
    "EvalCase",
    "EvalVerdict",
    "EvalReport",
    "EvalRunner",
    "run_eval",
]

# checker signature: (final_output, case) -> bool
Checker = Callable[[Any, "EvalCase"], bool]

# task runner signature: (task: str) -> final output (typically a str)
TaskRunner = Callable[[str], Any]


@dataclass
class EvalCase:
    """One evaluation task with its pass condition."""

    id: str
    task: str
    checker: Checker
    tags: list[str] = field(default_factory=list)

    def dict(self) -> dict:
        return {"id": self.id, "task": self.task, "tags": list(self.tags)}


@dataclass
class EvalVerdict:
    """The outcome of one case."""

    case_id: str
    passed: bool
    reason: str = ""
    duration: float = 0.0

    def dict(self) -> dict:
        return {
            "case_id": self.case_id,
            "passed": self.passed,
            "reason": self.reason,
            "duration": self.duration,
        }


@dataclass
class EvalReport:
    """Aggregated results of one eval sweep."""

    name: str
    verdicts: list[EvalVerdict] = field(default_factory=list)

    @property
    def passed_count(self) -> int:
        return sum(1 for v in self.verdicts if v.passed)

    @property
    def pass_rate(self) -> float:
        if not self.verdicts:
            return 0.0
        return self.passed_count / len(self.verdicts)

    @property
    def total_duration(self) -> float:
        return sum(v.duration for v in self.verdicts)

    def dict(self) -> dict:
        return {
            "name": self.name,
            "passed": self.passed_count,
            "total": len(self.verdicts),
            "pass_rate": self.pass_rate,
            "total_duration": self.total_duration,
            "cases": [v.dict() for v in self.verdicts],
        }

    def render_text(self) -> str:
        lines = [
            f"Eval '{self.name}': {self.passed_count}/{len(self.verdicts)} passed "
            f"({self.pass_rate:.0%}) in {self.total_duration:.2f}s"
        ]
        for v in self.verdicts:
            mark = "PASS" if v.passed else "FAIL"
            suffix = f" — {v.reason}" if (v.reason and not v.passed) else ""
            lines.append(f"  [{mark}] {v.case_id} ({v.duration:.2f}s){suffix}")
        return "\n".join(lines)

    def save_json(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.dict(), ensure_ascii=False, indent=2), encoding="utf-8")


class EvalRunner:
    """Runs eval cases against a task runner and aggregates a report."""

    def __init__(self, task_runner: TaskRunner, name: str = "eval"):
        self.task_runner = task_runner
        self.name = name

    def run(self, cases: list[EvalCase]) -> EvalReport:
        report = EvalReport(name=self.name)
        for case in cases:
            report.verdicts.append(self._run_case(case))
        return report

    def _run_case(self, case: EvalCase) -> EvalVerdict:
        start = time.perf_counter()
        try:
            output = self.task_runner(case.task)
        except Exception as e:
            return EvalVerdict(
                case_id=case.id,
                passed=False,
                reason=f"runner raised {type(e).__name__}: {e}",
                duration=time.perf_counter() - start,
            )
        duration = time.perf_counter() - start
        try:
            passed = bool(case.checker(output, case))
        except Exception as e:
            return EvalVerdict(
                case_id=case.id,
                passed=False,
                reason=f"checker raised {type(e).__name__}: {e}",
                duration=duration,
            )
        return EvalVerdict(case_id=case.id, passed=passed, duration=duration)


def run_eval(cases: list[EvalCase], task_runner: TaskRunner, name: str = "eval") -> EvalReport:
    """Convenience wrapper: EvalRunner(cases, runner).run()."""
    return EvalRunner(task_runner, name=name).run(cases)
