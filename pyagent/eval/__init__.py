"""Evaluation harness: task cases, deterministic checkers, reports."""

from .checkers import (
    all_of,
    any_of,
    contains,
    equals,
    file_contains,
    file_created,
    matches_regex,
    non_empty,
)
from .harness import EvalCase, EvalReport, EvalRunner, EvalVerdict, run_eval

__all__ = [
    "EvalCase",
    "EvalVerdict",
    "EvalReport",
    "EvalRunner",
    "run_eval",
    "contains",
    "matches_regex",
    "equals",
    "non_empty",
    "file_created",
    "file_contains",
    "all_of",
    "any_of",
]
