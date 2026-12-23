"""Deterministic, rule-first checkers for eval cases.

Each checker has the harness signature ``(output, case) -> bool`` and never
raises (a raise counts as a failed case — but these are written to be total
functions). Compose with ``all_of`` / ``any_of``.

An LLM judge can be added later as another callable in this signature —
the harness deliberately does not ship one, because a rule you can trust
in CI beats a model you have to pay for and re-verify.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Callable, Iterable

from .harness import Checker

__all__ = [
    "contains",
    "matches_regex",
    "equals",
    "non_empty",
    "file_created",
    "file_contains",
    "all_of",
    "any_of",
]


def contains(substring: str, case_sensitive: bool = False) -> Checker:
    def check(output, case) -> bool:
        text = output if isinstance(output, str) else str(output)
        if not case_sensitive:
            return substring.lower() in text.lower()
        return substring in text

    return check


def matches_regex(pattern: str, flags: int = 0) -> Checker:
    compiled = re.compile(pattern, flags)

    def check(output, case) -> bool:
        text = output if isinstance(output, str) else str(output)
        return compiled.search(text) is not None

    return check


def equals(expected: str) -> Checker:
    def check(output, case) -> bool:
        return output == expected

    return check


def non_empty() -> Checker:
    def check(output, case) -> bool:
        text = output if isinstance(output, str) else str(output)
        return len(text.strip()) > 0

    return check


def file_created(path: str | Path) -> Checker:
    """Workspace-checker: the run must have created a non-empty file.

    ``path`` is resolved inside the workspace the eval runner points at —
    absolute or relative, the caller decides.
    """

    def check(output, case) -> bool:
        target = Path(path)
        return target.is_file() and target.stat().st_size > 0

    return check


def file_contains(path: str | Path, substring: str) -> Checker:
    def check(output, case) -> bool:
        target = Path(path)
        if not target.is_file():
            return False
        return substring in target.read_text(encoding="utf-8", errors="replace")

    return check


def all_of(checkers: Iterable[Checker]) -> Checker:
    checks = list(checkers)

    def check(output, case) -> bool:
        return all(c(output, case) for c in checks)

    return check


def any_of(checkers: Iterable[Checker]) -> Checker:
    checks = list(checkers)

    def check(output, case) -> bool:
        return any(c(output, case) for c in checks)

    return check
