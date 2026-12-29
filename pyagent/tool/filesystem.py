"""Workspace-scoped file tools for coding agents (M5.1/M5.2/M5.3-minimal).

Security model (README: "workspace-scoped filesystem access"): every path a
model supplies is resolved and MUST stay under the workspace root. The
sandbox — not the prompt — is the boundary; escapes raise before any I/O.

All file I/O pins encoding="utf-8" (locale fallback chokes on UTF-8 content
on Chinese Windows). Grep/glob results are capped so a huge workspace cannot
blow up the context — M3 trimming is the backstop, not the first line.
"""

from __future__ import annotations

import locale
import os
import re
import subprocess
from pathlib import Path

from .tool import Tool

#: Directories never searched by grep/glob.
SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules", ".pytest_cache", ".pyagent"}
#: Files larger than this are skipped by grep (binary/bulk guard).
GREP_MAX_FILE_BYTES = 1_000_000
#: Result caps: bounded observations at the SOURCE, per M3's lesson.
GREP_MAX_RESULTS = 100
GLOB_MAX_RESULTS = 200
SHELL_MAX_OUTPUT_CHARS = 4000

#: Windows verbatim (extended-length) path prefixes. ``Path.resolve()`` comes
#: back with one for a path that did not exist a moment ago — typically
#: because a sibling parallel ``write_file`` just created the parent
#: directory — and CPython only strips it again when both failed lookups
#: raise the SAME error code. Such a path then compares unequal to the root.
_EXTENDED_PREFIX = "\\\\?\\"
_EXTENDED_UNC_PREFIX = "\\\\?\\UNC\\"


def canonical_path(path: Path) -> Path:
    """Path without a Windows ``\\\\?\\`` verbatim prefix (identity elsewhere)."""
    text = str(path)
    if text.startswith(_EXTENDED_UNC_PREFIX):
        return Path("\\\\" + text[len(_EXTENDED_UNC_PREFIX) :])
    if text.startswith(_EXTENDED_PREFIX):
        return Path(text[len(_EXTENDED_PREFIX) :])
    return path


def _system_output_encoding() -> str:
    """Code page native tools write to a pipe (cmd.exe built-ins on Windows)."""
    if os.name == "nt":
        return "oem"  # CP_OEMCP — cp936 on Chinese Windows
    return locale.getpreferredencoding(False)


def decode_process_output(data: bytes | None) -> str:
    """Decode captured process output without turning it into mojibake.

    Children disagree on the encoding: UTF-8 files echoed by ``type`` and
    Python under UTF-8 mode write UTF-8, while cmd.exe built-ins and most
    native tools write the OEM code page. Decoding everything as UTF-8 made
    every system message unreadable — exactly the text the model needs to
    understand a failure. Per line: UTF-8 when the line is valid UTF-8,
    otherwise the system code page.
    """
    if not data:
        return ""
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        pass
    fallback = _system_output_encoding()
    decoded = []
    for raw in data.splitlines(keepends=True):
        try:
            decoded.append(raw.decode("utf-8"))
        except UnicodeDecodeError:
            try:
                decoded.append(raw.decode(fallback, errors="replace"))
            except LookupError:  # exotic platforms without the "oem" codec
                decoded.append(raw.decode(locale.getpreferredencoding(False), errors="replace"))
    return "".join(decoded)


class WorkspaceSandbox:
    """Path guard: resolves model-supplied paths against a fixed root."""

    def __init__(self, root: str | Path):
        self.root = canonical_path(Path(root).resolve())
        self.root.mkdir(parents=True, exist_ok=True)

    def resolve(self, rel_path: str) -> Path:
        """Resolve ``rel_path`` under the root; reject anything outside it.

        Both sides go through :func:`canonical_path` so the containment check
        never depends on whether Windows happened to hand back a
        ``\\\\?\\``-prefixed path for something that was just created."""
        candidate = Path(rel_path)
        resolved = canonical_path((candidate if candidate.is_absolute() else self.root / candidate).resolve())
        if resolved != self.root and self.root not in resolved.parents:
            raise ValueError(
                f"Path escapes the workspace sandbox: {rel_path!r} resolves to "
                f"{resolved}, outside workspace root {self.root}"
            )
        return resolved

    def relative(self, path: Path) -> str:
        return str(path.relative_to(self.root)).replace("\\", "/")


class _WorkspaceTool(Tool):
    """Base for tools bound to one sandbox (workspace is runtime config, not
    a model-supplied argument, so it never appears in ``inputs``)."""

    def __init__(self, sandbox: WorkspaceSandbox):
        super().__init__()
        self.sandbox = sandbox


class ReadFileTool(_WorkspaceTool):
    name = "read_file"
    description = "Reads a text file inside the workspace and returns its full content."
    inputs = {"path": {"type": "string", "description": "File path relative to the workspace root."}}
    output_type = "string"

    def forward(self, path: str) -> str:
        target = self.sandbox.resolve(path)
        if not target.is_file():
            raise ValueError(f"File not found: {path} (workspace root: {self.sandbox.root})")
        return target.read_text(encoding="utf-8")


class WriteFileTool(_WorkspaceTool):
    name = "write_file"
    description = "Creates or overwrites a text file inside the workspace (parent dirs auto-created)."
    inputs = {
        "path": {"type": "string", "description": "File path relative to the workspace root."},
        "content": {"type": "string", "description": "Full file content to write."},
    }
    output_type = "string"

    def forward(self, path: str, content: str) -> str:
        target = self.sandbox.resolve(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} characters to {self.sandbox.relative(target)}"


class ListDirTool(_WorkspaceTool):
    name = "list_dir"
    description = "Lists a directory inside the workspace (directories marked with a trailing slash)."
    inputs = {
        "path": {
            "type": "string",
            "description": "Directory path relative to the workspace root. Default: the root itself.",
            "optional": True,
        }
    }
    output_type = "string"

    def forward(self, path: str = ".") -> str:
        target = self.sandbox.resolve(path)
        if not target.is_dir():
            raise ValueError(f"Not a directory: {path}")
        entries = sorted(target.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
        lines = [e.name + ("/" if e.is_dir() else "") for e in entries]
        return "\n".join(lines) if lines else "(empty directory)"


class GlobTool(_WorkspaceTool):
    name = "glob"
    description = (
        "Finds files by glob pattern (e.g. **/*.py), relative to the workspace. "
        "Returns at most 200 paths."
    )
    inputs = {
        "pattern": {"type": "string", "description": "Glob pattern, e.g. **/*.py or src/*.md."},
        "path": {
            "type": "string",
            "description": "Optional sub-directory to search from. Default: workspace root.",
            "optional": True,
        },
    }
    output_type = "string"

    def forward(self, pattern: str, path: str = ".") -> str:
        base = self.sandbox.resolve(path)
        if not base.is_dir():
            raise ValueError(f"Not a directory: {path}")
        try:
            matches = sorted(base.glob(pattern), key=lambda p: str(p))
        except (OSError, ValueError, re.error) as e:
            raise ValueError(f"Invalid glob pattern {pattern!r}: {e}") from e
        files = [m for m in matches if m.is_file()]
        if not files:
            return f"No files match {pattern!r}."
        lines = [self.sandbox.relative(m) for m in files[:GLOB_MAX_RESULTS]]
        if len(files) > GLOB_MAX_RESULTS:
            lines.append(f"…[{len(files) - GLOB_MAX_RESULTS} more matches omitted]")
        return "\n".join(lines)


class GrepTool(_WorkspaceTool):
    name = "grep"
    description = (
        "Searches file contents with a Python regular expression. Returns up to 100 "
        "matches as 'path:line: text'. Skips .git/__pycache__/venvs and huge files."
    )
    inputs = {
        "pattern": {"type": "string", "description": "Regular expression to search for."},
        "path": {
            "type": "string",
            "description": "Optional sub-directory to search from. Default: workspace root.",
            "optional": True,
        },
    }
    output_type = "string"

    def forward(self, pattern: str, path: str = ".") -> str:
        try:
            regex = re.compile(pattern)
        except re.error as e:
            raise ValueError(f"Invalid regular expression {pattern!r}: {e}") from e
        base = self.sandbox.resolve(path)
        if base.is_file():
            # A single named file is searched on its own (the model regularly
            # greps one module; "Not a directory" taught it nothing).
            candidates = [base]
        elif base.is_dir():
            candidates = sorted(base.rglob("*"))
        elif base.exists():
            raise ValueError(f"Not a directory: {path}")
        else:
            # "Not a directory" for a file that does not exist (yet) sent the
            # model looking for a path bug instead of at its own assumption.
            raise ValueError(
                f"Path not found: {path!r} (nothing of that name exists under the workspace)")
        
        results: list[str] = []
        for file in candidates:
            if len(results) >= GREP_MAX_RESULTS:
                break
            if not file.is_file():
                continue
            if file.parent.name in SKIP_DIRS or any(part in SKIP_DIRS for part in file.parts):
                continue
            try:
                if file.stat().st_size > GREP_MAX_FILE_BYTES:
                    continue
                text = file.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for lineno, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    results.append(f"{self.sandbox.relative(file)}:{lineno}: {line.strip()[:200]}")
                    if len(results) >= GREP_MAX_RESULTS:
                        break
        if not results:
            return f"No matches for {pattern!r}."
        if len(results) >= GREP_MAX_RESULTS:
            results.append(f"…[result cap {GREP_MAX_RESULTS} reached]")
        return "\n".join(results)


class EditFileTool(_WorkspaceTool):
    name = "edit_file"
    description = (
        "Edits a file by replacing ONE exact occurrence of old_str with new_str "
        "(str-replace style). old_str must match exactly once — include enough "
        "surrounding context to make it unique."
    )
    inputs = {
        "path": {"type": "string", "description": "File path relative to the workspace root."},
        "old_str": {"type": "string", "description": "Exact text to replace (must occur exactly once)."},
        "new_str": {"type": "string", "description": "Replacement text."},
    }
    output_type = "string"

    def forward(self, path: str, old_str: str, new_str: str) -> str:
        target = self.sandbox.resolve(path)
        if not target.is_file():
            raise ValueError(f"File not found: {path}")
        content = target.read_text(encoding="utf-8")
        count = content.count(old_str)
        if count == 0:
            raise ValueError(
                f"old_str not found in {path}. Read the file first and copy the exact text "
                "including indentation."
            )
        if count > 1:
            raise ValueError(
                f"old_str occurs {count} times in {path}; include more surrounding context "
                "so it matches exactly once."
            )
        updated = content.replace(old_str, new_str, 1)
        target.write_text(updated, encoding="utf-8")
        return f"Edited {self.sandbox.relative(target)}: replaced {len(old_str)} chars with {len(new_str)} chars."


#: Bash-isms cmd.exe cannot run. ``python -c "a << b"`` is a shift, not a
#: heredoc — a heredoc opener ends its line, which is what we match.
_POSIX_SHELL_SYNTAX = re.compile(
    r"<<-?\s*['\"]?[A-Za-z_]\w*['\"]?\s*(\r?\n|$)"   # heredoc
    r"|\$\(\s*[\w./-]+\s*\)"                          # $(cmd) substitution
    r"|(?<![%\w$])\$\{\w+\}|(?<![%\w$])\$\w+\b"       # $VAR / ${VAR}
    r"|2?>\s*/dev/"                                 # /dev/null redirect
)

_CMD_SHELL_HINT = (
    "[shell] This is cmd.exe, not bash: heredocs (<<), $(...), $VAR and /dev/null do "
    "not exist here (cmd uses %VAR% and 2>nul). Create or edit files with "
    "write_file / apply_patch / edit_file; for a multi-line script, write it to a "
    "file first, then run that file."
)


def _has_posix_shell_syntax(command: str) -> bool:
    """True when ``command`` uses syntax that only a POSIX shell understands."""
    return bool(_POSIX_SHELL_SYNTAX.search(command or ""))


class ShellTool(_WorkspaceTool):
    """M5.3 minimal cut: workspace-cwd shell with hard timeout + bounded output.

    Runs through the OS shell (cmd on Windows, /bin/sh elsewhere) with
    ``shell=True``. The runtime's ToolExecutor timeout still applies on top;
    the subprocess-level timeout here kills the child process itself. Output
    is head+tail bounded so a chatty build cannot flood the context.

    Destructive commands are NOT blocked here: detection lives in
    :func:`scan_dangerous_shell_command` and is enforced by the factory as a
    NEEDS_APPROVAL permission rule (M2), so rejections come back to the model
    as structured permission feedback and an operator can approve specific
    runs via an approval handler.
    """

    def __init__(self, sandbox: WorkspaceSandbox, timeout: float = 60.0):
        super().__init__(sandbox)
        self.timeout = timeout
        self.execution_timeout = timeout  # the executor's bound follows the tool's own

    name = "shell"
    description = (
        "Runs ONE command line through the OS shell inside the workspace directory "
        "(cmd.exe on Windows: %VAR%, 2>nul — no heredocs, no $VAR, no /dev/null; "
        "/bin/sh elsewhere). Use it to RUN things: tests, builds, installers. "
        "Never to create or edit files — use write_file / edit_file / apply_patch "
        "for that; a multi-line script goes into a file first, then is run. "
        "Hard timeout and truncated output. "
        "May be disabled by the operator's permission policy."
    )
    inputs = {"command": {"type": "string", "description": "The command line to execute."}}
    output_type = "string"

    def forward(self, command: str) -> str:
        try:
            completed = subprocess.run(
                command,
                shell=True,
                cwd=str(self.sandbox.root),
                capture_output=True,
                timeout=self.timeout,
            )
        except subprocess.TimeoutExpired:
            return f"[shell] Command timed out after {self.timeout}s: {command}"

        parts = [f"[shell] exit code: {completed.returncode}"]
        stdout = decode_process_output(completed.stdout).strip()
        stderr = decode_process_output(completed.stderr).strip()
        if stdout:
            parts.append(f"--- stdout ---\n{stdout}")
        if stderr:
            parts.append(f"--- stderr ---\n{stderr}")
        # A model that assumes bash burns step after step on cmd.exe ("此时不应有
        # <<。") — name the trap so the next step takes the file tools instead.
        if os.name == "nt" and completed.returncode != 0 and _has_posix_shell_syntax(command):
            parts.append(_CMD_SHELL_HINT)
        text = "\n".join(parts)
        if len(text) > SHELL_MAX_OUTPUT_CHARS:
            head = text[: SHELL_MAX_OUTPUT_CHARS // 2]
            tail = text[-SHELL_MAX_OUTPUT_CHARS // 2 :]
            omitted = len(text) - len(head) - len(tail)
            text = f"{head}\n[... {omitted} characters omitted ...]\n{tail}"
        return text


# ---------------------------------------------------------------------------
# Dangerous-command scanning (M5.3): enforced as a NEEDS_APPROVAL permission
# rule by the coding-agent factory, not inside the tool — rejection must be
# permission feedback (model-correctable), not an execution error.
# ---------------------------------------------------------------------------

#: Cross-segment rules: searched on the WHOLE command (chaining context matters:
#: ``curl ... | sh`` loses its pipe when segments are split).
SHELL_DANGEROUS_FULL_RULES: list[tuple[str, str]] = [
    (r"\|\s*(ba)?sh\b", "pipe into shell (curl ... | sh pattern)"),
    (r"\biex\b|\binvoke-expression\b", "powershell expression execution"),
    (r"powershell[^;&|]*-enc(odedcommand)?\b", "encoded powershell execution"),
    (r"\bcertutil\b[^;&|]*-urlcache", "certutil download"),
    (r"\bbitsadmin\b[^;&|]*/transfer", "bitsadmin download"),
    (r"\bdd\b[^;&|]*of=/dev/", "raw device write (dd of=/dev/...)"),
    (r"(>|1?>)\s*/dev/(sd|nvme|hd)", "raw device redirect"),
    (r"(>|1?>)\s*[c-z]:\\(windows|program files)", "system directory overwrite"),
    (r"\bmkfs\b|\bfdisk\b|\bdiskpart\b", "disk formatting/partitioning"),
    (r"\brm\b[^;&|]*\*", "wildcard delete (rm *)"),
    (r":\(\)\{.*\};:", "fork bomb"),
]

#: Segment-anchored rules: matched at the START of a chained segment (so
#: ``pytest --format=x`` is not mistaken for the ``format`` disk command).
SHELL_DANGEROUS_SEGMENT_RULES: list[tuple[str, str]] = [
    (r"(rm|del|erase)\b.*(\s-[a-z]*[rf]|--recursive|--force|/f|/s|/q|\*)", "recursive/forced delete"),
    (r"^(rd|rmdir)\b", "recursive windows delete (rd /s)"),
    (r"^format\b", "disk format"),
    (r"^shutdown\b|^restart-computer\b", "system power control"),
    (r"^sudo\b", "privilege escalation (sudo)"),
    (r"^reg\s+add\b", "registry modification (reg add)"),
    (r"^schtasks\b", "scheduled task creation"),
    (r"^net\s+(user|localgroup)\b", "account management"),
    (r"^taskkill\b", "forced process kill (taskkill)"),
]


def scan_dangerous_shell_command(command: str) -> str | None:
    """Return the reason a shell command is considered dangerous, else None.

    Cross-segment rules run on the whole command; segment rules are anchored
    to the start of each chained segment (``;`` ``&&`` ``||`` ``|`` ``&`` and
    newlines split). Case-insensitive heuristic: treat it as an approval gate,
    not a wall — the sandbox and OS permissions remain the real boundaries.
    """
    lowered = command.lower()
    for pattern, reason in SHELL_DANGEROUS_FULL_RULES:
        if re.search(pattern, lowered):
            return reason
    for segment in re.split(r"[;|&\r\n]+", lowered):
        seg = segment.strip()
        if not seg:
            continue
        for pattern, reason in SHELL_DANGEROUS_SEGMENT_RULES:
            if re.search(pattern, seg):
                return reason
    return None
