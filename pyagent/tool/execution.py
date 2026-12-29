"""Sandboxed Python execution tool (M10).

``python_exec`` runs a snippet with the interpreter's ISOLATED mode
(``-I``: no user site, no env-injected paths, ignored PYTHON* variables) and
the workspace root as cwd — so ``import`` and file access stay anchored to
the workspace the same way the shell tool is.

Output follows the shell tool's contract: hard subprocess timeout plus a
head+tail character bound so a chatty script cannot flood the context.

Destructive code is NOT blocked here: detection lives in
:func:`scan_dangerous_python_code` and is enforced by the host as a
NEEDS_APPROVAL permission rule (same split as the shell tool — rejections
must come back as structured permission feedback, not execution errors).
"""

from __future__ import annotations

import re
import subprocess
import sys

from .filesystem import SHELL_MAX_OUTPUT_CHARS, WorkspaceSandbox, _WorkspaceTool, decode_process_output

#: Python 3.10 on Windows: console output defaults to a locale codepage, and
#: printing CJK into that pipe raises before any content is produced.
_CONSOLE_UTF8 = "import sys; sys.stdout.reconfigure(encoding='utf-8', errors='replace'); "


class PythonExecTool(_WorkspaceTool):
    """Runs Python source inside the workspace cwd with bounded output."""

    def __init__(self, sandbox: WorkspaceSandbox, timeout: float = 60.0):
        super().__init__(sandbox)
        self.timeout = timeout
        self.execution_timeout = timeout  # the executor's bound follows the tool's own

    name = "python_exec"
    description = (
        "Executes Python source code with cwd set to the workspace root "
        "(the platform's own interpreter in isolated mode — it may NOT be the "
        "`python` the shell tool finds on PATH, and may lack packages that "
        "other python has; hard timeout, truncated output). Use for "
        "computations, data processing and quick scripts; for file edits "
        "prefer write_file/edit_file."
    )
    inputs = {
        "code": {"type": "string", "description": "Python source code to execute."},
    }
    output_type = "string"

    def forward(self, code: str) -> str:
        try:
            completed = subprocess.run(
                [sys.executable, "-I", "-c", _CONSOLE_UTF8 + code],
                cwd=str(self.sandbox.root),
                capture_output=True,
                timeout=self.timeout,
            )
        except subprocess.TimeoutExpired:
            return f"[python_exec] Timed out after {self.timeout}s."
        except OSError as e:
            return f"[python_exec] Failed to start the interpreter: {e}"

        parts = [f"[python_exec] exit code: {completed.returncode}"]
        stdout = decode_process_output(completed.stdout).strip()
        stderr = decode_process_output(completed.stderr).strip()
        if stdout:
            parts.append(f"--- stdout ---\n{stdout}")
        if stderr:
            parts.append(f"--- stderr ---\n{stderr}")
        if completed.returncode != 0 and any(
            marker in stderr for marker in ("ModuleNotFoundError", "ImportError")
        ):
            # This tool runs the HOST interpreter in isolated mode, which is
            # often not the ``python`` the shell tool resolves on PATH — without
            # the path the model cannot tell WHICH environment lacks the module.
            # Say what to do about it too: on a machine whose global python has
            # the project's packages, "install into this one" points the model
            # at the platform's own environment instead of at `shell`.
            parts.append(
                f"[python_exec] interpreter: {sys.executable} (isolated mode) — NOT necessarily the "
                f"`python` the shell tool finds on PATH. If the package is installed for that other "
                f"python, run the same script through `shell` (`python script.py`); otherwise install "
                f'it into THIS interpreter: "{sys.executable}" -m pip install <package>.'
            )
        text = "\n".join(parts)
        if len(text) > SHELL_MAX_OUTPUT_CHARS:
            head = text[: SHELL_MAX_OUTPUT_CHARS // 2]
            tail = text[-SHELL_MAX_OUTPUT_CHARS // 2 :]
            omitted = len(text) - len(head) - len(tail)
            text = f"{head}\n[... {omitted} characters omitted ...]\n{tail}"
        return text


# ---------------------------------------------------------------------------
# Dangerous-code scanning (M10): same approval-gate philosophy as the shell
# scanner — a heuristic humans/hosts enforce as a NEEDS_APPROVAL rule, not a
# wall. Python can launder anything through getattr/strings; the sandbox cwd,
# the timeout and OS permissions remain the real boundaries.
# ---------------------------------------------------------------------------

#: Whole-source rules (module-qualified calls so ``import shutil`` alone is
#: harmless, ``shutil.rmtree`` is not).
PYTHON_DANGEROUS_RULES: list[tuple[str, str]] = [
    (r"\bos\.system\s*\(", "os.system shell execution"),
    (r"\bos\.popen\s*\(", "os.popen shell execution"),
    (r"\bsubprocess\.(run|call|check_\w+|Popen)\s*\(", "subprocess shell-out"),
    (r"\bshutil\.rmtree\s*\(", "recursive directory delete (shutil.rmtree)"),
    (r"\bos\.remove\s*\(|\bos\.unlink\s*\(", "file deletion (os.remove/unlink)"),
    (r"\bos\.rmdir\s*\(", "directory deletion (os.rmdir)"),
    (r"\bos\.kill\s*\(", "process kill (os.kill)"),
    (r"__import__\s*\(\s*['\"](os|subprocess|shutil|ctypes)['\"]", "dynamic import of os/subprocess/shutil/ctypes"),
    (r"\bctypes\.", "ctypes native calls"),
    (r"\beval\s*\(\s*input\s*\(|\bexec\s*\(\s*input\s*\(", "eval/exec of user input"),
    (r"\bsocket\.socket\s*\(", "raw socket creation"),
    (r"\burllib\.request\.urlretrieve\s*\(", "urlretrieve file download"),
    (r"\bopen\s*\(\s*['\"][a-zA-Z]:?[\\/](windows|program files)", "system directory file write"),
]


def scan_dangerous_python_code(code: str) -> str | None:
    """Return the reason a snippet is considered dangerous, else None.

    Heuristic approval gate (case-insensitive), mirroring
    :func:`scan_dangerous_shell_command` — false positives cost one approval,
    false negatives fall back to OS boundaries.
    """
    lowered = (code or "").lower()
    for pattern, reason in PYTHON_DANGEROUS_RULES:
        if re.search(pattern, lowered):
            return reason
    return None
