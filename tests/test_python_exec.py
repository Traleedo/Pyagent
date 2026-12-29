"""M10 acceptance tests: python_exec tool + dangerous-code scanner."""

import subprocess
import sys

import pytest

from pyagent.tool import PythonExecTool, WorkspaceSandbox, scan_dangerous_python_code


@pytest.fixture()
def tool(tmp_path):
    return PythonExecTool(WorkspaceSandbox(tmp_path), timeout=15.0)


class TestPythonExec:
    def test_runs_and_captures_stdout(self, tool, tmp_path):
        out = tool.forward("print(2 + 3)")
        assert "exit code: 0" in out
        assert "5" in out

    def test_cwd_is_workspace_root(self, tool, tmp_path):
        (tmp_path / "hello.txt").write_text("workspace file", encoding="utf-8")
        out = tool.forward("print(open('hello.txt', encoding='utf-8').read())")
        assert "workspace file" in out

    def test_stderr_reported_on_error(self, tool):
        out = tool.forward("raise ValueError('boom')")
        assert "exit code: 1" in out
        assert "ValueError" in out
        assert "boom" in out

    def test_timeout_kills_run(self, tmp_path):
        tool = PythonExecTool(WorkspaceSandbox(tmp_path), timeout=2.0)
        out = tool.forward("import time; time.sleep(30)")
        assert "Timed out" in out

    def test_output_bounded_head_tail(self, tool):
        out = tool.forward("print('x' * 200000)")
        assert "characters omitted" in out
        assert len(out) < 200000

    def test_cjk_output_survives_windows_codepage(self, tool):
        # The tool pins stdout to utf-8 before user code; this must not crash.
        out = tool.forward("print('中文输出正常')")
        assert "中文输出正常" in out

    def test_isolated_mode_ignores_env_injection(self, tool):
        out = tool.forward("import sys; print(sys.flags.isolated)")
        assert "1" in out

    def test_missing_module_names_the_interpreter(self, tool):
        # This tool runs the HOST interpreter; the shell tool's ``python`` is
        # often a different one — the model must learn WHICH environment lacks the module.
        out = tool.forward("import no_such_module_xyz")
        assert "ModuleNotFoundError" in out
        assert f"interpreter: {sys.executable}" in out
        # …and what to do: the package may simply live in the shell tool's
        # python (tracked run: bcrypt/fastapi were installed globally, the
        # coder's probe failed here and only found them through `shell`).
        assert "`shell`" in out and "pip install" in out

    def test_no_interpreter_hint_on_plain_failures(self, tool):
        out = tool.forward("raise ValueError('boom')")
        assert "interpreter:" not in out


class TestDangerousScan:
    @pytest.mark.parametrize("snippet,reason_fragment", [
        ("import os\nos.system('dir')", "os.system"),
        ("import shutil\nshutil.rmtree('x')", "rmtree"),
        ("import subprocess\nsubprocess.run('cmd', shell=True)", "subprocess"),
        ("__import__('os').system('x')", "dynamic import"),
        ("import ctypes\nctypes.windll.kernel32", "ctypes"),
        ("import socket\ns = socket.socket()", "socket"),
    ])
    def test_flags_dangerous(self, snippet, reason_fragment):
        reason = scan_dangerous_python_code(snippet)
        assert reason is not None
        assert reason_fragment in reason

    @pytest.mark.parametrize("snippet", [
        "print(1 + 1)",
        "import json\nprint(json.dumps({'a': 1}))",
        "from pathlib import Path\nPath('x.txt').write_text('hi', encoding='utf-8')",
        "import shutil\nshutil.copy('a.txt', 'b.txt')",  # copy is fine, rmtree is not
        "total = sum(range(100))\nprint(total)",
    ])
    def test_safe_code_passes(self, snippet):
        assert scan_dangerous_python_code(snippet) is None

    def test_empty_and_none(self):
        assert scan_dangerous_python_code("") is None
        assert scan_dangerous_python_code(None) is None


def test_real_interpreter_exists():
    # Sanity: sys.executable with -I starts (guards against env breakage).
    completed = subprocess.run(["python", "-I", "-c", "print(1)"], capture_output=True, text=True)
    assert completed.returncode == 0
