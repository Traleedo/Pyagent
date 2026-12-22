"""M5.1/M5.2 acceptance: workspace sandbox + file tools.

The sandbox is the security boundary (README security model): every test that
matters here is an escape attempt that MUST be rejected before any I/O.
"""

import sys

import pytest

from pyagent.tool import (
    EditFileTool,
    GlobTool,
    GrepTool,
    ListDirTool,
    ReadFileTool,
    ShellTool,
    WorkspaceSandbox,
    WriteFileTool,
)


@pytest.fixture()
def sandbox(tmp_path):
    ws = WorkspaceSandbox(tmp_path / "ws")
    (ws.root / "src").mkdir()
    (ws.root / "src" / "app.py").write_text("def main():\n    return 42\n", encoding="utf-8")
    (ws.root / "src" / "util.py").write_text("VALUE = 42  # the answer\n", encoding="utf-8")
    (ws.root / "notes.md").write_text("# 中文笔记\nmarkdown works\n", encoding="utf-8")
    return ws


class TestSandbox:
    def test_relative_paths_stay_inside(self, sandbox):
        assert sandbox.resolve("src/app.py") == sandbox.root / "src" / "app.py"
        assert sandbox.resolve(".") == sandbox.root

    def test_parent_escape_rejected(self, sandbox):
        with pytest.raises(ValueError, match="escapes the workspace sandbox"):
            sandbox.resolve("../outside.txt")

    def test_deep_parent_escape_rejected(self, sandbox):
        with pytest.raises(ValueError, match="escapes"):
            sandbox.resolve("src/../../evil.txt")

    def test_absolute_outside_path_rejected(self, sandbox):
        with pytest.raises(ValueError, match="escapes"):
            sandbox.resolve(str(sandbox.root.parent / "evil.txt"))

    def test_absolute_inside_path_allowed(self, sandbox):
        resolved = sandbox.resolve(str(sandbox.root / "src" / "app.py"))
        assert resolved == sandbox.root / "src" / "app.py"


class TestReadWriteList:
    def test_read_utf8_content(self, sandbox):
        assert "中文笔记" in ReadFileTool(sandbox).forward("notes.md")

    def test_read_missing_file_is_clear_error(self, sandbox):
        with pytest.raises(ValueError, match="File not found"):
            ReadFileTool(sandbox).forward("ghost.py")

    def test_write_creates_parents_and_reports(self, sandbox):
        tool = WriteFileTool(sandbox)
        message = tool.forward("pkg/sub/new.py", "x = 1\n")
        assert "Wrote" in message and "pkg/sub/new.py" in message
        assert (sandbox.root / "pkg" / "sub" / "new.py").read_text(encoding="utf-8") == "x = 1\n"

    def test_list_dir_marks_directories(self, sandbox):
        listing = ListDirTool(sandbox).forward(".")
        assert "src/" in listing and "notes.md" in listing

    def test_list_dir_missing_dir(self, sandbox):
        with pytest.raises(ValueError, match="Not a directory"):
            ListDirTool(sandbox).forward("nope")


class TestSearch:
    def test_glob_finds_python_files(self, sandbox):
        result = GlobTool(sandbox).forward("src/*.py")
        assert "src/app.py" in result and "src/util.py" in result

    def test_glob_recursive_and_no_match(self, sandbox):
        assert "notes.md" in GlobTool(sandbox).forward("**/*.md")
        assert "No files match" in GlobTool(sandbox).forward("**/*.rs")

    def test_grep_regex_with_line_numbers(self, sandbox):
        result = GrepTool(sandbox).forward("42")
        assert "src/app.py:2" in result and "src/util.py:1" in result

    def test_grep_chinese_content(self, sandbox):
        assert "notes.md:1" in GrepTool(sandbox).forward("中文")

    def test_grep_invalid_regex_is_clear_error(self, sandbox):
        with pytest.raises(ValueError, match="Invalid regular expression"):
            GrepTool(sandbox).forward("([unclosed")

    def test_grep_skips_venv_and_pycache(self, sandbox):
        cache = sandbox.root / "__pycache__"
        cache.mkdir()
        (cache / "junk.py").write_text("42 here\n", encoding="utf-8")
        result = GrepTool(sandbox).forward("42")
        assert "__pycache__" not in result


class TestEditFile:
    def test_exact_single_replacement(self, sandbox):
        message = EditFileTool(sandbox).forward("src/app.py", "return 42", "return 43")
        assert "Edited" in message
        assert "return 43" in (sandbox.root / "src" / "app.py").read_text(encoding="utf-8")

    def test_old_str_not_found(self, sandbox):
        with pytest.raises(ValueError, match="old_str not found"):
            EditFileTool(sandbox).forward("src/app.py", "return 999", "return 0")

    def test_old_str_unique_across_files_but_single_in_file_is_legal(self, sandbox):
        # "42" appears in two files, but edit_file is scoped to ONE file where
        # it occurs once: legal.
        message = EditFileTool(sandbox).forward("src/util.py", "VALUE = 42", "VALUE = 43")
        assert "Edited" in message

    def test_old_str_multiple_occurrences_in_one_file_rejected(self, sandbox):
        (sandbox.root / "src" / "dup.py").write_text("x = 1\nx = 1\n", encoding="utf-8")
        with pytest.raises(ValueError, match="occurs 2 times"):
            EditFileTool(sandbox).forward("src/dup.py", "x = 1", "x = 2")


class TestShell:
    def test_runs_python_and_captures_output(self, sandbox):
        result = ShellTool(sandbox, timeout=30).forward(f'"{sys.executable}" -c "print(6 * 7)"')
        assert "exit code: 0" in result
        assert "42" in result

    def test_timeout_returns_message_not_crash(self, sandbox):
        result = ShellTool(sandbox, timeout=1).forward("ping -n 5 127.0.0.1" if sys.platform == "win32" else "sleep 5")
        assert "timed out" in result

    def test_runs_inside_workspace_cwd(self, sandbox):
        result = ShellTool(sandbox, timeout=30).forward(f'"{sys.executable}" -c "import os; print(os.getcwd())"')
        assert str(sandbox.root) in result

    def test_nonzero_exit_reported(self, sandbox):
        result = ShellTool(sandbox, timeout=30).forward(f'"{sys.executable}" -c "raise SystemExit(3)"')
        assert "exit code: 3" in result
