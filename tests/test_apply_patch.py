"""M10 acceptance tests: apply_patch — unified diff parsing and application."""

import pytest

from pyagent.tool import ApplyPatchTool, WorkspaceSandbox


@pytest.fixture()
def ws(tmp_path):
    root = WorkspaceSandbox(tmp_path)
    (root.root / "src").mkdir(parents=True, exist_ok=True)
    (root.root / "src" / "app.py").write_text(
        "def main():\n    print(1)\n    print(2)\n    print(3)\n", encoding="utf-8")
    return root


@pytest.fixture()
def tool(ws):
    return ApplyPatchTool(ws)


MODIFY = """--- a/src/app.py
+++ b/src/app.py
@@ -1,4 +1,5 @@
 def main():
     print(1)
-    print(2)
+    print(2)
+    print(2.5)
     print(3)
"""


class TestModify:
    def test_applies_hunk(self, tool, ws):
        out = tool.forward(MODIFY)
        assert "1 modified" in out
        assert "print(2.5)" in (ws.root / "src" / "app.py").read_text(encoding="utf-8")
        assert "print(2)\n" in (ws.root / "src" / "app.py").read_text(encoding="utf-8")

    def test_dry_run_writes_nothing(self, tool, ws):
        out = tool.forward(MODIFY, dry_run=True)
        assert "dry-run OK" in out
        assert "print(2.5)" not in (ws.root / "src" / "app.py").read_text(encoding="utf-8")

    def test_multi_hunk_same_file(self, tool, ws):
        patch = MODIFY + "\n@@ -10,2 +11,2 @@\n-import os\n-import sys\n+import os\n+import json\n"
        # second hunk's context doesn't exist (file has 4 lines) — must abort atomically
        out = tool.forward(patch)
        assert "[apply_patch]" in out
        # atomicity: first hunk NOT applied
        assert "print(2.5)" not in (ws.root / "src" / "app.py").read_text(encoding="utf-8")

    def test_two_valid_hunks_apply(self, tool, ws):
        patch = """--- a/src/app.py
+++ b/src/app.py
@@ -1,2 +1,2 @@
 def main():
-    print(1)
+    print(1)
+    print(1.5)
@@ -4,1 +5,1 @@
-    print(3)
+    print(3)
+    print(4)
"""
        out = tool.forward(patch)
        assert "1 modified" in out
        text = (ws.root / "src" / "app.py").read_text(encoding="utf-8")
        assert "print(1.5)" in text and "print(4)" in text

    def test_context_mismatch_fails_cleanly(self, tool):
        patch = """--- a/src/app.py
+++ b/src/app.py
@@ -1,2 +1,2 @@
 def not_the_real_line():
-    print(999)
+    pass
"""
        out = tool.forward(patch)
        assert "does not apply" in out

    def test_crlf_file_preserves_line_endings(self, tool, ws):
        target = ws.root / "src" / "crlf.py"
        target.write_bytes(b"a = 1\r\nb = 2\r\n")
        patch = """--- a/src/crlf.py
+++ b/src/crlf.py
@@ -1,2 +1,3 @@
 a = 1
-b = 2
+b = 2
+c = 3
"""
        tool.forward(patch)
        assert b"\r\n" in target.read_bytes()
        assert b"c = 3" in target.read_bytes()


class TestCreateDelete:
    def test_create_new_file(self, tool, ws):
        patch = """--- /dev/null
+++ b/src/new_mod.py
@@ -0,0 +1,2 @@
+VALUE = 42
"""
        out = tool.forward(patch)
        assert "1 created" in out
        assert "VALUE = 42" in (ws.root / "src" / "new_mod.py").read_text(encoding="utf-8")

    def test_create_refuses_existing(self, tool, ws):
        patch = """--- /dev/null
+++ b/src/app.py
@@ -0,0 +1,1 @@
+oops
"""
        out = tool.forward(patch)
        assert "already exists" in out

    def test_delete_matching_file(self, tool, ws):
        (ws.root / "src" / "gone.py").write_text("x = 1\n", encoding="utf-8")
        patch = """--- a/src/gone.py
+++ /dev/null
@@ -1,1 +0,0 @@
-x = 1
"""
        out = tool.forward(patch)
        assert "1 deleted" in out
        assert not (ws.root / "src" / "gone.py").exists()

    def test_delete_mismatch_refused(self, tool, ws):
        (ws.root / "src" / "gone.py").write_text("changed = 1\n", encoding="utf-8")
        patch = """--- a/src/gone.py
+++ /dev/null
@@ -1,1 +0,0 @@
-x = 1
"""
        out = tool.forward(patch)
        assert "does not match" in out
        assert (ws.root / "src" / "gone.py").exists()


class TestMultiFile:
    def test_two_files_one_patch(self, tool, ws):
        (ws.root / "src" / "b.py").write_text("q = 1\n", encoding="utf-8")
        patch = """--- a/src/app.py
+++ b/src/app.py
@@ -1,2 +1,2 @@
 def main():
-    print(1)
+    print(100)
--- a/src/b.py
+++ b/src/b.py
@@ -1,1 +1,1 @@
-q = 1
+q = 2
"""
        out = tool.forward(patch)
        assert "2 modified" in out
        assert "print(100)" in (ws.root / "src" / "app.py").read_text(encoding="utf-8")
        assert "q = 2" in (ws.root / "src" / "b.py").read_text(encoding="utf-8")

    def test_one_bad_file_aborts_everything(self, tool, ws):
        patch = """--- a/src/app.py
+++ b/src/app.py
@@ -1,2 +1,2 @@
 def main():
-    print(1)
+    print(100)
--- a/src/missing.py
+++ b/src/missing.py
@@ -1,1 +1,1 @@
-zz
+yy
"""
        out = tool.forward(patch)
        assert "file not found" in out
        assert "print(100)" not in (ws.root / "src" / "app.py").read_text(encoding="utf-8")

    def test_sandbox_escape_refused(self, tool):
        patch = """--- a/../outside.py
+++ b/../outside.py
@@ -1,1 +1,1 @@
-a
+b
"""
        out = tool.forward(patch)
        assert "[apply_patch]" in out
        assert "sandbox" in out.lower()


class TestParsing:
    def test_empty_patch_rejected(self, tool):
        assert "no file sections" in tool.forward("")

    def test_dangling_header_rejected(self, tool):
        assert "[apply_patch]" in tool.forward("--- a/x.py\n")

    def test_no_hunks_rejected(self, tool):
        out = tool.forward("--- a/src/app.py\n+++ b/src/app.py\n")
        assert "no hunks" in out

    def test_stray_diff_git_headers_tolerated(self, tool, ws):
        patch = """diff --git a/src/app.py b/src/app.py
index 1234567..89abcde 100644
--- a/src/app.py
+++ b/src/app.py
@@ -1,2 +1,2 @@
 def main():
-    print(1)
+    print(7)
"""
        out = tool.forward(patch)
        assert "1 modified" in out
        assert "print(7)" in (ws.root / "src" / "app.py").read_text(encoding="utf-8")
