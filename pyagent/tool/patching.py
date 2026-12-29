"""Unified-diff application tool (M10): multi-file, multi-hunk ``apply_patch``.

``edit_file`` is exact-once single replace — right for one small edit, wrong
for a coordinated change across hunks or files (Codex ships apply_patch for
exactly that). This tool parses a git-style unified diff:

    --- a/src/app.py
    +++ b/src/app.py
    @@ -12,7 +12,8 @@
     context line
    -old line
    +new line

Contract:
- STRICT context matching: every hunk's old lines must appear in the target
  file near its declared position (small outward drift is tolerated for
  hand-written diffs, exact counts in the ``@@`` header are advisory).
- ATOMIC per patch: all files/hunks validate against current content BEFORE
  anything is written; one bad hunk aborts the whole patch untouched.
- Creations (``--- /dev/null``) must not exist yet; deletions
  (``+++ /dev/null``) must match the diff exactly and are removed.
- ``dry_run=true`` validates and reports without writing.

All target paths resolve through the WorkspaceSandbox — a patch is model
input, so the sandbox (not the prompt) stays the boundary.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .filesystem import WorkspaceSandbox, _WorkspaceTool

#: How far a hunk may drift from its declared line before matching fails.
POSITION_WINDOW = 100

_HUNK_HEADER = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


@dataclass
class _Hunk:
    header: str
    old_start: int          # 1-based, declared
    old_lines: list[str] = field(default_factory=list)
    new_lines: list[str] = field(default_factory=list)


@dataclass
class _FilePatch:
    path: str               # workspace-relative
    is_create: bool = False
    is_delete: bool = False
    hunks: list[_Hunk] = field(default_factory=list)


# ---------------------------------------------------------------------------
# parsing
# ---------------------------------------------------------------------------

def _strip_path(token: str) -> str:
    """``b/src/app.py`` → ``src/app.py``; strips quotes and tab timestamps."""
    token = token.strip()
    if token.startswith('"') and token.endswith('"'):
        token = token[1:-1]
    token = token.split("\t")[0]
    if token.startswith(("a/", "b/")):
        token = token[2:]
    return token


def _parse_patch(text: str) -> list[_FilePatch]:
    lines = text.replace("\r\n", "\n").split("\n")
    if lines and lines[-1] == "":
        lines.pop()

    patches: list[_FilePatch] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if not line.startswith("--- "):
            if line.startswith(("@@", "+++ ", "diff --git", "index ", "new file mode",
                                "deleted file mode", "Binary files")):
                i += 1  # tolerate stray headers between sections
                continue
            raise ValueError(
                f"expected a '--- <path>' file header at patch line {i + 1}, got: {line[:80]!r}"
            )
        old_path = _strip_path(line[4:])
        i += 1
        if i >= n or not lines[i].startswith("+++ "):
            raise ValueError(f"missing '+++ <path>' after '--- {old_path}'")
        new_path = _strip_path(lines[i][4:])
        i += 1

        fp = _FilePatch(path=new_path if old_path == "/dev/null" else old_path)
        fp.is_create = old_path == "/dev/null"
        fp.is_delete = new_path == "/dev/null"
        if fp.is_create and fp.is_delete:
            raise ValueError(f"patch for {fp.path!r} is both creation and deletion")

        while i < n and lines[i].startswith("@@"):
            header = lines[i]
            m = _HUNK_HEADER.match(header)
            hunk = _Hunk(header=header, old_start=int(m.group(1)) if m else 1)
            i += 1
            while i < n:
                body = lines[i]
                if body.startswith(("@@", "--- ", "diff --git")):
                    break
                if body.startswith("\\"):        # "\ No newline at end of file"
                    i += 1
                    continue
                if body.startswith(" ") or body == "":
                    hunk.old_lines.append(body[1:])
                    hunk.new_lines.append(body[1:])
                elif body.startswith("-"):
                    hunk.old_lines.append(body[1:])
                elif body.startswith("+"):
                    hunk.new_lines.append(body[1:])
                else:
                    break
                i += 1
            fp.hunks.append(hunk)
        if not fp.hunks:
            raise ValueError(f"no hunks (@@ headers) found for file {fp.path!r}")
        patches.append(fp)
    if not patches:
        raise ValueError("no file sections found — pass a unified diff with ---/+++ headers")
    return patches


# ---------------------------------------------------------------------------
# application
# ---------------------------------------------------------------------------

def _find_position(old_lines: list[str], hunk: _Hunk) -> int | None:
    """Locate the hunk's old segment; declared position first, drift outward."""
    seg = hunk.old_lines
    if not seg:
        return max(0, min(hunk.old_start - 1, len(old_lines)))  # pure insertion anchor
    declared = max(0, hunk.old_start - 1)
    candidates = [declared]
    for drift in range(1, POSITION_WINDOW + 1):
        candidates.extend((declared - drift, declared + drift))
    for pos in candidates:
        if pos < 0 or pos + len(seg) > len(old_lines):
            continue
        if old_lines[pos:pos + len(seg)] == seg:
            return pos
    return None


def _apply_file_patches(sandbox: WorkspaceSandbox, patches: list[_FilePatch],
                        dry_run: bool) -> str:
    """Validate every file, then (unless dry_run) write/delete. Atomic."""
    plan: list[tuple[_FilePatch, str | None]] = []  # (patch, new_content; None = delete)

    for fp in patches:
        target = sandbox.resolve(fp.path)
        if fp.is_create:
            if target.exists():
                raise ValueError(f"create failed: {fp.path} already exists")
            content = "\n".join(ln for h in fp.hunks for ln in h.new_lines) + "\n"
            plan.append((fp, content))
            continue
        if not target.is_file():
            raise ValueError(f"file not found: {fp.path}")
        old_text = target.read_text(encoding="utf-8")
        if fp.is_delete:
            old_lines = old_text.split("\n")
            if old_lines and old_lines[-1] == "":
                old_lines.pop()  # trailing newline artifact of split()
            expected = [ln for h in fp.hunks for ln in h.old_lines]
            if old_lines != expected:
                raise ValueError(
                    f"delete failed: {fp.path} content does not match the diff exactly"
                )
            plan.append((fp, None))
            continue

        old_lines = old_text.split("\n")
        trailing_newline = old_lines and old_lines[-1] == ""
        if trailing_newline:
            old_lines.pop()

        result: list[str] = []
        src = 0
        for idx, hunk in enumerate(fp.hunks, start=1):
            pos = _find_position(old_lines, hunk)
            if pos is None:
                raise ValueError(
                    f"hunk #{idx} in {fp.path} does not apply: context lines not found "
                    f"near line {hunk.old_start} (read the file and regenerate the diff)"
                )
            result.extend(old_lines[src:pos])
            result.extend(hunk.new_lines)
            src = pos + len(hunk.old_lines)
        result.extend(old_lines[src:])

        eol = "\r\n" if "\r\n" in old_text else "\n"
        new_text = eol.join(result)
        if trailing_newline:
            new_text += eol
        plan.append((fp, new_text))

    if dry_run:
        changed = sum(1 for _, content in plan if content is not None)
        return f"dry-run OK: {changed} file(s) validated, nothing written."

    for fp, content in plan:
        target = sandbox.resolve(fp.path)
        if content is None:
            target.unlink()
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

    created = [fp.path for fp, _ in plan if fp.is_create]
    deleted = [fp.path for fp, _ in plan if fp.is_delete]
    modified = [fp.path for fp, _ in plan if not fp.is_create and not fp.is_delete]
    summary = [f"Patch applied: {len(modified)} modified, {len(created)} created, {len(deleted)} deleted."]
    for label, paths in (("modified", modified), ("created", created), ("deleted", deleted)):
        summary.extend(f"  {label}: {p}" for p in paths)
    return "\n".join(summary)


class ApplyPatchTool(_WorkspaceTool):
    name = "apply_patch"
    description = (
        "Applies a git-style unified diff to the workspace: multiple files and "
        "multiple hunks per call, atomic (a bad hunk changes nothing), strict "
        "context matching. Supports file creation (--- /dev/null) and deletion "
        "(+++ /dev/null). Use for coordinated multi-hunk edits; for one simple "
        "replacement prefer edit_file."
    )
    inputs = {
        "patch": {"type": "string", "description": "Unified diff text (---/+++ headers and @@ hunks)."},
        "dry_run": {
            "type": "boolean",
            "description": "Validate only, write nothing. Default: false.",
            "optional": True,
            "nullable": True,
        },
    }
    output_type = "string"

    def forward(self, patch: str, dry_run: bool = False) -> str:
        try:
            patches = _parse_patch(patch)
            return _apply_file_patches(self.sandbox, patches, bool(dry_run))
        except ValueError as e:
            return f"[apply_patch] {e}"
