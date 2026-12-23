"""M6 end-to-end demo with a REAL model (DeepSeek): Planner → validated spec → engine run.

Shows the full M6 loop:
  1. Planner converts a one-line task into a JSON WorkflowSpec (printed).
  2. The validator checks it (tool whitelist, acyclic, reachability).
  3. The engine executes it level by level, with real tool calls.
  4. The snapshot lands in SQLite (workflow_runs table).

Usage:
    set PYAGENT_API_KEY=sk-...
    python examples/m6_planner_demo.py [--workspace PATH]
"""

import argparse
import json
import os
import sqlite3
import tempfile
from pathlib import Path

from pyagent.planning import plan_workflow
from pyagent.tool import (
    GlobTool,
    GrepTool,
    ListDirTool,
    ReadFileTool,
    ShellTool,
    ToolRegistry,
    WorkspaceSandbox,
    WriteFileTool,
)
from pyagent.workflow import WorkflowEngine, WorkflowStore


def build_registry(workspace: str) -> ToolRegistry:
    sandbox = WorkspaceSandbox(workspace)
    registry = ToolRegistry()
    for tool in (
        ListDirTool(sandbox),
        GlobTool(sandbox),
        GrepTool(sandbox),
        ReadFileTool(sandbox),
        WriteFileTool(sandbox),
        ShellTool(sandbox, timeout=60),
    ):
        registry.register(tool)
    return registry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", default=None, help="Demo workspace (default: a temp dir).")
    args = parser.parse_args()

    api_key = os.environ.get("PYAGENT_API_KEY")
    if not api_key:
        raise SystemExit("Set PYAGENT_API_KEY first: set PYAGENT_API_KEY=sk-...")

    workspace = Path(args.workspace) if args.workspace else Path(tempfile.mkdtemp(prefix="pyagent_m6_"))
    (workspace / "src").mkdir(parents=True, exist_ok=True)
    (workspace / "src" / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    print(f"Workspace: {workspace}\n")

    from pyagent.model.models import OpenAIModel

    model = OpenAIModel(
        model_id=os.environ.get("PYAGENT_MODEL_ID", "deepseek-chat"),
        api_base=os.environ.get("PYAGENT_API_BASE", "https://api.deepseek.com"),
        api_key=api_key,
    )

    registry = build_registry(str(workspace))
    task = "List the files in this workspace, then write a file named report.txt containing one line: 'N files found' (replace N with the real count)."

    print("=" * 72)
    print("PHASE 1 — Planner: task → JSON WorkflowSpec")
    print("=" * 72)
    spec = plan_workflow(model, task, registry)
    print(json.dumps(spec.to_dict(), indent=2, ensure_ascii=False))

    print("\n" + "=" * 72)
    print("PHASE 2 — Engine: execute the plan")
    print("=" * 72)
    store = WorkflowStore(workspace / ".pyagent" / "workflows.db")
    store.set_up()
    engine = WorkflowEngine(registry, checkpoint=store)
    result = engine.run(spec)

    print(f"\nstatus : {result.status}")
    print("outputs:")
    for node_id, output in result.outputs.items():
        print(f"  {node_id}: {str(output)[:100]}")
    print("timings:", {k: round(v, 2) for k, v in result.node_timings.items()})

    print("\nSQLite workflow_runs:")
    for row in store.list_workflows():
        print(f"  {row['workflow_id']}  {row['status']}  {row['name']}")

    report = workspace / "report.txt"
    print(f"\nreport.txt exists on disk: {report.exists()}")
    if report.exists():
        print(f"report.txt content: {report.read_text(encoding='utf-8').strip()!r}")
    store.close()


if __name__ == "__main__":
    main()
