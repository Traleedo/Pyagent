"""CLI entry for the coding agent (M5.4 minimal cut).

Usage (from the repo root, with PYAGENT_API_KEY set):

    python applications/coding_agent/cli.py --workspace PATH --task "..."
    python applications/coding_agent/cli.py --workspace PATH --list-runs
    python applications/coding_agent/cli.py --workspace PATH --resume RUN_ID
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from pathlib import Path

# Bootstrap: allow running this file directly from a repo checkout without
# installing the package (harmless when pyagent is already importable).
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pyagent.memory import MemoryStore  # noqa: E402
from pyagent.model.models import OpenAIModel  # noqa: E402
from pyagent.state import CheckpointStore  # noqa: E402

try:
    # Installed-package entry point (`pyagent` console script).
    from .agent import build_coding_agent, default_condenser, embedder_from_env  # noqa: E402
except ImportError:
    # Direct script run (`python applications/coding_agent/cli.py`): this
    # file's own directory is on sys.path, the sibling module is importable.
    from agent import build_coding_agent, default_condenser, embedder_from_env  # noqa: E402


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PyAgent Coding Agent (M5)")
    parser.add_argument("--workspace", default=".", help="Workspace directory the agent may touch.")
    parser.add_argument("--task", "-t", help="The coding task to run.")
    parser.add_argument("--resume", help="Run id of a PAUSED/INTERRUPTED run to continue.")
    parser.add_argument("--list-runs", action="store_true", help="List persisted runs and exit.")
    parser.add_argument("--db", help="Checkpoint database path. Default: <workspace>/.pyagent/checkpoints.db")
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--no-mask", action="store_true", help="Disable the default context condenser.")
    parser.add_argument("--no-shell", action="store_true", help="Deny the shell tool via permissions.")
    parser.add_argument("--no-memory", action="store_true", help="Disable long-term memory (M7).")
    parser.add_argument("--list-memory", action="store_true", help="List persisted memories and exit.")
    parser.add_argument("--model-id", default=os.environ.get("PYAGENT_MODEL_ID", "deepseek-chat"))
    parser.add_argument("--api-base", default=os.environ.get("PYAGENT_API_BASE", "https://api.deepseek.com"))
    parser.add_argument("--quiet", action="store_true", help="Suppress the step-by-step console output.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    workspace = Path(args.workspace).resolve()
    db_path = Path(args.db) if args.db else workspace / ".pyagent" / "checkpoints.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    # check_same_thread=False: parallel tool calls checkpoint from worker
    # threads; CheckpointStore's lock serializes every access.
    store = CheckpointStore(sqlite3.connect(str(db_path), check_same_thread=False))
    store.set_up()

    if args.list_runs:
        for row in store.list():
            print(f"{row['run_id']}  {row['status']:<16}  steps={row['steps_number']:<4}  {row['task'][:60]}")
        store.close()
        return 0

    memory_store = None
    embedder = embedder_from_env()
    if not args.no_memory:
        memory_store = MemoryStore(MemoryStore.default_path(workspace), embedder=embedder)
        memory_store.set_up()
        if args.list_memory:
            entries = memory_store.list(scope="project")
            if not entries:
                print("(no memories)")
            for e in entries:
                print(f"[{e.memory_id[:8]}] {e.title}: {e.content[:80]}")
            store.close(); memory_store.close()
            return 0

    if not args.task and not args.resume:
        print("Provide --task or --resume RUN_ID (see --help).")
        store.close()
        return 2

    api_key = os.environ.get("PYAGENT_API_KEY")
    if not api_key:
        print("Set PYAGENT_API_KEY first (DeepSeek by default; override with --api-base/--model-id).")
        store.close()
        return 2

    model = OpenAIModel(model_id=args.model_id, api_base=args.api_base, api_key=api_key)
    agent = build_coding_agent(
        workspace,
        model,
        checkpoint_store=store,
        memory_store=memory_store,
        condenser=None if args.no_mask else default_condenser(embedder, model=model),
        max_steps=args.max_steps,
        allow_shell=not args.no_shell,
        verbosity_level=0 if args.quiet else 1,
    )

    try:
        if args.resume:
            output = agent.resume(args.resume)
        else:
            output = agent.run(task=args.task)
    except Exception as e:
        print(f"Run failed: {type(e).__name__}: {e}")
        if agent.current_run_id:
            print(f"Run id (for resume): {agent.current_run_id}")
        store.close()
        return 1

    print("\n" + "=" * 72)
    print("FINAL ANSWER:")
    print(output)
    if agent.current_run_id:
        status = store.get(agent.current_run_id)
        print(f"\nrun_id: {agent.current_run_id}  status: {status.status.value if status else '?'}")
        print(f"checkpoint db: {db_path}  (resume with --resume {agent.current_run_id})")
    store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
