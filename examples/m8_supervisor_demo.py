"""M8 end-to-end demo with a REAL model (DeepSeek): supervisor + two workers.

The team:
  - supervisor : a coordinator agent (build_supervisor_agent) with a budget
  - researcher : read-only worker (list/glob/grep/read)
  - coder      : writing worker (write_file/edit_file/read_file + shell)

They share one MemoryStore (M8.3 blackboard): facts recorded by one worker are
injected into the other workers' system prompts.

Usage:
    set PYAGENT_API_KEY=sk-...
    python examples/m8_supervisor_demo.py [--workspace PATH]
"""

import argparse
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pyagent.memory import MemoryStore
from pyagent.model.models import OpenAIModel
from pyagent.multi_agent import AgentRegistry
from pyagent.multi_agent.supervisor import SupervisorWorker, build_supervisor_agent

from applications.coding_agent.agent import build_coding_agent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", default=None)
    args = parser.parse_args()

    api_key = os.environ.get("PYAGENT_API_KEY")
    if not api_key:
        raise SystemExit("Set PYAGENT_API_KEY first: set PYAGENT_API_KEY=sk-...")

    workspace = Path(args.workspace) if args.workspace else Path(__file__).resolve().parents[1] / "_m5_demo"
    workspace.mkdir(parents=True, exist_ok=True)
    print(f"Workspace: {workspace}\n")

    model = OpenAIModel(
        model_id=os.environ.get("PYAGENT_MODEL_ID", "deepseek-chat"),
        api_base=os.environ.get("PYAGENT_API_BASE", "https://api.deepseek.com"),
        api_key=api_key,
    )

    # M8.3 blackboard: BOTH workers share this store.
    memory = MemoryStore(workspace / ".pyagent" / "memory.db")
    memory.set_up()

    def make_worker(name, description, whitelist, instructions, responses=None):
        agent = build_coding_agent(
            workspace,
            OpenAIModel(model_id=os.environ.get("PYAGENT_MODEL_ID", "deepseek-chat"),
                        api_base=os.environ.get("PYAGENT_API_BASE", "https://api.deepseek.com"),
                        api_key=api_key),
            name=name,
            memory_store=memory,
            tools_whitelist=whitelist,
            instructions=instructions,
            max_steps=12,
            verbosity_level=-1,
        )
        return agent, description

    researcher, researcher_desc = make_worker(
        "researcher", "Read-only investigator: lists and reads files, reports facts.",
        whitelist={"list_dir", "glob", "grep", "read_file", "memory_add", "memory_search"},
        instructions="You only INVESTIGATE and report facts. You never modify files.",
    )
    coder, coder_desc = make_worker(
        "coder", "Writes code and verifies it with the shell.",
        whitelist={"read_file", "write_file", "edit_file", "shell", "memory_add", "memory_search"},
        instructions="You WRITE files and VERIFY with the shell. Read files before editing them.",
    )

    registry = AgentRegistry()
    registry.register(researcher, description=researcher_desc)
    registry.register(coder, description=coder_desc)

    supervisor = build_supervisor_agent(
        OpenAIModel(model_id=os.environ.get("PYAGENT_MODEL_ID", "deepseek-chat"),
                    api_base=os.environ.get("PYAGENT_API_BASE", "https://api.deepseek.com"),
                    api_key=api_key),
        instructions="Delegate investigation to 'researcher' and all file changes to 'coder'.",
        verbosity_level=-1,
    )
    supervisor.verbosity_level = -1
    researcher.verbosity_level = -1
    coder.verbosity_level = -1

    team = SupervisorWorker(supervisor, registry, max_worker_calls=6)

    print("=" * 72)
    print("SUPERVISED RUN — supervisor decomposes, workers execute, budget=6")
    print("=" * 72)
    task = (
        "团队任务：\n"
        "1. 让 researcher 调查本工作区里有哪些文件，每个文件是做什么的。\n"
        "2. 让 coder 根据调查结果创建 SUMMARY.md（用中文为每个文件写一句话说明）。\n"
        "3. 汇总两人的结果给我。"
    )
    output = team.run(task)

    print("\n" + "=" * 72)
    print("FINAL ANSWER (supervisor aggregation):")
    print(output)
    print(f"\nworker dispatches used: {team.worker_calls_used}/6")

    print("\n=== 黑板检查：worker 写入的记忆，新实例直接可见 ===")
    fresh_memory = MemoryStore(workspace / ".pyagent" / "memory.db")
    fresh_memory.set_up()
    for entry in fresh_memory.list(scope="project"):
        print(f"  [{entry.title}] {entry.content[:80]}")
    memory.close()


if __name__ == "__main__":
    main()
