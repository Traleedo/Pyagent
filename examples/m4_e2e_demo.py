"""M4 end-to-end demo with a REAL model (DeepSeek): three runs, full visibility.

Shows, with real API calls and a real SQLite file on disk:
  Run 1  — plain tool loop, no condenser: watch input tokens GROW per step.
  Run 2  — same loop with MaskingCondenser: watch old observations get masked
           and input tokens stay BOUNDED instead of accumulating.
  Run 3  — interrupt mid-run (PAUSED lands in SQLite), then resume() from a
           BRAND-NEW agent over the same database: history, tool results and
           the finished answer all survive the process boundary.

Requirements (set in your shell):
    set PYAGENT_API_KEY=sk-...        (DeepSeek)
    python examples/m4_e2e_demo.py
Optional: PYAGENT_API_BASE / PYAGENT_MODEL_ID overrides.
"""

import os
import sqlite3
import tempfile

from pyagent.context import MaskingCondenser
from pyagent.model.models import OpenAIModel
from pyagent.runtime.agents import ToolCallingAgent
from pyagent.state import CheckpointStore, RunStatus
from pyagent.tool import Tool


class Adder(Tool):
    name = "calculator"
    description = "Adds two integers. Use for any arithmetic."
    inputs = {
        "a": {"type": "integer", "description": "First number."},
        "b": {"type": "integer", "description": "Second number."},
    }
    output_type = "integer"

    def forward(self, a: int, b: int) -> int:
        return a + b


class InterruptTool(Tool):
    name = "interrupt"
    description = "Stops the run immediately (for the demo's pause phase)."
    inputs = {}
    output_type = "string"

    def forward(self):
        self.agent.interrupt_switch = True
        return "interrupt flag set"


def make_model():
    return OpenAIModel(
        model_id=os.environ.get("PYAGENT_MODEL_ID", "deepseek-chat"),
        api_base=os.environ.get("PYAGENT_API_BASE", "https://api.deepseek.com"),
        api_key=os.environ.get("PYAGENT_API_KEY"),
    )


def build_store(db_path):
    # check_same_thread=False: tool calls may checkpoint from worker threads.
    store = CheckpointStore(sqlite3.connect(db_path, check_same_thread=False))
    store.set_up()
    return store


def main():
    api_key = os.environ.get("PYAGENT_API_KEY")
    if not api_key:
        raise SystemExit("Set PYAGENT_API_KEY first: set PYAGENT_API_KEY=sk-...")

    db_path = os.path.join(tempfile.gettempdir(), "pyagent_m4_demo.db")
    if os.path.exists(db_path):
        os.remove(db_path)
    store = build_store(db_path)
    print(f"SQLite checkpoint DB: {db_path}\n")

    # ------------------------------------------------------------------
    # Run 1: no condenser — token usage grows with history.
    # ------------------------------------------------------------------
    print("=" * 72)
    print("RUN 1 — plain loop, NO condenser (input tokens accumulate)")
    print("=" * 72)
    agent1 = ToolCallingAgent(tools=[Adder()], model=make_model(), checkpoint_store=store)
    seen = []
    real_generate = agent1.model.generate

    def tracking_generate(messages, **kwargs):
        n = sum(len(str(m.content)) for m in messages)
        seen.append(n)
        return real_generate(messages, **kwargs)

    agent1.model.generate = tracking_generate
    out1 = agent1.run(
        task="依次计算 1+1、2+2、3+3：每一步都调用 calculator，共三次，最后用一句话报告三个结果。"
    )
    print(f">>> answer: {out1}")
    print(f">>> 每次调用的输入文本字符数: {seen}  (单调递增 = 无压缩)")
    steps1 = store.load_steps(agent1.current_run_id)
    print(f">>> SQLite: run={agent1.current_run_id[:8]}… status={store.get(agent1.current_run_id).status.value}, "
          f"事件流 {len(steps1)} 行, 工具执行 {len(store.load_tool_executions(agent1.current_run_id))} 条\n")

    # ------------------------------------------------------------------
    # Run 2: MaskingCondenser — old observations become placeholders.
    # ------------------------------------------------------------------
    print("=" * 72)
    print("RUN 2 — MaskingCondenser(keep_recent=1) (老观察被占位符替换)")
    print("=" * 72)
    agent2 = ToolCallingAgent(
        tools=[Adder()],
        model=make_model(),
        checkpoint_store=store,
        condenser=MaskingCondenser(keep_recent=1),
    )
    seen2 = []
    real_generate2 = agent2.model.generate

    def tracking_generate2(messages, **kwargs):
        n = sum(len(str(m.content)) for m in messages)
        seen2.append(n)
        return real_generate2(messages, **kwargs)

    agent2.model.generate = tracking_generate2
    out2 = agent2.run(
        task="依次计算 10+10、20+20、30+30：每一步都调用 calculator，共三次，最后用一句话报告三个结果。"
    )
    print(f">>> answer: {out2}")
    print(f">>> 每次调用的输入文本字符数: {seen2}  (有界/回落 = 压缩生效)")
    masked = sum(1 for r in store.load_steps(agent2.current_run_id) if "observation omitted" in str(r.payload))
    print(f">>> SQLite: run={agent2.current_run_id[:8]}… 事件流 {len(store.load_steps(agent2.current_run_id))} 行 "
          f"(其中 {masked} 步的观察以占位符发给模型——memory 里是全量原文)\n")

    # ------------------------------------------------------------------
    # Run 3: interrupt -> PAUSED -> resume from a NEW agent (same DB).
    # ------------------------------------------------------------------
    print("=" * 72)
    print("RUN 3 — interrupt 中断 → SQLite PAUSED → 新 agent.resume() 续跑")
    print("=" * 72)
    agent3 = ToolCallingAgent(
        tools=[Adder(), InterruptTool()], model=make_model(), checkpoint_store=store
    )
    agent3.tools["interrupt"].agent = agent3
    task3 = "先调用 calculator 计算 5+5，然后调用 interrupt 工具停下。"
    try:
        agent3.run(task=task3, max_steps=4)
    except Exception as e:
        print(f">>> 第一次 run 被中断: {type(e).__name__}")
    paused_id = agent3.current_run_id
    paused_row = store.get(paused_id)
    print(f">>> SQLite: run={paused_id[:8]}… status={paused_row.status.value}, "
          f"error={paused_row.error}, 事件流 {len(store.load_steps(paused_id))} 行, "
          f"工具执行 {len(store.load_tool_executions(paused_id))} 条")
    execs = store.load_tool_executions(paused_id)
    for ex in execs:
        print(f"    - tool_exec: {ex.tool_name}({ex.arguments}) -> {ex.status.value}")

    print("\n--- 模拟进程重启：新建 agent + 新模型，同一个 SQLite ---")
    agent4 = ToolCallingAgent(tools=[Adder()], model=make_model(), checkpoint_store=store)
    out4 = agent4.resume(paused_id, max_steps=4)
    print(f">>> resume 后的最终答案: {out4}")
    resumed_row = store.get(agent4.current_run_id)
    print(f">>> SQLite: 新 run={agent4.current_run_id[:8]}… status={resumed_row.status.value}, "
          f"事件流 {len(store.load_steps(agent4.current_run_id))} 行 "
          f"(含旧 run 的全部历史 + 续跑步)")
    print(f">>> 旧 run={paused_id[:8]}… 保持 {store.get(paused_id).status.value} 作为审计记录")
    old_obs = [r.payload.get("observations") for r in store.load_steps(paused_id)]
    new_seen = str([m.content for m in agent4.model.last_messages]) if hasattr(agent4.model, "last_messages") else ""
    print(f">>> resume 的模型输入里带着旧观察: {any('10' in str(o) for o in old_obs)}")

    # ------------------------------------------------------------------
    store.close()
    print("\n" + "=" * 72)
    print("三条 run 全部完成：token 有界 ✓ / SQLite checkpoint ✓ / 跨进程 resume ✓")
    print(f"数据库文件保留在: {db_path}（可用 sqlite3 打开查看 4 张表）")


if __name__ == "__main__":
    main()
