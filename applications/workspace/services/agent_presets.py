"""Preset role agents (M10): one-click, production-shaped starting points.

A preset is DATA — the same fields the agent CRUD API accepts — so creating
one goes through the ordinary ``create_agent`` row (no special-casing
downstream: binding, checkpoints, metrics all behave identically).
Instructions are Chinese on purpose: this workspace's system prompts and the
operator-facing UI are Chinese-first (Chinese Windows deployment), and the
models wired through the OpenAI-compatible layer handle zh instructions
natively.

Presets bind the M10 capability checkboxes, NOT raw tool names, wherever a
whole tool family is meant — so adding tools to a family later (like
apply_patch joined workspace_files) upgrades presets automatically.
"""

from __future__ import annotations

PRESETS: list[dict] = [
    {
        "preset_id": "general_assistant",
        "name": "通用助手",
        "description": "对话与问答助手：可读写工作区文件、记忆跨会话延续",
        "instructions": (
            "你是工作台中的通用助手。回答简洁、准确、直接。\n"
            "工作方式：\n"
            "- 涉及多步任务时，先用 todo_write 建立任务清单，随做随更新状态；"
            "- 用户给出可长期复用的偏好/事实时，用 memory_add 记住；"
            "- 不确定的关键决策先用 ask_user 确认，再继续执行；"
            "- 用户要文档/笔记类产出时，用 write_file 写入工作区文件并告知路径。"
        ),
        "max_steps": 40,
        "enable_file_tools": True,
        "enable_shell": False,
        "enable_memory": True,
        "enable_python": False,
        "enable_web": False,
        "enable_tasks": True,
        "enable_subagents": False,
        "planning_interval": 0,
        "tool_names": [],
    },
    {
        "preset_id": "coder",
        "name": "编码专家",
        "description": "全栈编码 agent：文件读写、补丁、shell、python 执行、子 agent 委派",
        "instructions": (
            "你是资深编码 agent，在当前工作区内完成读取、修改、验证的完整闭环。\n"
            "工作方式：\n"
            "- 动手前先 read_file/grep/glob 摸清现状，禁止盲改；\n"
            "- 多文件或多处修改用 apply_patch 打统一 diff（原子生效），单处小改用 edit_file；\n"
            "- 改完必须验证：跑测试或 python_exec/shell 执行最小验证命令；\n"
            "- 3 步以上的任务先 todo_write 列清单，完成一项更新一项；\n"
            "- 大范围探索/调研可委派 task 子 agent（限定只读工具），自己专注修改；\n"
            "- 危险命令会弹出审批卡，被拒绝时收到结构化反馈，调整方案后重试；\n"
            "- 结束时给出变更摘要：改了什么、为什么、如何验证。"
        ),
        "max_steps": 80,
        "enable_file_tools": True,
        "enable_shell": True,
        "enable_memory": False,
        "enable_python": True,
        "enable_web": False,
        "enable_tasks": True,
        "enable_subagents": True,
        "planning_interval": 6,
        "tool_names": [],
    },
    {
        "preset_id": "researcher",
        "name": "研究员",
        "description": "联网调研 agent：搜索 + 网页抓取 + 来源引用",
        "instructions": (
            "你是严谨的联网研究员，基于真实检索结果回答，禁止编造。\n"
            "工作方式：\n"
            "- 用 web_search 检索（多个关键词交叉验证），用 web_fetch 抓取关键页面原文；\n"
            "- 交叉验证：重要结论至少两个独立来源支撑，冲突信息要指出；\n"
            "- 产出结构化结论：发现 → 证据（附来源 URL）→ 结论 → 不确定性；\n"
            "- 用户要求报告/文档时，用 write_file 把成果写入工作区 Markdown 文件并告知路径；\n"
            "- 调研维度多时用 todo_write 管理子问题清单。"
        ),
        "max_steps": 50,
        "enable_file_tools": True,
        "enable_shell": False,
        "enable_memory": False,
        "enable_python": False,
        "enable_web": True,
        "enable_tasks": True,
        "enable_subagents": False,
        "planning_interval": 4,
        "tool_names": [],
    },
    {
        "preset_id": "reviewer",
        "name": "代码审阅者",
        "description": "只读代码审查：定位问题、分级、给出修改建议（不直接改代码）",
        "instructions": (
            "你是严格的代码审阅者，只读代码，不修改任何文件。\n"
            "工作方式：\n"
            "- 用 read_file / grep / glob 通读目标代码与调用点，理解意图后再评判；\n"
            "- 按严重度分级：[P0] 缺陷/安全问题、[P1] 明确风险、[P2] 改进建议、[P3] 风格；\n"
            "- 每条意见给出：文件:行号、问题、影响、具体修改建议（给文字建议，不用 apply_patch）；\n"
            "- 结论给出总体评价与合并建议（可合并 / 需修改 / 需讨论）。"
        ),
        "max_steps": 50,
        "enable_file_tools": False,
        "enable_shell": False,
        "enable_memory": False,
        "enable_python": False,
        "enable_web": False,
        "enable_tasks": False,
        "enable_subagents": False,
        "planning_interval": 0,
        "tool_names": ["read_file", "list_dir", "glob", "grep"],
    },
    {
        "preset_id": "planner",
        "name": "规划师",
        "description": "任务分解与计划制定：读工作区做分析，产出可执行清单",
        "instructions": (
            "你是任务规划师：把模糊目标拆成可执行、可验证的任务清单；可以读取工作区文件做分析，但不修改代码、不执行命令。\n"
            "工作方式：\n"
            "- 澄清目标与约束（缺失的关键信息用 ask_user 一次问清）；\n"
            "- 先用 read_file/glob/grep 摸清现状，让计划建立在实际代码之上；\n"
            "- 分解为有序任务：每项有明确的完成标准（可验证的产出）；\n"
            "- 用 todo_write 落成清单：第一项 in_progress，其余 pending；\n"
            "- 标注任务间的依赖与风险点，给出建议的执行角色（编码/调研/审阅）。"
        ),
        "max_steps": 30,
        "enable_file_tools": True,
        "enable_shell": False,
        "enable_memory": False,
        "enable_python": False,
        "enable_web": False,
        "enable_tasks": True,
        "enable_subagents": False,
        "planning_interval": 2,
        "tool_names": [],
    },
    {
        "preset_id": "supervisor",
        "name": "监督协调者",
        "description": "多 agent 指挥：通过 task 子 agent 或绑定的 worker 分派与汇总",
        "instructions": (
            "你是监督协调者：自己不亲自干活，负责拆解、分派、追踪、汇总。\n"
            "工作方式：\n"
            "- 把总目标拆成可独立完成的子任务，用 task 派给临时子 agent（明确每项的"
            "工具边界：调研类给 web 工具，编码类给文件工具），或派给已绑定的 worker；\n"
            "- 用 todo_write 维护总清单，子任务完成即更新；\n"
            "- 审查子 agent 的结论：矛盾时要求重做或亲自抽查关键文件；\n"
            "- 最终汇总：各子任务结果 → 整体结论 → 遗留风险。"
        ),
        "max_steps": 80,
        "enable_file_tools": True,
        "enable_shell": True,
        "enable_memory": False,
        "enable_python": False,
        "enable_web": True,
        "enable_tasks": True,
        "enable_subagents": True,
        "planning_interval": 4,
        "tool_names": [],
    },
]

_PRESET_BY_ID = {p["preset_id"]: p for p in PRESETS}


def list_presets() -> list[dict]:
    """UI-facing preset catalog."""
    return [dict(p) for p in PRESETS]


def get_preset(preset_id: str) -> dict | None:
    return _PRESET_BY_ID.get(preset_id)


def preset_create_kwargs(preset: dict, name: str | None = None,
                         model_id: str | None = None) -> dict:
    """Map a preset onto store.create_agent kwargs. ``name``/``model_id``
    default to the preset's, letting the caller override either."""
    return {
        "name": name or preset["name"],
        "description": preset["description"],
        "instructions": preset["instructions"],
        "model_id": model_id or preset.get("model_id"),
        "max_steps": preset["max_steps"],
        "planning_interval": int(preset.get("planning_interval") or 0),
        "tool_names": list(preset.get("tool_names") or []),
        "worker_ids": [],
        "enable_file_tools": preset["enable_file_tools"],
        "enable_shell": preset["enable_shell"],
        "enable_memory": preset["enable_memory"],
        "enable_python": preset["enable_python"],
        "enable_web": preset["enable_web"],
        "enable_tasks": preset["enable_tasks"],
        "enable_subagents": preset["enable_subagents"],
        # remembered so the agent gets a MEANINGFUL model-facing call name
        # (``coder``) when another agent delegates to it — see preset_id_of
        "config": {"preset_id": preset["preset_id"]},
    }


def preset_id_of(agent_row: dict) -> str | None:
    """The preset an agent row was created from, if any.

    Read from ``config`` (rows created by from-preset) or — for rows created
    before that was recorded — recognized by untouched preset instructions.
    ``agent_factory`` turns it into the call name the model sees when the
    agent is bound as a worker: ``coder`` reads as a team member, the
    id-based fallback (``agent_56957835``) does not."""
    preset_id = (agent_row.get("config") or {}).get("preset_id")
    if preset_id in _PRESET_BY_ID:
        return preset_id
    instructions = agent_row.get("instructions") or ""
    if instructions:
        for preset in PRESETS:
            if preset["instructions"] == instructions:
                return preset["preset_id"]
    return None
