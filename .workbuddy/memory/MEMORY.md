# PyAgent 项目长期记忆

## 项目概况
- D:/work/pyagent — 自研模块化 Python Agent Runtime & Framework（见根 README.md）
- 目标：从运行时层自底向上构建，不依赖第三方 Agent 框架
- 技术栈：Python 3.12+ / asyncio / Pydantic / httpx / SQLite / pytest / FastAPI(后期)
- 核心原则：运行时拥有控制权（迭代上限、取消、权限校验）；模型输出/工具参数视为不可信输入；上下文是视图不是数据库；可恢复性（checkpoint + 幂等/对账）

## 阶段任务（M0-M9）
- M0 契约与架构：核心 schema（消息/响应/工具调用）、模块边界、错误模型
- M1 Agent Core：BaseLLM + OpenAI 兼容适配器 + 有界 Agent Loop
- M2 工具运行时：Registry/Dispatcher/PermissionManager/Executor、Pydantic 校验、超时
- M3 上下文引擎：ContextBuilder、token 预算、历史裁剪
- M4 状态与持久化：Session/Run/ToolExec 三层状态、SQLite checkpoint、暂停恢复
- M5 Coding Agent：工作区文件工具、受控 shell、CLI
- M6 规划与工作流 | M7 记忆引擎 | M8 多 Agent（Supervisor-Worker）| M9 MCP/追踪/评测/打包

## 协作方式（用户明确要求）
- 用户希望**自己动手学习和复写**代码，不希望我直接代写整个实现
- 我的角色：按阶段搜寻优质开源项目中的相关源码片段，给出仓库/文件路径和学习要点，让用户自己去阅读、学习、复现
- 用户卡住时帮助解决具体问题（debug、设计讨论、代码评审）

## 推荐学习的开源参考（按阶段）
- M0/M1: HuggingFace smolagents（代码极简洁易读）、pydantic-ai（类型化 schema 设计）
- M2: smolagents Tool 基类、OpenHands 工具系统、MCP python-sdk
- M3: aider 历史管理、OpenHands condenser
- M4: LangGraph sqlite checkpointer
- M5: OpenHands 文件/shell 工具、aider edit 格式
