# PyAgent Workspace — Agent 工作台

基于 PyAgent Runtime 构建的可视化 Agent 工作平台（`Cli` 分支）。**不修改 `pyagent/` 框架代码**，全部能力通过应用层组装（子类 + 工厂 + 事件翻译）接入真实 Runtime。

架构设计文档：[docs/workspace/ARCHITECTURE.md](../../docs/workspace/ARCHITECTURE.md)

## 快速启动

```bash
# 依赖：fastapi + uvicorn（本机已安装；模型密钥复用 coding-agent 环境约定）
set PYAGENT_API_KEY=sk-...                      # DeepSeek 默认；可用下两项覆盖
set PYAGENT_API_BASE=https://api.deepseek.com   # 可选
set PYAGENT_MODEL_ID=deepseek-chat              # 可选

python -m applications.workspace.main
# → http://127.0.0.1:8787
```

其他环境变量：`PYAGENT_WORKSPACE_HOME`（元数据目录，默认 `<repo>/.workspace`）、`PYAGENT_WORKSPACE_HOST/PORT`。

## 功能总览

| 页面 | 能力 | Runtime 接入点 |
|---|---|---|
| **Chat** | 多轮会话、流式输出、Markdown/代码块、工具调用卡片（Pending/Running/Success/Failed/Cancelled + 参数/结果/耗时）、Agent 切换、停止、重新生成 | `ToolCallingAgent.run(stream=True)` 生成器逐元素翻译为统一事件；工具经 `ToolDispatcher`；多 Agent 委派经 `managed_agents` |
| **Agents** | Agent CRUD、能力勾选（文件/Shell/记忆）、插件工具按名绑定、协作者（多 Agent 委派） | 装配为 `WorkspaceAgent`（checkpoint 修复版）；worker 经框架 managed-agents 路径 |
| **Workflows** | 定义 CRUD + 可视化编辑器（拖拽/连线/缩放、9 类节点、属性面板、校验、导入/导出、实例化） | 校验 + 编译在应用层；节点执行走真实 Runtime |
| **Tasks** | 实例管理（定义快照冻结）、运行参数、执行历史 | 每次运行独立执行记录 |
| **执行详情** | 节点状态画布、事件时间线、节点输出、人工输入弹窗、停止/断点恢复 | `WorkflowService` 执行器：tool 节点走 `ToolDispatcher`、agent 节点跑真实 Agent、llm 节点直连模型、human_input 暂停 |
| **Plugins** | 内置插件（文件/Shell/记忆）+ MCP 服务器（stdio JSON-RPC）、工具目录 + 参数 Schema、执行日志 | MCP 工具经框架桥 `register_mcp_server` 成为普通 Tool；运行中会话热注册 |
| **Settings** | 模型环境（密钥只显示是否配置）、服务信息、工作空间改名 | — |

## 统一事件协议（SSE）

```json
{"event": "tool_started", "session_id": "...", "execution_id": "...", "seq": 12, "ts": ..., "data": {...}}
```

聊天频道 `session:{id}`、执行频道 `execution:{id}`；`seq` 单调、事件先落库后推送、断线按 `since_seq` 回放（EventBroker 有界缓冲）。事件词表见 `applications/workspace/events.py`。

## 持久化

- 工作台元数据：`<repo>/.workspace/workspace.db`（工作空间/会话/消息/Agent/插件/工具日志/工作流定义/实例/执行/事件）
- Agent 运行 checkpoint：`<工作区根>/.pyagent/checkpoints.db`（框架 CheckpointStore，中断 → PAUSED，可恢复）
- 长期记忆：`<工作区根>/.pyagent/memory.db`（框架 MemoryStore）

## 测试

```bash
python -m pytest tests/test_workspace_store.py tests/test_workspace_api.py \
                 tests/test_chat_service.py tests/test_chat_api.py \
                 tests/test_plugin_service.py tests/test_workflow_service.py -q
# 32 passed —— FakeModel 驱动服务层 + FastAPI/SSE HTTP 层 + 真实 MCP stdio 服务器往返
```

## 当前边界（如实标注）

- 会话同一时刻一个运行（Runtime 为同步生成器，服务端以线程桥接 SSE）。
- 中断粒度 = 步骤边界；中断后「恢复执行」API 已就绪（checkpoint PAUSED → `resume()`），执行详情页对工作流提供恢复按钮，聊天恢复入口待接 UI。
- Shell 危险命令审批网关为 fail-closed（自动拒绝并反馈模型），交互式审批 UI 未实现。
- 工具失败的调用在聊天中即时可见（事件 + 落库），历史重放显示失败卡片。
- 单用户本地工作台，无鉴权/多租户。
