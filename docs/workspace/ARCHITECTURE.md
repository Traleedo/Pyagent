# PyAgent Agent Workspace — 架构设计（Cli 分支）

> 状态：**Phase 1–8 已交付**（Phase 2 `cc63c52`、Phase 3 `aef42a2`、Phase 4 `dec8aa3`、Phase 5+6 `761f792`、Phase 7 `92ade70`、Phase 8 = M10 产品级工具与 Agent 扩充）。本文档为 Phase 1 产出的设计基线，实现与设计的差异以代码为准；运行说明见 [applications/workspace/README.md](../../applications/workspace/README.md)。
> 交付要点：真实 Runtime 驱动（聊天流式/工具/多 Agent、工作流 9 类节点执行器、MCP 插件热注册）、事件先持久化后推送 + seq 回放、定义快照冻结的实例化、断点恢复。`pyagent/` 零修改。

---

## 1. 现状分析（Phase 1 调研结论）

### 1.1 已实现的核心模块清单（全部可复用，全部不动）

| 模块 | 关键类 | 对工作台的价值 |
|---|---|---|
| `pyagent/model/` | `BaseModel`、`OpenAIModel`（`generate`/`generate_stream`）、`ChatMessage`、`ChatMessageStreamDelta`、`agglomerate_stream_deltas` | 模型层直接用 `OpenAIModel`（OpenAI 兼容，DeepSeek 默认）。流式增量有现成 schema |
| `pyagent/runtime/agents.py` | `MultiStepAgent.run(task, stream=True, reset=…)`、`ToolCallingAgent`、`ToolCall`/`ToolOutput`/`ActionOutput`、`interrupt_switch`、`resume(run_id)`、`checkpoint_store`、`managed_agents` | **Chat 的执行内核**。`stream=True` 是同步 generator，yield 顺序：`StreamDelta*` → `ToolCall` → `ToolOutput` → … → `ActionStep`（带 error/timing/token）→ `FinalAnswerStep`。`interrupt_switch=True` 可中断；中断后 checkpoint 为 PAUSED，可 `resume()` |
| `pyagent/tool/` | `Tool`、`ToolRegistry`、`ToolDispatcher`（校验→权限→超时执行，永不抛异常，返回归一化 `ToolResult`）、`PermissionManager`（allow/deny/needs_approval + approval_handler）、`ToolExecutor`、内置文件工具（read/write/edit/glob/grep/listdir/shell + `WorkspaceSandbox` + `scan_dangerous_shell_command`） | **Plugin 系统的执行底座**。插件 = 往 registry 注册真实 `Tool`；权限、超时、日志挂钩全部现成 |
| `pyagent/state/` | `CheckpointStore`（SQLite，sessions/runs/steps/tool_executions 事件流）、`RunStatus`、`SessionState/RunState/ToolExecutionState` | 会话/运行的持久化与 resume。存储约定：`check_same_thread=False` + lock + WAL + 幂等 `set_up()` |
| `pyagent/workflow/` | `Graph`（builder）→ `WorkflowSpec`（编译产物）→ `WorkflowEngine`（层调度并发执行 + `WorkflowStore` 快照断点续跑）、`validate_workflow`/`topological_levels`、jinja 模板参数（`outputs.*`） | Workflow 层的参考实现。**但节点只有 `tool`/`condition` 两类、无事件流、无 Agent 节点** → 需要在应用层扩展（见 1.3） |
| `pyagent/multi_agent/` | `AgentRegistry`、`AgentTool`（worker 即 tool）、`SupervisorWorker`（预算制派发）、`build_supervisor_agent` | 多 Agent 协作。`MultiStepAgent.managed_agents` 原生支持 agent-as-tool 调用路径 |
| `pyagent/memory/` | `MemoryStore`（SQLite、scope+title upsert、CJK 安全搜索）、`make_memory_tools`、`CodingAgent` 的注入/自动提取 | 长期记忆：给 Agent 配置勾选即插 |
| `pyagent/context/` | `ContextBuilder` + `CondenserBase`/`ObservationTrimmer`/`TokenBudget` | 长对话上下文治理，Agent 构建时选配 |
| `pyagent/integrations/mcp/` | `StdioMcpTransport`（零依赖 JSON-RPC）、`SdkStdioTransport`（可选 SDK）、`register_mcp_server(registry, transport, name_prefix)`、`McpTool`（MCP 工具 → 普通 `Tool`，过同一权限门） | **Plugin 的第二形态：MCP 服务器即插件**，桥接已完全现成 |
| `applications/coding_agent/` | `build_coding_agent`（装配工厂范例）、`cli.py` | 应用层装配模式的参考模板 |

### 1.2 调用链（现状）

```
applications/coding_agent/cli.py
  └─ build_coding_agent(workspace, OpenAIModel(...), checkpoint_store, memory_store, condenser)
       └─ ToolCallingAgent(tools=[文件工具+shell], model, prompt_templates, permission_manager,
                           checkpoint_store, session_id, condenser/token_budget, managed_agents?)
            ├─ run(task, stream=True) → Generator[StreamDelta|ToolCall|ToolOutput|ActionStep|FinalAnswerStep]
            │    ├─ model.generate_stream(messages, tools_to_call_from=registry 视图)
            │    ├─ ToolDispatcher.dispatch(name, args, call_id)   # 校验→权限→超时
            │    └─ 每 step 后 _append_checkpoint_step + _checkpoint_progress
            └─ resume(run_id)   # 从事件流重建 memory+view，已完成的工具调用不重放
```

### 1.3 能力缺口（工作台必须补齐，全部在应用层解决）

| 缺口 | 说明 | 应用层对策（不改 pyagent/） |
|---|---|---|
| Runtime 事件没有 JSON 化 | generator yield 的是 Python 对象，UI 无法直接消费 | `chat_service` 消费 generator → 翻译为统一事件信封（见 §4） |
| Workflow 无事件流 | `WorkflowEngine.run()` 静默执行到结束，UI 无法逐节点展示 | 工作台自有 `WorkflowExecutor`（复用 pyagent 的层调度思想、`ToolDispatcher`、模板渲染），逐节点发事件、逐节点持久化 |
| Workflow 节点类型不足 | 仅 `tool`/`condition`；无 start/end/agent/llm/router/transform/human_input | 工作台自有节点 Schema 与执行器；tool 节点直接委托 `ToolDispatcher`，agent/llm 节点直接跑真实 Agent/Model |
| Workflow Definition/Instance/Execution 未分 | `WorkflowStore` 只有一张快照表 | 工作台 DB 三表分存；实例冻结定义快照，执行独立保存输入输出与事件 |
| 无 Workspace/Session/Message/Plugin 元数据层 | CheckpointStore 只管 run 级状态 | 工作台自有 SQLite 元数据库（沿用同一套存储约定） |
| 无 HTTP/流式接口 | 现在只有 CLI | FastAPI + SSE（依赖已在本机安装，见 §6） |
| `run()` 多轮续聊时 checkpoint 首行写错 | `reset=False` 时 `_append_checkpoint_step(self.memory.steps[0])` 把旧首步写进新 run 的第 0 行 | 工作台 `WorkspaceAgent` 子类覆写 `_append_checkpoint_step`：始终写 `memory.steps[-1]`（对既有调用点等价，对多轮修复） |
| 工具执行耗时 UI 侧拿不到 | `ToolOutput` 不携带 per-call duration | 服务端按 `call_id` 记录 `tool_started→tool_completed` 墙钟（含并行排队时间，如实标注） |
| AgentLogger 直连 rich Console | 流式场景下 rich Live 输出与 UI 无关 | 构建工作台 Agent 时传 `verbosity_level=0`（QUIET），UI 只依赖事件流，不依赖控制台渲染 |

---

## 2. 总体架构

```
┌─────────────────────────────── Browser (SPA, 无构建) ───────────────────────────────┐
│  左栏导航(Chat/Agents/Workflows/Tasks/Plugins/Settings) │ 中央工作区 │ 右栏上下文面板   │
│  状态全部来自 SSE 事件流 + REST 快照，禁止假数据                                                      │
└───────────────▲──────────────────────────────┬───────────────────────────────────────┘
        SSE (统一事件信封)                REST JSON (/api/*)
┌───────────────┴──────────────────────────────▼───────────────────────────────────────┐
│  applications/workspace  ——  工作台应用层（全部新增代码在此）                          │
│  ┌─────────┐  ┌──────────┐  ┌────────────┐  ┌──────────────┐  ┌────────────────┐    │
│  │ api/    │→ │ services/│→ │ store/     │  │ events.py    │  │ static/ (SPA)  │    │
│  │ FastAPI │  │ chat     │  │ SQLite 元数据│ │ 事件信封/序列号│  │ views/canvas/  │    │
│  │ routes  │  │ plugin   │  │ 会话/消息/   │  └──────────────┘  └────────────────┘    │
│  └─────────┘  │ workflow │  │ Agent/插件/  │                                          │
│               │ agent    │  │ 工作流/执行   │                                          │
│               │ model    │  └────────────┘                                           │
│               └────┬─────┘                                                            │
└────────────────────┼──────────────────────────────────────────────────────────────────┘
                     │ 只调用，不修改（只读依赖 + 子类扩展）
┌────────────────────▼──────────────────────────────────────────────────────────────────┐
│  pyagent/（保持原样）                                                                  │
│  runtime(ToolCallingAgent) · tool(Registry/Dispatcher/Permission) · model(OpenAIModel)│
│  state(CheckpointStore) · memory(MemoryStore) · multi_agent · context · integrations/mcp│
└────────────────────────────────────────────────────────────────────────────────────────┘
```

三条硬边界：
1. **UI 不含任何调度逻辑**：前端只有视图与事件渲染；执行、状态迁移、持久化全在 services 层。
2. **pyagent/ 只读**：扩展只能通过“子类 + 组装”（`WorkspaceAgent(ToolCallingAgent)`、工厂函数），框架升级时工作台不受影响。
3. **所有状态真实**：消息、工具状态、节点状态、耗时均来自 Runtime 真实事件/返回值，服务端落库后经 SSE 推送。

### 三层概念对应

| 产品概念 | 承载实现 |
|---|---|
| Workspace | `workspaces` 表（根目录、默认 Agent、设置）+ `WorkspaceContext`（运行时聚合：registry、agents、stores） |
| Agent Runtime | `chat_service`（会话→`WorkspaceAgent` 实例→run generator→事件流） |
| Workflow | `WorkflowDefinition`（JSON 文档）→ `WorkflowInstance`（冻结快照+参数）→ `WorkflowExecution`（节点状态机+事件日志） |

---

## 3. 数据模型（工作台元数据库 `<repo>/.workspace/workspace.db`）

```
workspaces(id, name, root_path, created_at, settings_json)
    1─<N sessions(id, workspace_id, agent_id, title, status active|archived, created_at, updated_at)
    1─<N agents(id, workspace_id, name, description, instructions, model_id, max_steps,
                tool_names_json, enabled_plugins_json, worker_ids_json(多Agent),
                enable_file_tools, enable_memory, enable_shell, config_json, created_at)
sessions 1─<N messages(id, session_id, role user|assistant|tool|system, content, tool_calls_json,
                tool_call_id, run_id, status pending|streaming|done|error|interrupted,
                token_usage_json, timing_json, seq, created_at)          # seq 保证前端可重放排序
plugins(id, workspace_id, kind builtin|mcp, name, description, config_json(命令/env/参数),
                enabled, status disconnected|connecting|connected|error, error_text,
                tools_json(发现的工具+inputSchema 快照), updated_at)
tool_logs(id, workspace_id, session_id, execution_id, tool_name, arguments_json,
                status success|failed|denied|timeout, duration_ms, error_text, created_at)
workflow_definitions(id, workspace_id, name, description, graph_json(nodes+edges+viewport),
                variables_json(输入参数 Schema), version, created_at, updated_at)
workflow_instances(id, definition_id, definition_snapshot_json,   -- 冻结：改定义不污染实例
                workspace_id, name, params_json, status created|running|waiting_input|
                success|error|interrupted, created_at)
workflow_executions(id, instance_id, status queued|running|waiting_input|success|
                error|interrupted, inputs_json, outputs_json, node_states_json,
                error_text, timing_json, created_at, updated_at)
execution_events(id INTEGER PK AUTOINCREMENT, execution_id, seq, event, data_json,
                created_at)                                               -- 断线重连按 seq 重放
```

关系：Workspace 1—N Session；Session N—1 Agent（会话可切换 Agent）；Agent N—N Tool（经 `tool_names_json` 引用 master registry）；Plugin 1—N Tool；Definition 1—N Instance（快照解耦）；Instance 1—N Execution；Execution 1—N ExecutionEvent。

Agent 级 run 状态继续用 pyagent `CheckpointStore`：每个 Workspace root 下 `<root>/.pyagent/checkpoints.db`（与 coding_agent 约定一致），中断恢复、工具执行审计直接复用。

---

## 4. 统一事件协议（SSE）

信封（`events.py`）：

```json
{"event": "tool_started", "session_id": "…", "execution_id": "…", "seq": 12, "ts": 1735000000.0,
 "data": {"call_id": "…", "tool_name": "read_file", "arguments": {"path": "README.md"}}}
```

| 事件 | 来源（真实依据） |
|---|---|
| `run_started` | chat_service 收到请求、构建 run |
| `message_started` / `message_delta` / `message_completed` | `ChatMessageStreamDelta`（首增量/增量/聚合完成）；planning 流增量同通道 |
| `planning_step` | `PlanningStep` yield（plan 文本 + token） |
| `tool_started` | `ToolCall` yield（call_id、name、arguments） |
| `tool_completed` | `ToolOutput` yield + 服务端墙钟时长 |
| `tool_failed` | ActionStep.error 且存在未闭合 call_id（Runtime 中工具异常以 step error 呈现） |
| `agent_handoff` | `ToolCall.name ∈ managed_agents`（真实多 Agent 委派） |
| `step_completed` | `ActionStep` yield（step_number、token_usage、timing、error） |
| `run_completed` | `FinalAnswerStep` + `agent.monitor.get_total_token_counts()` |
| `run_failed` / `execution_interrupted` | generator 抛出的 AgentError 族 / interrupt_switch 路径 |
| `workflow_started` / `node_started` / `node_completed` / `node_failed` / `node_skipped` / `workflow_completed` | WorkflowExecutor 逐节点发出（状态先落库再推送，断线按 seq 重放） |
| `execution_interrupted` | 执行器 stop 标志（节点间安全点）或 human_input 暂停 |

SSE 端点同时负责**回放**：`Last-Event-ID`/`?since_seq=` 之后从 `execution_events`/消息表补发，再接实时——刷新页面不丢历史。

---

## 5. 目录结构（新增；`pyagent/` 一行不动）

```
applications/workspace/
├── __init__.py
├── main.py                  # FastAPI app 工厂、静态挂载、uvicorn 入口（python -m applications.workspace.main）
├── config.py                # 路径、模型环境变量（PYAGENT_API_KEY/模型兼容 env 复用）
├── events.py                # 事件信封、枚举、seq 管理
├── store/
│   ├── __init__.py
│   ├── db.py                # SQLite 连接约定（check_same_thread=False+lock+WAL，仿 CheckpointStore）
│   └── workspace_store.py   # §3 全部表 + 行→dict 映射
├── services/
│   ├── __init__.py
│   ├── model_factory.py     # OpenAIModel 装配（env/config 驱动）
│   ├── agent_factory.py     # AgentConfig → WorkspaceAgent（工具装配、权限、worker、记忆、上下文治理）
│   ├── workspace_agent.py   # WorkspaceAgent(ToolCallingAgent)：通用系统提示 + checkpoint 修复覆写
│   ├── chat_service.py      # 会话/消息生命周期、run 线程、generator→事件翻译、stop/regenerate
│   ├── plugin_service.py    # builtin 工具集 + MCP 连接管理 → master ToolRegistry；工具日志
│   └── workflow_service.py  # 定义/实例/执行 CRUD + WorkflowExecutor（事件化节点执行、断点、人工输入）
├── api/
│   ├── __init__.py
│   ├── routes_core.py       # workspaces/agents/sessions/messages/settings
│   ├── routes_chat.py       # chat SSE、stop、regenerate
│   ├── routes_plugins.py    # plugins/tools/logs
│   └── routes_workflows.py  # definitions/instances/executions + 执行 SSE
├── static/
│   ├── index.html
│   ├── vendor/              # （仅当确有需要时放第三方纯静态库；目标为零第三方）
│   ├── css/
│   │   ├── tokens.css       # 设计令牌：深色优先 + 浅色主题变量
│   │   ├── layout.css       # 三栏骨架、响应式
│   │   └── components.css   # 按钮/卡片/输入/标签/滚动条等
│   └── js/
│       ├── main.js          # 布局壳 + hash 路由 + 主题切换
│       ├── api.js           # REST + SSE(fetch 流解析、Last-Event-ID 重连)
│       ├── store.js         # 轻量全局状态(事件订阅)
│       ├── ui.js            # h() DOM 构建、模态、toast、代码复制
│       ├── markdown.js      # 安全 Markdown 渲染(先转义) + 代码块
│       ├── canvas/
│       │   ├── graph_canvas.js   # 平移/缩放/拖拽/框选/SVG 连线
│       │   └── node_palette.js   # 节点面板与拖入
│       ├── components/
│       │   ├── sidebar.js        # 左栏导航+工作空间切换+会话列表
│       │   ├── context_panel.js  # 右栏：Agent 信息/运行状态/工具调用/日志
│       │   ├── tool_call_card.js # 工具执行组件(Pending/Running/Success/Failed/Cancelled+参数/结果/耗时)
│       │   └── status_dot.js
│       └── views/
│           ├── chat_view.js       # 会话+消息流+输入区+Agent 切换
│           ├── agents_view.js     # Agent 列表/创建/编辑/绑定工具
│           ├── workflows_view.js  # 定义列表
│           ├── workflow_editor.js # 可视化编辑器(canvas+属性面板+保存/导入/导出)
│           ├── tasks_view.js      # 实例列表/创建实例/参数配置
│           ├── execution_view.js  # 执行详情：节点状态/日志/输入输出/重放
│           ├── plugins_view.js    # 插件/工具/Schema/凭据/状态
│           └── settings_view.js   # 模型/工作空间设置
tests/
├── test_workspace_store.py      # 元数据层
├── test_chat_service.py         # FakeModel 驱动的 run→事件翻译、工具事件、stop
├── test_plugin_service.py       # 注册/绑定/禁用/MCP 描述(离线)
├── test_workflow_service.py     # 编译/校验/实例化/执行/快照解耦/人工输入/中断恢复
└── test_workspace_api.py        # FastAPI TestClient 冒烟(核心端点)
```

---

## 6. 技术选型与依赖（含引入理由）

| 依赖 | 用途 | 理由 |
|---|---|---|
| `fastapi` + `uvicorn` | HTTP/SSE 服务 | **本机已安装**（0.136/0.54），与 pyproject 现有“FastAPI: Optional service interface”规划一致；不新增安装负担 |
| SSE（`StreamingResponse`，手写 `text/event-stream` 帧） | 流式推送 | 不引入 websocket 库；单向推送够用，断线用 seq 重放补偿 |
| 前端：原生 ES Modules + CSS 变量，**零构建零框架** | SPA | ① 运行门槛最低：`python -m applications.workspace.main` 即起，无需 node_modules；② 代码全部可审计（符合项目“不引入不必要抽象/依赖”原则）；③ 应用规模可控（约 15 个 JS 模块）。已评估 React/Vite：收益是组件生态，代价是构建链与网络依赖，本场景不值得 |
| Markdown 渲染：自写 ~200 行安全渲染器 | 聊天正文 | 先 HTML 转义再渲染，杜绝注入；覆盖标题/列表/粗斜体/行内码/围栏代码块/表格基础款，明确标注能力边界 |
| SQLite（stdlib） | 元数据/执行事件 | 与框架持久化约定一致，无新依赖 |

`pyproject.toml` 计划新增 optional extra：`workspace = ["fastapi>=0.110", "uvicorn>=0.29"]`（仅声明，不强制）。

---

## 7. 关键机制设计

### 7.1 Chat 执行管线（chat_service）
- 会话首次激活 → `agent_factory` 构建 `WorkspaceAgent` 实例（缓存在 `session → agent` 表，服务生命周期内复用，保住 memory/上下文连续性）。
- 用户消息 → 后台线程跑 `agent.run(task, stream=True, reset=非首轮)`；主线程用 `queue` 把翻译后的事件推给 SSE 消费者；事件同时落 `messages`/`tool_logs`。
- **停止**：`agent.interrupt_switch = True`（Runtime 在步骤边界响应，checkpoint 记 PAUSED）→ 发 `execution_interrupted`；UI 提供“继续”→ `agent.resume(run_id)`。
- **重新生成**：丢弃最后一条 assistant 消息记录，重放上一条 user 任务（`reset=False`）。
- 多 Agent：Agent 配置可选 worker agents（同 workspace 其它 Agent）→ `managed_agents`；委派调用发 `agent_handoff` 事件。

### 7.2 Plugin 系统（plugin_service）
- master `ToolRegistry` = builtin 插件（文件工具组/记忆工具/…）+ 已连接 MCP 插件（`register_mcp_server`，工具名加 server 前缀防冲突）。
- Agent 绑定 = 配置里的工具名列表；工厂按名取实例传入。运行中的会话启用插件 → 直接向其 `tool_registry` 动态注册（registry 本就是活视图）。
- 权限：每 Agent 一组 `PermissionManager` 规则（deny 列表、shell 危险命令沿用 `scan_dangerous_shell_command` + approval handler，默认 fail-closed）。
- 调用日志：chat/workflow 服务在事件出口统一写 `tool_logs`。

### 7.3 Workflow 执行器（workflow_service.WorkflowExecutor）
- 定义编译：`graph_json` → 校验（唯一性/悬空引用/环/可达性，算法与 pyagent `validate_workflow` 同型）→ Kahn 层级。
- 节点执行：`tool` → `ToolDispatcher.dispatch`；`agent` → 真实 Agent `run()`；`llm` → 直接 `model.generate`（带 system/temperature 配置）；`condition`/`router` → 声明式比较（绝不 eval）；`transform` → 受限表达式（点路径映射/字符串模板/jinja 白名单渲染，复用 `render_state_template`）；`human_input` → 执行置 `waiting_input` 并持久化，API 提交输入后从断点续跑。
- 每节点完成即落库（node_states + events），崩溃最多丢当前层——沿用 M6.3 哲学；resume 跳过已完成节点。
- 实例化：`definition_snapshot_json` 冻结 + 参数默认值填充；执行历史完全独立。

### 7.4 前端状态同步
- 所有视图从 REST 快照初始化，SSE 增量更新；`seq` 单调，乱序丢弃；断线重连自动回放。
- 工具卡状态机 `pending → running → success|failed|cancelled` 只由 `tool_started/tool_completed/tool_failed/execution_interrupted` 驱动。

---

## 8. 已知限制（如实标注）

1. `run()` 为同步 generator：服务端以线程 + 队列桥接 SSE；单会话同一时刻一个 run（UI 锁定输入）。
2. 中断粒度 = 步骤边界（Runtime 设计如此，非工作台缺陷）。
3. `message_delta` 不含逐 token 计费；token 用量在 step/run 级给出。
4. MCP 插件以 stdio 服务器为主（框架当前支持面）。
5. 多用户/鉴权不在范围（本地单用户工作台）。

---

## 9. 分阶段落地映射

| Phase | 交付 |
|---|---|
| 2 | store/db + workspace_store、main.py、三栏布局壳、导航、工作空间/会话管理 REST + SPA 骨架 |
| 3 | model/agent 工厂、WorkspaceAgent、chat_service 事件化、chat_view + tool_call_card、SSE、停止/重生成 |
| 4 | plugin_service（builtin + MCP）、plugins_view、Agent 绑定工具、动态注册、tool_logs |
| 5 | workflow 编译/校验、graph_canvas、workflow_editor、保存/导入/导出 |
| 6 | 实例化（快照冻结）、WorkflowExecutor、execution_view、参数配置、历史与日志 |
| 7 | pytest 全套、异常路径、README/文档更新 |
| 8 | M10 产品级工具与 Agent：核心新增 `python_exec` / `web_fetch` / `web_search`（Tavily·Brave 可配 key，无 key 降级 DuckDuckGo）/ `todo_write`·`todo_read`（会话任务清单 + 右栏面板）/ `apply_patch`（多文件多 hunk 统一 diff，原子生效）/ `ask_user`（运行中提问）/ `task`（临时受限子 agent）；交互枢纽 `services/interaction.py`（SSE 审批卡 + `POST .../respond` + `GET .../pending` 重连恢复）替换危险命令 fail-closed 占位；`agents` 表新增 enable_python/web/tasks/subagents 列（ALTER TABLE 迁移）；6 个中文预置角色模板（`GET /api/agents/presets` + `from-preset` 一键创建）；新内建插件 `python`/`web`/`tasks` 自动播种到既有工作区 |
