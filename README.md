# PyAgent

**A modular Python Agent Runtime & Framework**

PyAgent is an independent, modular Python project for learning, designing, and building agent systems from the runtime layer up. Its goal is to provide a reusable foundation for model interaction, tool execution, context construction, run-state management, persistence, and—later—workflow orchestration and multi-agent collaboration.

> **Project status: M0-M10 roadmap complete (420+ tests).** The full runtime is implemented and tested: bounded agent loop, tool runtime with permission gates, context engine, SQLite checkpointing, coding agent, planner/workflow engine, memory store, supervisor multi-agent, MCP integration (self-written + SDK transports), tracing/metrics, an eval harness, and an installable package with a `pyagent` CLI. See the roadmap below for per-milestone scope.

## Why PyAgent?

An agent framework is more than an LLM API wrapper. A useful runtime must coordinate several concerns:

- **Model interaction:** normalize different model providers and response formats.
- **Tool execution:** register tools, validate arguments, enforce permissions, execute calls, and return results.
- **Context construction:** decide which instructions, messages, observations, and memories are sent to the model on each turn.
- **Run-state management:** track the lifecycle of a task and persist enough information to inspect or resume it.
- **Execution control:** bound loops, handle failures, support cancellation, and decide when a run is complete.
- **Orchestration:** compose agents and deterministic workflows for more complex tasks.

PyAgent aims to make these responsibilities explicit and independently testable instead of hiding them inside one large agent class.

## Design goals

1. **Runtime first.** Build a reliable single-agent execution loop before adding complex orchestration.
2. **Provider independence.** Keep provider-specific API formats behind model adapters.
3. **Explicit state.** Separate session data, a single run's state, and tool-execution state.
4. **Controlled tool execution.** The model may request a tool; the runtime validates and authorizes it before execution.
5. **Context is a view, not the database.** Construct model context from state, memory, and the current request rather than treating the prompt as the system's only storage.
6. **Resumability by design.** Persist meaningful state transitions and define how interrupted work can be resumed safely.
7. **Incremental complexity.** Add memory, workflows, multi-agent execution, and integrations only after the core runtime is stable.
8. **Observable behavior.** Make model calls, tool calls, state transitions, and failures inspectable.

## Non-goals for the initial release

The first version will not attempt to:

- train, fine-tune, or host foundation models;
- implement an LLM inference engine;
- provide a distributed agent cluster or general-purpose task queue;
- build a vector database;
- implement autonomous self-improvement;
- reproduce every feature of a commercial coding agent;
- make arbitrary shell or filesystem access safe by relying on prompts alone.

## Architecture

The intended architecture separates reusable framework capabilities from concrete applications such as a coding agent or research agent.

```mermaid
flowchart TB
    APP[Application Layer\nCoding Agent / Research Agent / Other Apps]
    ORCH[Orchestration Layer\nPlanner / Workflow / Scheduler / Multi-Agent]
    RT[Agent Runtime\nAgent Loop / Execution Controller / Response Handler]
    MODEL[Model Adapter Layer\nBaseLLM / Provider Adapters / Streaming Parser]
    TOOL[Tool System\nRegistry / Dispatcher / Executor / Permissions]
    CTX[Context Engine\nBuilder / Token Budget / Compression]
    MEM[Memory Engine\nWriter / Retriever / Store]
    STATE[State & Persistence\nSession / Run State / Checkpoint / Event Log]
    OBS[Observability\nTracing / Logging / Metrics]
    EXT[External Systems\nLLM Providers / APIs / Filesystem / MCP Servers]

    APP --> ORCH
    APP --> RT
    ORCH --> RT
    RT --> MODEL
    RT --> TOOL
    RT --> CTX
    RT --> MEM
    RT --> STATE
    RT --> OBS
    MODEL <--> EXT
    TOOL <--> EXT
    MEM <--> STATE
    CTX --> MODEL
```

### Layer responsibilities

| Layer | Main responsibility | Planned components |
|---|---|---|
| Application | Assemble a concrete agent product | Coding Agent, Research Agent, CLI/API entry points |
| Orchestration | Coordinate multi-step and multi-agent work | Planner, Workflow Engine, Scheduler, Supervisor |
| Agent Runtime | Drive a run and coordinate framework components | Agent, AgentRuntime, AgentLoop, ExecutionController |
| Model Adapter | Normalize model-provider interaction | BaseLLM, provider adapters, response schemas, streaming parser |
| Tool System | Safely route and execute tool requests | BaseTool, ToolRegistry, Dispatcher, Executor, PermissionManager |
| Context Engine | Build the model input for each turn | ContextBuilder, TokenCounter, Compressor, ToolOutputManager |
| Memory Engine | Store and retrieve reusable information | MemoryWriter, MemoryRetriever, MemoryStore |
| State & Persistence | Track and persist execution state | SessionState, RunState, ToolExecutionState, CheckpointStore |
| Observability | Make execution inspectable | Events, traces, logs, metrics |

### Core runtime flow

A typical agent run is expected to follow this lifecycle:

```mermaid
flowchart TD
    A([User request]) --> B[Create or load session and run state]
    B --> C[Build model context]
    C --> D[Call model]
    D --> E{Response type?}
    E -->|Final response| F[Validate completion and store result]
    E -->|Tool call| G[Validate tool name and arguments]
    G --> H[Check permission and execution policy]
    H -->|Denied / needs approval| I[Create denial or approval event]
    H -->|Allowed| J[Execute tool]
    J --> K[Normalize tool result]
    I --> L[Update state and persist checkpoint]
    K --> L
    L --> M{Continue run?}
    M -->|Yes| C
    M -->|No| F
    F --> N([Return run result])
```

The runtime—not the model—owns iteration limits, cancellation, timeouts, permission checks, and terminal states. A tool call is a request from the model, not permission to execute code.

## Core concepts

### 1. Model adapter

`BaseLLM` is the provider-independent boundary between the runtime and model services. Provider-specific responses should be converted into framework-owned message and response types.

Planned responsibilities:

- send model requests;
- support tool definitions and tool-call responses;
- normalize finish reasons and usage information;
- expose streaming without leaking provider-specific chunk formats into the runtime;
- classify provider errors for retry or failure handling.

### 2. Tool system

The tool system separates the definition of a capability from its discovery, authorization, and execution.

```text
Tool Definition
      |
      v
ToolRegistry -> ToolDispatcher -> PermissionManager -> ToolExecutor
                                                        |
                                                        v
                                                   ToolResult
```

Planned responsibilities:

- register and discover tools;
- generate or expose parameter schemas;
- validate tool arguments;
- check policy and approval requirements;
- enforce timeout and concurrency limits;
- normalize success and failure results;
- record execution metadata.

### 3. Context engine

Context is the model input for a particular turn. It is built from multiple sources:

```text
System / Developer Instructions ─┐
Current User Input ────────────────┤
Run State and Recent Messages ─────┼──> ContextBuilder -> Model Messages
Retrieved Memory ─────────────────┤
Relevant Tool Observations ───────┘
```

The context engine will manage token budgets, message selection, history summarization, and oversized tool outputs. It should not become the canonical store for all conversation or execution data.

### 4. State and persistence

The initial design distinguishes three scopes:

| State scope | Purpose | Typical lifetime |
|---|---|---|
| Session state | Conversation/session metadata and durable session context | Across multiple runs |
| Run state | Messages, current task, iteration, observations, status | One task execution |
| Tool execution state | A particular tool call's input, status, result, and error | One tool execution and its recovery lifecycle |

The first persistence backend is planned to be SQLite. Checkpoints must preserve enough information to inspect and resume a run. Resuming a run must not blindly repeat side-effecting operations; tools that modify external state need idempotency or explicit reconciliation strategies.

### 5. Runtime and execution control

The runtime owns the execution lifecycle. The agent definition describes configuration; the runtime executes it; the loop performs repeated model interactions.

Responsibilities include:

- initialize or load run state;
- construct context and call the model;
- dispatch validated tool calls;
- append normalized observations;
- persist state transitions;
- enforce iteration, time, and usage limits;
- support pause, resume, and cancellation;
- return a structured run result.

### 6. Planning and workflows

Planning and workflow execution are intentionally outside the first MVP. The planned separation is:

- **Planner:** proposes a plan or task decomposition.
- **Workflow Engine:** validates and executes deterministic task dependencies, routing, and retries.
- **Scheduler:** controls readiness and concurrency of runnable tasks.

Model-generated plans must be validated before execution. The workflow engine should own execution order and constraints.

### 7. Multi-agent execution

Multi-agent support will be added after the single-agent runtime is stable. The initial target is a Supervisor–Worker pattern in which agents reuse the same runtime and differ by model configuration, tools, permissions, and task context.

Planned components include an agent registry, task dispatcher, message protocol, supervisor, and result aggregator. Shared state and concurrent writes will require explicit ownership and conflict rules.

## Planned repository structure

The directory layout below is the target structure. It will be introduced incrementally as modules are implemented.

```text
pyagent/
├── pyagent/
│   ├── core/                 # Shared messages, schemas, protocols, exceptions
│   ├── model/                # BaseLLM and provider adapters
│   │   └── providers/
│   ├── tools/                # Tool definitions, registry, dispatch, execution
│   │   └── builtin/           # Built-in tools
│   ├── context/              # Context construction and token budgeting
│   ├── state/                # Session/run/tool state and checkpoint interfaces
│   ├── runtime/              # Agent, AgentRuntime, loop, execution controller
│   ├── memory/               # Memory interfaces, writer, retriever, stores
│   ├── orchestration/        # Planner, workflow, graph, scheduler
│   ├── multi_agent/          # Supervisor, registry, communication
│   ├── persistence/          # SQLite and event-store implementations
│   ├── observability/        # Logging, tracing, metrics
│   └── integrations/         # External integrations such as MCP
├── applications/
│   └── coding_agent/         # Example coding-agent application
├── examples/
├── tests/
├── pyproject.toml
└── README.md
```

## MVP scope

The first milestone is a dependable single-agent runtime, not a full-featured autonomous coding product.

| Area | MVP target |
|---|---|
| Model | One working provider adapter behind a replaceable interface |
| Messages | Framework-owned message, response, and tool-call schemas |
| Tools | Registration, schema validation, dispatch, execution, normalized results |
| Context | Message assembly and a basic token-budget policy |
| State | Session state, run state, explicit run lifecycle |
| Persistence | SQLite checkpoint save/load |
| Runtime | Bounded agent loop, stop conditions, cancellation and error handling |
| Application | Minimal CLI coding agent with workspace-scoped file tools |
| Tests | Unit tests for core schemas, tool execution, state transitions, and runtime loop |

## Roadmap

- [x] **M0 — Contracts and architecture:** define core schemas, module boundaries, and error model.
- [x] **M1 — Agent Core:** model adapter, message protocol, and bounded Agent Loop.
- [x] **M2 — Tool Runtime:** registry, schemas, dispatcher, executor, permissions, timeout handling.
- [x] **M3 — Context Engine:** context builder, token budgeting, tool-output handling, basic history trimming.
- [x] **M4 — State & Persistence:** session/run state, SQLite checkpoint, pause/resume semantics.
- [x] **M5 — Coding Agent:** workspace-aware file tools, code search, controlled shell, edit and test workflow.
- [x] **M6 — Planning & Workflow:** task decomposition, DAG validation, conditional routing, scheduling.
- [x] **M7 — Memory:** persistent memory, retrieval, update and expiration policies.
- [x] **M8 — Multi-Agent:** supervisor, workers, task dispatch, communication and aggregation.
- [x] **M9 — Integrations & production hardening:** MCP client (self-written stdio transport + optional official-SDK adapter behind one contract), tracing (JSONL spans, live + event-stream replay), metrics (labeled counters, cached-token accounting), evaluation harness, packaging (`pip install`, `pyagent` CLI), optional FastAPI service wrapper.
- [x] **M10 — Product-grade toolset & agents (workspace app):** `python_exec` (isolated interpreter, dangerous-code approval gate), `web_fetch`/`web_search` (zero-dependency urllib; pluggable Tavily/Brave backends with keyless DuckDuckGo fallback, SSRF guard), `todo_write`/`todo_read` (session-persistent task list with UI panel), `apply_patch` (multi-file/multi-hunk unified diffs, atomic), `ask_user` (mid-run human questions via SSE cards + respond endpoint), `task` (ephemeral restricted subagent delegation), an interactive approval gate replacing the fail-closed placeholder (dangerous shell/python → approval card, timeout denies), and six Chinese preset role agents (assistant/coder/researcher/reviewer/planner/supervisor).

## Planned technology choices

| Technology | Intended use |
|---|---|
| Python 3.10+ (3.12 preferred) | Main language and async runtime |
| `asyncio` | Asynchronous execution and concurrency control |
| Pydantic | Input validation and structured schemas |
| `httpx` | Async HTTP client for provider adapters |
| OpenAI-compatible API | Initial model integration path |
| SQLite | Initial checkpoint and metadata storage |
| `pytest` | Unit and integration tests |
| FastAPI | Optional service interface after the core runtime |

These are initial design choices, not a statement that all dependencies or integrations are already implemented. Exact minimum versions will be pinned in `pyproject.toml` when the project scaffold is created.

## Development principles

- Keep the framework independent from any third-party Agent Framework.
- Use interfaces and dependency injection at provider and storage boundaries; avoid unnecessary abstraction elsewhere.
- Keep model-specific protocol conversion inside adapters.
- Keep tools deterministic where possible and make side effects explicit.
- Treat model output, tool arguments, retrieved documents, and external content as untrusted input.
- Make state transitions explicit and testable.
- Do not silently retry non-idempotent operations.
- Prefer a small working vertical slice over broad but unfinished modules.

## Security considerations

A coding agent can read files, modify a workspace, and execute commands. These capabilities must be restricted by the application and runtime.

The planned security model includes:

- workspace-scoped filesystem access;
- explicit allow/deny/approval policies for tools;
- command and process timeouts;
- bounded output and resource usage;
- careful handling of secrets and environment variables;
- audit events for sensitive operations;
- approval gates for destructive or externally visible actions;
- isolation for untrusted code execution where feasible.

Prompt instructions alone are not a security boundary. The runtime and operating environment must enforce permissions.

## Testing strategy

Testing will be organized by layer:

1. **Unit tests:** schemas, state transitions, token-budget logic, tool validation, and error normalization.
2. **Runtime tests:** mocked model responses for final answers, multiple tool calls, malformed calls, provider errors, cancellation, and iteration limits.
3. **Persistence tests:** checkpoint round trips, interrupted runs, and resume behavior.
4. **Integration tests:** real provider adapters and selected tools, guarded by environment configuration.
5. **Task evaluations:** a fixed set of coding tasks measured for completion, tool correctness, recovery, latency, and usage.

Model-driven evaluations should record prompts, model identifiers, tool calls, observations, state transitions, and outcomes so regressions can be investigated.

## Contributing

The project is in its architecture stage. Before contributing a new subsystem, please:

1. identify the responsibility it owns;
2. define its input/output contracts;
3. explain which existing module should call it;
4. add tests for success, failure, and boundary behavior;
5. document any persistence or security implications.

Contribution guidelines, code style, and release policy will be added when the repository scaffold is ready.

## License

To be decided before the first public release.
