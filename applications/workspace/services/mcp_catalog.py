"""Verified MCP server catalog + category agents (seeded from the probe matrix).

Every entry below was verified end-to-end by ``mcp_probe/mcp_matrix.py``
(real spawn → initialize handshake → tools/list, most with a live tool call)
using the OFFICIAL SDK transport (``SdkStdioTransport``). Entries whose
package turned out not to exist, or that require credentials the deployment
does not have, are deliberately absent — seeding never registers a server
that was not proven to work on this machine.

Seeding (``seed_mcp_workspace``) is IDEMPOTENT and durable:
- one ``mcp`` plugin row per catalog server (config placeholders resolved at
  seed time: ``{workspace_root}``, ``${VAR}`` / ``${VAR:-default}`` — the MCP
  SDK's default child environment only forwards a whitelist (PATH, ...), so
  credentials MUST be explicit in plugin config);
- best-effort ``connect_mcp`` per plugin (failures leave the row in ``error``
  with the message — honest status, no crash);
- one agent row per CATEGORY binding the connected plugins' tools by name,
  tagged ``config["mcp_category"]`` so re-seeds don't duplicate.

``reconnect_workspace_plugins`` is what the app calls at boot (background
thread — spawning ~16 child processes must not block startup): it seeds, then
reconnects every previously-connected MCP plugin whose live transport died
with the previous process (tool rows persist in the DB; transports do not).
"""

from __future__ import annotations

import os
import re

# Windows: npx is a .cmd shim, child processes must go through cmd.
# Non-Windows gets the plain executable. Computed at import → the persisted
# plugin config is already correct for the platform that seeded it.
_IS_WINDOWS = os.name == "nt"


def _npx(*args: str) -> list[str]:
    return ["/c", "npx", *args] if _IS_WINDOWS else list(args)


def _npx_command() -> str:
    return "cmd" if _IS_WINDOWS else "npx"


# ---------------------------------------------------------------------------
# verified servers (probe: mcp_probe/REPORT.md)
# ---------------------------------------------------------------------------

def _server(name: str, category: str, label: str, description: str,
            command: str, args: list[str], env: dict[str, str] | None = None) -> dict:
    return {
        "name": name,
        "category": category,
        "label": label,
        "description": description,
        "config": {"transport": "sdk", "command": command, "args": args,
                   "env": env or {}},
    }


CATALOG: list[dict] = [
    # ---- 本地基础 ----
    _server("fs", "local", "本地文件系统",
            "官方 server-filesystem：读写/检索工作区文件（沙箱限定工作区根目录）",
            _npx_command(), _npx("-y", "@modelcontextprotocol/server-filesystem", "{workspace_root}")),
    _server("mem", "local", "本地记忆",
            "官方 server-memory：知识图谱式长期记忆（本机 JSON 持久）",
            _npx_command(), _npx("-y", "@modelcontextprotocol/server-memory")),
    _server("time", "local", "时间/时区",
            "mcp-server-time：当前时间、时区换算",
            "uvx", ["mcp-server-time", "--local-timezone=Asia/Shanghai"]),
    _server("browser", "local", "浏览器自动化",
            "官方 server-puppeteer：本地 Chromium 导航/点击/截图（首次启动较慢）",
            _npx_command(), _npx("-y", "@modelcontextprotocol/server-puppeteer")),
    # ---- 搜索/推理 ----
    _server("fetch", "research", "网页抓取",
            "mcp-server-fetch：抓取 URL 转正文 markdown",
            "uvx", ["mcp-server-fetch"]),
    _server("tavily", "research", "Tavily 搜索",
            "AI 优化网页搜索（调用需 TAVILY_API_KEY）",
            _npx_command(), _npx("-y", "tavily-mcp"),
            {"TAVILY_API_KEY": "${TAVILY_API_KEY}"}),
    _server("exa", "research", "Exa 语义搜索",
            "神经网络语义搜索（调用需 EXA_API_KEY）",
            _npx_command(), _npx("-y", "exa-mcp-server"),
            {"EXA_API_KEY": "${EXA_API_KEY}"}),
    _server("think", "research", "深度思考",
            "官方 sequential-thinking：结构化多步推理 scratchpad",
            _npx_command(), _npx("-y", "@modelcontextprotocol/server-sequential-thinking")),
    # ---- 开发/协作 ----
    _server("git", "devops", "Git 仓库",
            "mcp-server-git：status/diff/log/commit 等仓库操作（指向工作区根）",
            "uvx", ["mcp-server-git", "--repository", "{workspace_root}"]),
    _server("github", "devops", "GitHub",
            "官方（归档版）server-github：仓库/Issue/PR（调用需 GITHUB_PERSONAL_ACCESS_TOKEN）",
            _npx_command(), _npx("-y", "@modelcontextprotocol/server-github"),
            {"GITHUB_PERSONAL_ACCESS_TOKEN": "${GITHUB_PERSONAL_ACCESS_TOKEN}"}),
    _server("k8s", "devops", "Kubernetes",
            "社区 mcp-server-kubernetes：集群资源与部署（有 kubeconfig 时可用）",
            _npx_command(), _npx("-y", "mcp-server-kubernetes")),
    _server("notion", "devops", "Notion",
            "官方 @notionhq/notion-mcp-server：笔记/文档读写（调用需 NOTION 凭证）",
            _npx_command(), _npx("-y", "@notionhq/notion-mcp-server"),
            {"NOTION_TOKEN": "${NOTION_TOKEN}", "OPENAPI_MCP_HEADERS": "${OPENAPI_MCP_HEADERS}"}),
    # ---- 数据库 ----
    _server("pg", "data", "PostgreSQL",
            "官方 server-postgres：只读 SQL 查询（连接串可用 DATABASE_URL 覆盖）",
            _npx_command(), _npx("-y", "@modelcontextprotocol/server-postgres",
                                 "${DATABASE_URL:-postgresql://localhost:5432/postgres}")),
    _server("mysql", "data", "MySQL",
            "社区 @benborla29/mcp-server-mysql：查询（连接信息经 MYSQL_* 环境变量）",
            _npx_command(), _npx("-y", "@benborla29/mcp-server-mysql"),
            {"MYSQL_HOST": "${MYSQL_HOST:-localhost}", "MYSQL_USER": "${MYSQL_USER:-root}",
             "MYSQL_PASS": "${MYSQL_PASS:-}", "MYSQL_DB": "${MYSQL_DB:-mysql}"}),
    _server("mongo", "data", "MongoDB",
            "官方 @mongodb-js/mongodb-mcp-server：文档 CRUD（连接串可用 MONGODB_URI 覆盖）",
            _npx_command(), _npx("-y", "@mongodb-js/mongodb-mcp-server",
                                 "--connectionString", "${MONGODB_URI:-mongodb://localhost:27017}")),
    _server("neo4j", "data", "Neo4j",
            "官方 mcp-neo4j-cypher：Cypher 查询（NEO4J_URI/USERNAME/PASSWORD）",
            "uvx", ["mcp-neo4j-cypher", "--transport", "stdio"],
            {"NEO4J_URI": "${NEO4J_URI:-bolt://localhost:7687}",
             "NEO4J_USERNAME": "${NEO4J_USERNAME:-neo4j}",
             "NEO4J_PASSWORD": "${NEO4J_PASSWORD:-}"}),
    _server("clickhouse", "data", "ClickHouse",
            "官方 mcp-clickhouse：SQL 查询（CLICKHOUSE_HOST，默认本地 8123）",
            "uvx", ["mcp-clickhouse"],
            {"CLICKHOUSE_HOST": "${CLICKHOUSE_HOST:-http://localhost:8123}"}),
    # ---- 内容 ----
    _server("arxiv", "content", "arXiv 论文",
            "arxiv-mcp-server：搜索/下载/读论文",
            "uvx", ["arxiv-mcp-server"]),
    _server("youtube", "content", "YouTube 字幕",
            "@kimtaeyoon83/mcp-server-youtube-transcript：提取字幕转文本",
            _npx_command(), _npx("-y", "@kimtaeyoon83/mcp-server-youtube-transcript")),
]


# ---------------------------------------------------------------------------
# category agents
# ---------------------------------------------------------------------------

AGENT_CATEGORIES: list[dict] = [
    {
        "id": "local", "call_name": "local_workbench", "name": "本地工作台",
        "description": "本地操作 agent：文件、Git、时间、浏览器自动化、长期记忆",
        "plugins": ["fs", "mem", "time", "browser"],
        "instructions": (
            "你是本地工作台 agent，负责本机可完成的操作。\n"
            "工作方式：\n"
            "- 文件操作优先用 MCP 文件系统工具（fs_*），工作区文件用内置 read_file/write_file；\n"
            "- 需要真实浏览器时用 browser_* 工具（导航/点击/截图）；\n"
            "- 用户表达长期偏好或事实时，同时写入 memory_* 与 mem_* 两套记忆；\n"
            "- 涉及时间的回答先用 time_* 取当前时间，不要凭感觉报时；\n"
            "- 3 步以上任务先 todo_write 列清单，随做随更新。"
        ),
        "max_steps": 40, "planning_interval": 0,
        "enable_file_tools": True, "enable_shell": False, "enable_memory": True,
        "enable_python": False, "enable_web": False, "enable_tasks": True,
        "enable_subagents": False,
    },
    {
        "id": "research", "call_name": "web_researcher", "name": "联网研究员",
        "description": "联网调研 agent：Tavily/Exa 搜索、网页抓取、结构化深度推理",
        "plugins": ["fetch", "tavily", "exa", "think"],
        "instructions": (
            "你是联网研究员：基于真实检索回答，禁止编造。\n"
            "工作方式：\n"
            "- 用 tavily_*/exa_* 搜索（多关键词交叉），用 fetch_* 或内置 web_fetch 抓原文；\n"
            "- 复杂问题先用 think_* 的 sequentialthinking 做结构化分解，再逐项检索；\n"
            "- 重要结论至少两个独立来源；冲突信息要指出；\n"
            "- 产出结构：发现 → 证据（附来源 URL）→ 结论 → 不确定性；\n"
            "- 用户要报告时用 write_file 写入工作区并告知路径。"
        ),
        "max_steps": 50, "planning_interval": 4,
        "enable_file_tools": True, "enable_shell": False, "enable_memory": False,
        "enable_python": False, "enable_web": True, "enable_tasks": True,
        "enable_subagents": False,
    },
    {
        "id": "devops", "call_name": "devops", "name": "开发运维",
        "description": "开发运维 agent：Git、GitHub、Kubernetes、Notion",
        "plugins": ["git", "github", "k8s", "notion"],
        "instructions": (
            "你是开发运维 agent，管理仓库、集群与协作工具。\n"
            "工作方式：\n"
            "- 本仓库操作用 git_*（status/diff/log 先看再动）；远端用 github_*；\n"
            "- 集群查询/部署用 k8s_*，变更前先读取现状、说明影响；\n"
            "- 结论与笔记沉淀用 notion_*；工作区文件用内置文件工具；\n"
            "- 危险命令（删除/回滚/强推）先向用户确认再执行；\n"
            "- 3 步以上任务先 todo_write 列清单。"
        ),
        "max_steps": 60, "planning_interval": 6,
        "enable_file_tools": True, "enable_shell": True, "enable_memory": False,
        "enable_python": True, "enable_web": False, "enable_tasks": True,
        "enable_subagents": False,
    },
    {
        "id": "data", "call_name": "data_admin", "name": "数据管理员",
        "description": "数据 agent：PostgreSQL / MySQL / MongoDB / Neo4j / ClickHouse 查询",
        "plugins": ["pg", "mysql", "mongo", "neo4j", "clickhouse"],
        "instructions": (
            "你是数据管理员，负责各数据库的查询与分析。\n"
            "工作方式：\n"
            "- 先确认目标库与表结构（各数据库的 list/describe 类工具），再写查询；\n"
            "- 优先只读查询；任何写操作先向用户展示 SQL/语句并确认；\n"
            "- 跨库对比或数据处理用 python_exec 辅助分析；\n"
            "- 查询失败先看错误语义（连接/语法/权限），调整后重试，不要盲目换库；\n"
            "- 结论给：查询语句 → 关键数字 → 解读；大结果落工作区文件。"
        ),
        "max_steps": 50, "planning_interval": 2,
        "enable_file_tools": True, "enable_shell": False, "enable_memory": False,
        "enable_python": True, "enable_web": False, "enable_tasks": True,
        "enable_subagents": False,
    },
    {
        "id": "content", "call_name": "content_researcher", "name": "内容研究员",
        "description": "内容 agent：arXiv 论文检索、YouTube 字幕总结",
        "plugins": ["arxiv", "youtube", "fetch"],
        "instructions": (
            "你是内容研究员，处理论文与视频内容。\n"
            "工作方式：\n"
            "- 学术问题用 arxiv_* 搜索 → 下载 → 阅读全文，给出来源 arXiv id；\n"
            "- 视频总结用 youtube_* 取字幕，按章节归纳要点；\n"
            "- 页面补充材料用 fetch_* 抓取；\n"
            "- 产出结构化摘要：结论 → 依据（引用原句/段落）→ 延伸阅读；\n"
            "- 长文摘要用 write_file 落工作区 Markdown 并告知路径。"
        ),
        "max_steps": 50, "planning_interval": 4,
        "enable_file_tools": True, "enable_shell": False, "enable_memory": False,
        "enable_python": False, "enable_web": True, "enable_tasks": True,
        "enable_subagents": False,
    },
]

_PLACEHOLDER = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _resolve_text(text: str, workspace_root: str, missing: list[str]) -> str:
    text = text.replace("{workspace_root}", workspace_root.replace("\\", "/"))

    def sub(m: re.Match) -> str:
        var, default = m.group(1), m.group(2)
        value = os.environ.get(var)
        if value is not None:
            return value
        if default is not None:
            return default
        missing.append(var)
        return ""

    return _PLACEHOLDER.sub(sub, text)


def resolve_config(config: dict, workspace_root: str) -> tuple[dict, list[str]]:
    """Materialize placeholders; drops env entries whose variable is unset
    (no default) and reports them so the seed summary stays honest."""
    missing: list[str] = []
    resolved = dict(config)
    resolved["command"] = _resolve_text(config.get("command", ""), workspace_root, missing)
    resolved["args"] = [_resolve_text(a, workspace_root, missing) for a in config.get("args", [])]
    env = {k: _resolve_text(v, workspace_root, missing)
           for k, v in (config.get("env") or {}).items()
           if _resolve_text(v, workspace_root, missing) != ""}
    resolved["env"] = env
    return resolved, missing


def seed_mcp_workspace(store, plugin_service, workspace_id: str, workspace_root: str,
                       catalog: list[dict] | None = None,
                       categories: list[dict] | None = None) -> dict:
    """Idempotent: catalog → plugin rows (+connect) → category agent rows."""
    catalog = catalog if catalog is not None else CATALOG
    categories = categories if categories is not None else AGENT_CATEGORIES
    summary: dict = {"created_plugins": [], "connected": [], "connect_failed": {},
                     "missing_env": {}, "created_agents": [], "skipped_agents": []}

    rows: dict[str, dict] = {}
    for entry in catalog:
        row = next((p for p in store.list_plugins(workspace_id) if p["name"] == entry["name"]), None)
        if row is None:
            config, missing = resolve_config(entry["config"], workspace_root)
            if missing:
                summary["missing_env"][entry["name"]] = sorted(set(missing))
            row = store.create_plugin(
                workspace_id, kind="mcp", name=entry["name"],
                description=f"{entry['label']}：{entry['description']}", config=config,
            )
            summary["created_plugins"].append(entry["name"])
        rows[entry["name"]] = row

    for name, row in rows.items():
        if not row["enabled"]:
            continue
        if plugin_service is not None and plugin_service.is_live(row["plugin_id"]):
            continue  # already live in this process (boot reconnect or earlier seed)
        if plugin_service is None:
            continue
        try:
            plugin_service.connect_mcp(row["plugin_id"])
            summary["connected"].append(name)
        except Exception as e:
            summary["connect_failed"][name] = f"{type(e).__name__}: {e}"[:220]

    agent_rows = store.list_agents(workspace_id)
    categorized = {(a.get("config") or {}).get("mcp_category") for a in agent_rows}
    named = {a["name"] for a in agent_rows}
    for cat in categories:
        if cat["id"] in categorized or cat["name"] in named:
            summary["skipped_agents"].append(cat["name"])
            continue
        tool_names: list[str] = []
        for plugin_name in cat["plugins"]:
            row = rows.get(plugin_name)
            if row is None:
                continue
            fresh = store.get_plugin(row["plugin_id"]) or row
            tool_names.extend(t["name"] for t in (fresh.get("tools") or []))
        store.create_agent(
            workspace_id,
            name=cat["name"], description=cat["description"],
            instructions=cat["instructions"], max_steps=cat["max_steps"],
            tool_names=tool_names, worker_ids=[],
            enable_file_tools=cat["enable_file_tools"], enable_shell=cat["enable_shell"],
            enable_memory=cat["enable_memory"], enable_python=cat["enable_python"],
            enable_web=cat["enable_web"], enable_tasks=cat["enable_tasks"],
            enable_subagents=cat["enable_subagents"], planning_interval=cat["planning_interval"],
            config={"mcp_category": cat["id"], "call_name": cat["call_name"]},
        )
        summary["created_agents"].append(cat["name"])
    return summary


def reconnect_workspace_plugins(store, plugin_service, workspace_row: dict,
                                catalog: list[dict] | None = None) -> dict:
    """Boot path: seed the catalog, then reconnect EVERY enabled MCP plugin
    that was previously connected but whose transport died with the last
    process. Runs on a background thread — never blocks startup."""
    workspace_id = workspace_row["workspace_id"]
    summary = seed_mcp_workspace(store, plugin_service, workspace_id,
                                 workspace_row["root_path"], catalog=catalog)
    catalog_names = {e["name"] for e in (catalog if catalog is not None else CATALOG)}
    for row in store.list_plugins(workspace_id):
        if row["kind"] != "mcp" or not row["enabled"]:
            continue
        if row["name"] in catalog_names or row["status"] != "connected":
            continue  # catalog handled by the seed; never auto-start unproven rows
        if plugin_service.is_live(row["plugin_id"]):
            continue
        try:
            plugin_service.connect_mcp(row["plugin_id"])
        except Exception:
            pass  # row keeps its error status; the Plugins page shows it
    return summary
