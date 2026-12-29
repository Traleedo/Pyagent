"""FastAPI application factory + entry point for the PyAgent Workspace.

Run from the repo root (no install needed):

    python -m applications.workspace.main

Then open http://127.0.0.1:8787 — the SPA is served from ``static/`` with no
build step. pyagent stays untouched: this layer only composes it.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import config
from .api import routes_chat, routes_core, routes_plugins, routes_workflows
from .events import EventBroker
from .services.agent_factory import AgentFactory
from .services.chat_service import ChatService
from .services.interaction import InteractionHub
from .services.model_factory import ModelFactory
from .services.plugin_service import PluginService
from .services.workflow_service import WorkflowService
from .store import WorkspaceStore
from pyagent.observability.metrics import MetricsRegistry

logger = logging.getLogger("workspace")


class NoCacheStaticFiles(StaticFiles):
    """StaticFiles that forces revalidation on every load (dev SPA)."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info(
            "workspace ready at http://%s:%s", app.state.server_config.host, app.state.server_config.port
        )
        # Previous process may have been killed mid-run: sweep orphaned
        # RUNNING checkpoints into PAUSED so 恢复 semantics are honest.
        with suppress(Exception):
            app.state.chat_service.pause_orphaned_runs()
        yield
        # Graceful shutdown: checkpoint live runs as PAUSED before exit.
        with suppress(Exception):
            app.state.chat_service.shutdown_active_runs()
        with suppress(Exception):
            app.state.plugin_service.shutdown()
        with suppress(Exception):
            app.state.agent_factory.close()
        with suppress(Exception):
            app.state.store.close()

    app = FastAPI(title="PyAgent Workspace", version="0.1.0", lifespan=lifespan)

    # Shared state: metadata store + event broker + services.
    app.state.store = WorkspaceStore(config.metadata_db_path())
    app.state.store.set_up()
    app.state.broker = EventBroker()
    app.state.server_config = config.ServerConfig.from_env()
    # Model provider: saved UI override (app_settings) > env fallback — the
    # Settings page reconfigures it at runtime; factory caches are invalidated.
    app.state.model_settings = config.ModelSettings(app.state.store)
    app.state.model_factory = ModelFactory(
        config_provider=app.state.model_settings.effective
    )
    store = app.state.store
    app.state.metrics_registry = MetricsRegistry()
    app.state.plugin_service = PluginService(store)
    # Human-in-the-loop (M10): approval gate + ask_user bridge for chat runs.
    app.state.interaction_hub = InteractionHub(app.state.broker)
    app.state.agent_factory = AgentFactory(
        app.state.model_factory,
        load_agent_rows=lambda ids: [a for a in (store.get_agent(i) for i in ids) if a],
        plugin_service=app.state.plugin_service,
        metrics_registry=app.state.metrics_registry,
        interaction_hub=app.state.interaction_hub,
    )
    app.state.chat_service = ChatService(store, app.state.broker, app.state.agent_factory,
                                         plugin_service=app.state.plugin_service,
                                         interaction_hub=app.state.interaction_hub)
    app.state.workflow_service = WorkflowService(store, app.state.broker,
                                                 agent_factory=app.state.agent_factory,
                                                 plugin_service=app.state.plugin_service)
    # Plugin registry changes → hot-register new tools into running agents.
    app.state.plugin_service.on_change(app.state.chat_service.hot_refresh_tools)

    _seed_first_run(app)
    for workspace in store.list_workspaces():
        app.state.plugin_service.ensure_seeded(workspace["workspace_id"])

    # MCP 插件的后台恢复：注册验证过的目录 server + 重连上次进程留下的连接。
    # 拉起十几个子进程不能挡住启动，放 daemon 线程；连接完成后 on_change 会
    # 把新工具热注册进已在运行的会话 agent。测试通过 conftest 关闭。
    if config.mcp_catalog_autoseed():
        import threading

        def _reconnect_mcp_background() -> None:
            from .services.mcp_catalog import reconnect_workspace_plugins

            for workspace in store.list_workspaces():
                try:
                    reconnect_workspace_plugins(store, app.state.plugin_service, workspace)
                except Exception:
                    logger.exception("MCP catalog seed/reconnect failed for %s",
                                     workspace["workspace_id"])

        threading.Thread(target=_reconnect_mcp_background, name="mcp-reconnect",
                         daemon=True).start()

    app.include_router(routes_core.router)
    app.include_router(routes_workflows.router)
    app.include_router(routes_chat.router)
    app.include_router(routes_plugins.router)

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(config.static_dir() / "index.html")

    # Mounted last so /api routes always win. URL /static/x → file static/x.
    # no-cache (revalidate every load): the SPA is a no-build dev workbench —
    # edited modules must never keep serving from the browser cache.
    app.mount("/static", NoCacheStaticFiles(directory=config.static_dir()), name="static")

    @app.exception_handler(Exception)
    async def unhandled(request, exc):  # pragma: no cover - safety net
        logger.exception("unhandled error on %s", request.url.path)
        return JSONResponse({"detail": f"{type(exc).__name__}: {exc}"}, status_code=500)

    return app


def _seed_first_run(app: FastAPI) -> None:
    """First boot: a default workspace (repo root) and a default agent, so
    the UI opens usable instead of empty. Idempotent."""
    store = app.state.store
    if store.list_workspaces():
        return
    workspace = store.create_workspace("默认工作空间", str(config.REPO_ROOT))
    store.create_agent(
        workspace["workspace_id"],
        name="assistant",
        description="全能力助手：文件/命令/Python/Web 全开，可委派子 agent 协作",
        instructions=(
            "你是 PyAgent 工作台中的通用助手，回答简洁、准确、直接。\n"
            "工作方式：\n"
            "- 3 步以上的任务先用 todo_write 建立任务清单，随做随更新；\n"
            "- 需要检索资料时用 web_search/web_fetch，处理本地文件用文件工具；\n"
            "- 大范围探索或独立子任务委派给 task 子 agent（限定其工具边界）；\n"
            "- 危险命令会弹出审批卡；不确定的关键决策用 ask_user 确认。"
        ),
        enable_file_tools=True,
        enable_shell=True,
        enable_memory=False,
        enable_python=True,
        enable_web=True,
        enable_tasks=True,
        enable_subagents=True,
        planning_interval=4,
        max_steps=80,
    )
    logger.info("seeded default workspace + assistant agent")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    server = config.ServerConfig.from_env()
    import uvicorn

    uvicorn.run(create_app(), host=server.host, port=server.port, log_level="info")


if __name__ == "__main__":
    main()
