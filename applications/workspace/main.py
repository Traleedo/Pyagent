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
from .services.model_factory import ModelFactory
from .services.plugin_service import PluginService
from .services.workflow_service import WorkflowService
from .store import WorkspaceStore
from pyagent.observability.metrics import MetricsRegistry

logger = logging.getLogger("workspace")


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info(
            "workspace ready at http://%s:%s", app.state.server_config.host, app.state.server_config.port
        )
        yield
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
    app.state.agent_factory = AgentFactory(
        app.state.model_factory,
        load_agent_rows=lambda ids: [a for a in (store.get_agent(i) for i in ids) if a],
        plugin_service=app.state.plugin_service,
        metrics_registry=app.state.metrics_registry,
    )
    app.state.chat_service = ChatService(store, app.state.broker, app.state.agent_factory,
                                         plugin_service=app.state.plugin_service)
    app.state.workflow_service = WorkflowService(store, app.state.broker,
                                                 agent_factory=app.state.agent_factory,
                                                 plugin_service=app.state.plugin_service)
    # Plugin registry changes → hot-register new tools into running agents.
    app.state.plugin_service.on_change(app.state.chat_service.hot_refresh_tools)

    _seed_first_run(app)
    for workspace in store.list_workspaces():
        app.state.plugin_service.ensure_seeded(workspace["workspace_id"])

    app.include_router(routes_core.router)
    app.include_router(routes_workflows.router)
    app.include_router(routes_chat.router)
    app.include_router(routes_plugins.router)

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(config.static_dir() / "index.html")

    # Mounted last so /api routes always win. URL /static/x → file static/x.
    app.mount("/static", StaticFiles(directory=config.static_dir()), name="static")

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
        description="通用助手 Agent（基于 ToolCallingAgent）",
        instructions="你是 PyAgent 工作台中的通用助手，回答要简洁、准确，需要时调用可用工具。",
        enable_file_tools=False,
        enable_shell=False,
        enable_memory=False,
    )
    logger.info("seeded default workspace + assistant agent")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    server = config.ServerConfig.from_env()
    import uvicorn

    uvicorn.run(create_app(), host=server.host, port=server.port, log_level="info")


if __name__ == "__main__":
    main()
