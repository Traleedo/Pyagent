/* Workspace shell: three-column layout, navigation, hash router, theme.
 *
 * Layout:  #sidebar (nav + sessions) | #main (topbar + view) | #context-panel
 * Every view module exports: { id, title, desc, render(viewEl, ctx),
 * renderContext(panelEl, ctx) , topbarExtras(ctx) } — main.js only wires. */

import { api } from "./api.js";
import { icons } from "./icons.js";
import { store } from "./store.js";
import { clear, h, modal, toast } from "./ui.js";
import { pickFolder } from "./components/folder_picker.js";
import * as chatView from "./views/chat_view.js";
import * as agentsView from "./views/agents_view.js";
import * as workflowsView from "./views/workflows_view.js";
import * as workflowEditor from "./views/workflow_editor.js";
import * as tasksView from "./views/tasks_view.js";
import * as executionsView from "./views/execution_view.js";
import * as pluginsView from "./views/plugins_view.js";
import * as settingsView from "./views/settings_view.js";

const VIEWS = {
  chat: chatView,
  agents: agentsView,
  workflows: workflowsView,
  workflow_edit: workflowEditor,
  tasks: tasksView,
  executions: executionsView,
  plugins: pluginsView,
  settings: settingsView,
};

const NAV = [
  ["chat", "Chat", icons.chat, "Agent 对话"],
  ["agents", "Agents", icons.agents, "Agent 管理"],
  ["workflows", "Workflows", icons.workflow, "工作流设计"],
  ["tasks", "Tasks", icons.tasks, "任务与执行"],
  ["plugins", "Plugins", icons.plugins, "工具插件"],
  ["settings", "Settings", icons.settings, "系统设置"],
];

/* ------------------------------------------------------------------ */
/* boot                                                               */
/* ------------------------------------------------------------------ */

async function boot() {
  const saved = store.loadSaved();
  if (saved.theme) document.documentElement.dataset.theme = saved.theme;
  if (saved.context === "collapsed") document.getElementById("app").dataset.context = "collapsed";

  store.subscribe(() => renderSidebar());
  await store.refreshWorkspaces();
  await Promise.all([store.refreshAgents(), store.refreshSessions(), store.refreshHealth()]);

  window.addEventListener("hashchange", route);
  route();
}

/* ------------------------------------------------------------------ */
/* router                                                             */
/* ------------------------------------------------------------------ */

function route() {
  const hash = location.hash.replace(/^#\/?/, "");
  const [name, ...params] = hash.split("/").filter(Boolean);
  const view = VIEWS[name] ? name : "chat";
  store.set({ route: { name: view, params } });
  renderMain();
  renderSidebar();
  renderContext();
}

function currentView() {
  return VIEWS[store.state.route.name];
}

let prevView = null;

function renderMain() {
  const view = currentView();
  if (prevView && prevView !== view && prevView.onLeave) prevView.onLeave();
  prevView = view;
  const { title, desc } = view;
  const topbar = clear(document.getElementById("topbar"));
  const main = clear(document.getElementById("view"));
  main.removeAttribute("style"); // views own their inline layout; reset between routes

  topbar.append(hamburgerButton());
  topbar.append(
    h("span", { class: "view-title" }, title),
    h("span", { class: "view-desc" }, desc || ""),
  );
  topbar.append(h("div", { class: "spacer" }));
  if (view.topbarExtras) topbar.append(...[].concat(view.topbarExtras(store.state.route)));
  topbar.append(contextToggleButton());

  view.render(main, store.state.route);
}

function renderContext() {
  const panel = clear(document.getElementById("context-panel"));
  const view = currentView();
  if (view.renderContext) view.renderContext(panel, store.state.route);
  else panel.append(h("div", { class: "ctx-section ctx-card muted" }, "此视图暂无上下文信息。"));
}

// Views refresh the right panel after in-place mutations (agent selection,
// todo updates) by dispatching "ctx:refresh" — main.js owns the DOM node.
document.addEventListener("ctx:refresh", renderContext);

/* ------------------------------------------------------------------ */
/* sidebar                                                            */
/* ------------------------------------------------------------------ */

function renderSidebar() {
  const sidebar = clear(document.getElementById("sidebar"));
  const { route: currentRoute } = store.state;

  sidebar.append(
    h("div", { class: "brand" },
      h("div", { class: "logo", html: icons.bolt }),
      h("div", {},
        h("div", { class: "title" }, "PyAgent Workspace"),
        h("div", { class: "subtitle" }, "Agent 工作台"))),
    workspaceSwitcher(),
  );

  const nav = h("nav", { class: "nav" });
  for (const [id, label, icon] of NAV) {
    nav.append(h("button", {
      class: `nav-item${currentRoute.name === id ? " active" : ""}`,
      onclick: () => { location.hash = `#/${id}`; },
    }, h("span", { html: icon }), label));
  }
  sidebar.append(nav);

  // Contextual section: chat view gets the session list.
  if (currentRoute.name === "chat") {
    sidebar.append(
      h("div", { class: "nav-label" }, "会话",
        h("button", {
          class: "btn ghost icon-only sm",
          title: "新建会话",
          html: icons.plus,
          onclick: () => chatView.newSession(),
        })),
      h("div", { class: "session-list", id: "session-list" },
        ...sessionItems(currentRoute.params[0])),
    );
  }

  sidebar.append(
    h("div", { class: "sidebar-footer" },
      h("button", {
        class: "btn ghost icon-only",
        title: "切换深色/浅色主题",
        html: document.documentElement.dataset.theme === "dark" ? icons.sun : icons.moon,
        onclick: toggleTheme,
      }),
      h("span", { class: "muted small" }, serverStatus()),
      h("span", { class: "grow" }),
      h("button", {
        class: "btn ghost icon-only",
        title: "收起/展开右侧面板",
        html: icons.panel,
        onclick: toggleContext,
      })),
  );
}

function serverStatus() {
  const health = store.state.health;
  if (!health) return "未连接";
  const model = health.model || {};
  return model.api_key_set ? model.model_id : `${model.model_id}（未设 KEY）`;
}

function sessionItems(activeId) {
  const sessions = store.state.sessions;
  if (!sessions.length) {
    return [h("div", { class: "empty", style: { padding: "20px 8px" } }, "暂无会话")];
  }
  return sessions.map((s) => h("div", {
    class: `session-item${s.session_id === activeId ? " active" : ""}`,
    onclick: () => { location.hash = `#/chat/${s.session_id}`; },
    title: s.title,
  },
  h("span", { class: "s-title" }, s.title),
  h("span", { class: "s-actions" },
    h("button", {
      class: "btn ghost icon-only sm", title: "重命名", html: icons.edit,
      onclick: (e) => { e.stopPropagation(); chatView.renameSession(s); },
    }),
    h("button", {
      class: "btn ghost icon-only sm", title: "归档", html: icons.archive,
      onclick: async (e) => {
        e.stopPropagation();
        await api.patch(`/api/sessions/${s.session_id}`, { status: "archived" });
        await store.refreshSessions();
        if (store.state.route.params[0] === s.session_id) location.hash = "#/chat";
      },
    }))));
}

function workspaceSwitcher() {
  const { workspaces, workspaceId } = store.state;
  const select = h("select", {
    class: "select",
    style: { flex: "1", minWidth: 0 },
    onchange: async (e) => {
      const id = e.target.value;
      store.saveSaved({ workspaceId: id });
      await store.refreshWorkspaces(id);
      await Promise.all([store.refreshAgents(), store.refreshSessions()]);
      location.hash = "#/chat";
      route();
    },
  },
  ...workspaces.map((w) => h("option", {
    value: w.workspace_id,
    selected: w.workspace_id === workspaceId || undefined,
  }, w.name)));

  return h("div", { class: "ws-switcher" },
    select,
    h("button", {
      class: "btn ghost icon-only", title: "管理工作空间", html: icons.folder,
      onclick: manageWorkspaces,
    }));
}

/* ------------------------------------------------------------------ */
/* workspace management modal                                         */
/* ------------------------------------------------------------------ */

function manageWorkspaces() {
  const listEl = h("div", {});
  const nameInput = h("input", { class: "input", placeholder: "名称，如：我的项目" });
  const pathInput = h("input", { class: "input", placeholder: "选择或输入绝对路径" });

  const refreshSessions = async () => {
    await Promise.all([store.refreshAgents(), store.refreshSessions()]);
  };

  const renderList = () => {
    clear(listEl);
    for (const w of store.state.workspaces) {
      const isCurrent = w.workspace_id === store.state.workspaceId;
      listEl.append(h("div", { class: `ws-row${isCurrent ? " current" : ""}` },
        h("div", { class: "ws-row-main" },
          h("div", { class: "row" },
            h("strong", {}, w.name),
            isCurrent ? h("span", { class: "badge accent" }, "当前") : null),
          h("div", { class: "muted small mono ws-path", title: w.root_path }, w.root_path)),
        h("div", { class: "row" },
          !isCurrent ? h("button", {
            class: "btn sm", onclick: async () => {
              store.saveSaved({ workspaceId: w.workspace_id });
              await store.refreshWorkspaces(w.workspace_id);
              await refreshSessions();
              location.hash = "#/chat";
              route();
              renderList(); renderSidebar();
            },
          }, "切换") : null,
          h("button", {
            class: "btn sm ghost", onclick: () => editWorkspace(w, renderList),
          }, "编辑"),
          store.state.workspaces.length > 1
            ? h("button", {
              class: "btn ghost icon-only sm", title: "删除", html: icons.trash,
              onclick: async () => {
                if (!confirm(`删除工作空间「${w.name}」？（目录与文件不受影响）`)) return;
                await api.delete(`/api/workspaces/${w.workspace_id}`);
                if (store.state.workspaceId === w.workspace_id) {
                  await store.refreshWorkspaces();
                  await refreshSessions();
                  location.hash = "#/chat";
                  route();
                }
                renderList(); renderSidebar();
              },
            }) : null)));
    }
    if (!store.state.workspaces.length) listEl.append(h("div", { class: "empty" }, "暂无工作空间"));
  };
  renderList();

  const browseBtn = h("button", {
    class: "btn", onclick: async () => {
      const picked = await pickFolder({ title: "选择工作空间文件夹", confirmLabel: "使用此文件夹" });
      if (picked) pathInput.value = picked;
    },
  }, "浏览…");

  const m = modal({
    title: "工作空间",
    body: h("div", {},
      listEl,
      h("div", { class: "ws-divider" }),
      h("div", { class: "field" }, h("label", {}, "新建工作空间"), nameInput),
      h("div", { class: "field" },
        h("label", {}, "文件夹"),
        h("div", { class: "row" }, h("div", { class: "grow" }, pathInput), browseBtn),
        h("div", { class: "hint" }, "Agent 的文件工具将以该目录为沙箱边界；目录不存在时自动创建。")),
      h("div", { class: "row", style: { justifyContent: "flex-end" } },
        h("button", {
          class: "btn primary", onclick: async () => {
            if (!nameInput.value.trim() || !pathInput.value.trim()) { toast("名称与路径必填", "error"); return; }
            try {
              const ws = await api.post("/api/workspaces", {
                name: nameInput.value.trim(), root_path: pathInput.value.trim(),
              });
              store.saveSaved({ workspaceId: ws.workspace_id });
              await store.refreshWorkspaces(ws.workspace_id);
              await refreshSessions();
              location.hash = "#/chat";
              route();
              m.close(); renderSidebar();
              toast("工作空间已创建", "success");
            } catch (e) { toast(String(e.message || e), "error"); }
          },
        }, "创建"))),
    footer: [h("button", { class: "btn", onclick: () => m.close() }, "关闭")],
  });
}

async function editWorkspace(workspace, onDone) {
  const nameInput = h("input", { class: "input", value: workspace.name });
  const pathInput = h("input", { class: "input", value: workspace.root_path });
  const browseBtn = h("button", {
    class: "btn", onclick: async () => {
      const picked = await pickFolder({
        title: "修改工作空间文件夹", confirmLabel: "使用此文件夹", initial: pathInput.value,
      });
      if (picked) pathInput.value = picked;
    },
  }, "浏览…");
  const m = modal({
    title: `编辑工作空间：${workspace.name}`,
    body: h("div", {},
      h("div", { class: "field" }, h("label", {}, "名称"), nameInput),
      h("div", { class: "field" },
        h("label", {}, "根目录"),
        h("div", { class: "row" }, h("div", { class: "grow" }, pathInput), browseBtn),
        h("div", { class: "hint" }, "修改后 Agent 的沙箱边界随之变化，重启会话后生效。"))),
    footer: [
      h("button", { class: "btn", onclick: () => m.close() }, "取消"),
      h("button", {
        class: "btn primary", onclick: async () => {
          if (!nameInput.value.trim() || !pathInput.value.trim()) { toast("名称与路径必填", "error"); return; }
          try {
            await api.patch(`/api/workspaces/${workspace.workspace_id}`, {
              name: nameInput.value.trim(), root_path: pathInput.value.trim(),
            });
            await store.refreshWorkspaces(store.state.workspaceId);
            m.close(); renderSidebar();
            if (onDone) onDone();
            toast("已保存", "success");
          } catch (e) { toast(String(e.message || e), "error"); }
        },
      }, "保存"),
    ],
  });
}

/* ------------------------------------------------------------------ */
/* topbar helpers                                                     */
/* ------------------------------------------------------------------ */

function hamburgerButton() {
  return h("button", {
    class: "btn ghost icon-only",
    title: "导航",
    html: icons.menu,
    style: { display: window.innerWidth <= 860 ? "" : "none" },
    onclick: () => {
      const app = document.getElementById("app");
      app.dataset.sidebar = app.dataset.sidebar === "open" ? "" : "open";
    },
  });
}

function contextToggleButton() {
  return h("button", {
    class: "btn ghost icon-only",
    title: "收起/展开上下文面板",
    html: icons.panel,
    onclick: toggleContext,
  });
}

function toggleContext() {
  const app = document.getElementById("app");
  const collapsed = app.dataset.context === "collapsed";
  app.dataset.context = collapsed ? "open" : "collapsed";
  store.saveSaved({ context: app.dataset.context });
}

function toggleTheme() {
  const html = document.documentElement;
  const next = html.dataset.theme === "dark" ? "light" : "dark";
  html.dataset.theme = next;
  store.saveSaved({ theme: next });
  renderSidebar();
}

/* ------------------------------------------------------------------ */

boot();
