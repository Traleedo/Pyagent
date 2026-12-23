/* Workflows view — definition list (real CRUD); visual editor lands Phase 5. */

import { api } from "../api.js";
import { icons } from "../icons.js";
import { store } from "../store.js";
import { clear, fmtTime, h, modal, toast } from "../ui.js";

export const id = "workflows";
export const title = "Workflows";
export const desc = "工作流定义（可视化编辑器在 Phase 5 接入）";

let definitions = [];

export function topbarExtras() {
  return h("button", { class: "btn primary", onclick: createDefinition },
    h("span", { html: icons.plus }), "新建工作流");
}

export function render(viewEl) {
  const grid = h("div", { class: "card-grid", id: "wf-grid" });
  viewEl.append(h("div", { class: "page-pad" }, grid));
  refresh(grid);
}

async function refresh(grid) {
  try {
    definitions = await api.get(`/api/workspaces/${store.state.workspaceId}/workflows`);
  } catch (e) {
    clear(grid).append(h("div", { class: "empty" }, `接口未就绪：${e.message}`));
    return;
  }
  clear(grid);
  if (!definitions.length) {
    grid.append(h("div", { class: "empty", style: { gridColumn: "1/-1" } },
      h("span", { class: "icon", html: icons.workflow }),
      h("div", { class: "title" }, "还没有工作流定义"),
      h("div", {}, "创建后可在可视化编辑器中编排 Agent / 工具节点。")));
    return;
  }
  for (const def of definitions) grid.append(defCard(def));
}

function nodeCount(def) {
  const nodes = def.graph && Array.isArray(def.graph.nodes) ? def.graph.nodes : [];
  return nodes.length;
}

function defCard(def) {
  return h("div", { class: "card hover" },
    h("div", { class: "card-title" },
      h("span", { html: icons.workflow }),
      h("span", {}, def.name),
      h("span", { class: "badge" }, `v${def.version}`)),
    h("div", { class: "card-desc" }, def.description || "（无描述）"),
    h("div", { class: "card-meta" },
      h("span", {}, `${nodeCount(def)} 个节点`),
      h("span", {}, `更新于 ${fmtTime(def.updated_at)}`),
      h("span", { class: "grow" }),
      h("button", {
        class: "btn sm primary",
        onclick: () => { location.hash = `#/workflow_edit/${def.definition_id}`; },
      }, "编辑"),
      h("button", {
        class: "btn sm", onclick: async () => {
          try {
            await api.post(`/api/workflows/${def.definition_id}/instances`, {});
            toast("实例已创建，去 Tasks 页运行", "success");
          } catch (e) { toast(String(e.message || e), "error"); }
        },
      }, "实例化"),
      h("button", {
        class: "btn ghost icon-only sm", title: "删除", html: icons.trash,
        onclick: async () => {
          if (!confirm(`删除工作流「${def.name}」？已有实例与执行记录不受影响。`)) return;
          try {
            await api.delete(`/api/workflows/${def.definition_id}`);
            const grid = document.getElementById("wf-grid");
            if (grid) refresh(grid);
            toast("已删除", "success");
          } catch (e) { toast(String(e.message || e), "error"); }
        },
      })));
}

function createDefinition() {
  const name = h("input", { class: "input", placeholder: "如：项目分析流水线" });
  const desc = h("input", { class: "input", placeholder: "这个工作流做什么" });
  const m = modal({
    title: "新建工作流",
    body: h("div", {},
      h("div", { class: "field" }, h("label", {}, "名称 *"), name),
      h("div", { class: "field" }, h("label", {}, "描述"), desc)),
    footer: [
      h("button", { class: "btn", onclick: () => m.close() }, "取消"),
      h("button", {
        class: "btn primary", onclick: async () => {
          if (!name.value.trim()) { toast("名称必填", "error"); return; }
          try {
            await api.post(`/api/workspaces/${store.state.workspaceId}/workflows`, {
              name: name.value.trim(),
              description: desc.value,
            });
            m.close();
            const grid = document.getElementById("wf-grid");
            if (grid) refresh(grid);
            toast("已创建", "success");
          } catch (e) { toast(String(e.message || e), "error"); }
        },
      }, "创建"),
    ],
  });
}

export function renderContext(panelEl) {
  panelEl.append(h("div", { class: "ctx-section" },
    h("div", { class: "ctx-title" }, "工作流模型"),
    h("div", { class: "ctx-card small", style: { lineHeight: "1.7" } },
      h("div", {}, h("strong", {}, "Definition"), " — 节点与连接的定义，可反复编辑"),
      h("div", {}, h("strong", {}, "Instance"), " — 基于定义快照创建的具体任务"),
      h("div", {}, h("strong", {}, "Execution"), " — 一次运行的状态、日志与输出")),
    h("div", { class: "ctx-card muted small mt-8" },
      "编辑定义不会影响已创建的实例（快照解耦）。")));
}
