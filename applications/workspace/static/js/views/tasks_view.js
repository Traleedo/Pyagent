/* Tasks view — workflow instances and their execution history.
 * Phase 6 wires instance creation and execution detail; list stays real. */

import { api } from "../api.js";
import { icons } from "../icons.js";
import { store } from "../store.js";
import { clear, fmtTime, h, toast } from "../ui.js";

export const id = "tasks";
export const title = "Tasks";
export const desc = "工作流实例与执行历史（实例化在 Phase 6 接入）";

export function topbarExtras() {
  return h("button", {
    class: "btn primary",
    onclick: () => toast("工作流实例化在 Phase 6 交付：基于定义快照创建实例 + 参数配置"),
  }, h("span", { html: icons.plus }), "新建实例");
}

export function render(viewEl) {
  const wrap = h("div", { class: "page-pad" });
  viewEl.append(wrap);
  refresh(wrap);
}

async function refresh(wrap) {
  clear(wrap);
  let instances = [];
  try {
    instances = await api.get(`/api/workspaces/${store.state.workspaceId}/instances`);
  } catch {
    /* endpoint arrives with Phase 6 */
  }

  wrap.append(h("div", { class: "ctx-title" }, "实例列表"));
  if (!instances.length) {
    wrap.append(h("div", { class: "empty" },
      h("span", { class: "icon", html: icons.tasks }),
      h("div", { class: "title" }, "暂无工作流实例"),
      h("div", {}, "先把能力编排为工作流（Workflows），再基于它创建可反复执行的实例。")));
    return;
  }
  const grid = h("div", { class: "card-grid" });
  for (const inst of instances) grid.append(instanceCard(inst));
  wrap.append(grid);
}

function instanceCard(inst) {
  return h("div", { class: "card hover" },
    h("div", { class: "card-title" }, h("span", { html: icons.tasks }), h("span", {}, inst.name)),
    h("div", { class: "card-desc" }, inst.definition_snapshot_json ? "" : ""),
    h("div", { class: "card-meta" },
      statusBadge(inst.status),
      h("span", {}, `创建于 ${fmtTime(inst.created_at)}`)));
}

function statusBadge(status) {
  const map = {
    created: ["", ""], running: ["accent", "running"], waiting_input: ["warning", ""],
    success: ["success", ""], error: ["danger", ""], interrupted: ["warning", ""],
  };
  const [cls] = map[status] || ["", ""];
  return h("span", { class: `badge ${cls}` }, status);
}

export function renderContext(panelEl) {
  panelEl.append(h("div", { class: "ctx-section" },
    h("div", { class: "ctx-title" }, "执行生命周期"),
    h("div", { class: "ctx-card small", style: { lineHeight: "1.8" } },
      "queued → running ⇄ waiting_input",
      h("br"), "→ success | error | interrupted",
      h("div", { class: "muted mt-8" },
        "每次执行独立保存输入、输出、节点状态与事件日志，可回放。"))));
}
