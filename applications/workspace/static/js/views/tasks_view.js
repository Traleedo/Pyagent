/* Tasks view — workflow instances, their params and execution history.
 * Instances are frozen snapshots of a definition; every run is independent. */

import { api } from "../api.js";
import { icons } from "../icons.js";
import { store } from "../store.js";
import { clear, fmtDuration, fmtTime, h, modal, toast, truncate } from "../ui.js";

export const id = "tasks";
export const title = "Tasks";
export const desc = "工作流实例与执行历史";

let instances = [];

export function topbarExtras() {
  return h("button", {
    class: "btn primary",
    onclick: () => toast("从 Workflows 页选择一个定义 → 「实例化为任务」"),
  }, h("span", { html: icons.plus }), "新建实例");
}

export function render(viewEl) {
  const wrap = h("div", { class: "page-pad", id: "tasks-wrap" });
  viewEl.append(wrap);
  refresh(wrap);
}

async function refresh(wrap) {
  clear(wrap);
  try {
    instances = await api.get(`/api/workspaces/${store.state.workspaceId}/instances`);
  } catch (e) {
    wrap.append(h("div", { class: "empty" }, String(e.message || e)));
    return;
  }

  if (!instances.length) {
    wrap.append(h("div", { class: "empty" },
      h("span", { class: "icon", html: icons.tasks }),
      h("div", { class: "title" }, "暂无工作流实例"),
      h("div", {}, "先把能力编排为工作流（Workflows 页），再「实例化为任务」。")));
    return;
  }
  for (const inst of instances) wrap.append(await instanceCard(inst));
}

const STATUS_BADGE = {
  created: ["", "已创建"], running: ["accent", "运行中"], waiting_input: ["warning", "等待输入"],
  success: ["success", "成功"], error: ["danger", "失败"], interrupted: ["warning", "已中断"],
};

async function instanceCard(inst) {
  const snapshot = inst.definition_snapshot || {};
  const [cls, label] = STATUS_BADGE[inst.status] || ["", inst.status];
  let executions = [];
  try {
    executions = await api.get(`/api/instances/${inst.instance_id}/executions`);
  } catch { /* optional */ }
  const graph = snapshot.graph || {};
  const nodeCount = (graph.nodes || []).length;

  const execRows = h("div", { class: "mt-8" });
  if (executions.length) {
    execRows.append(h("div", { class: "ctx-title" }, `执行历史（${executions.length}）`));
    for (const ex of executions.slice(0, 8)) {
      const [ecls, elabel] = STATUS_BADGE[ex.status] || ["", ex.status];
      execRows.append(h("div", { class: "row mb-8", style: { fontSize: "12.5px" } },
        h("span", { class: `badge ${ecls}` }, elabel),
        h("span", { class: "muted small" }, fmtTime(ex.created_at)),
        h("span", { class: "muted small mono" }, fmtDuration((ex.timing || {}).total_ms)),
        h("span", { class: "grow" }),
        h("button", {
          class: "btn ghost sm",
          onclick: () => { location.hash = `#/executions/${ex.execution_id}`; },
        }, "查看")));
    }
  } else {
    execRows.append(h("div", { class: "muted small mt-8" }, "尚未运行过。"));
  }

  return h("div", { class: "card mb-16", "data-instance-id": inst.instance_id },
    h("div", { class: "card-title" },
      h("span", { html: icons.tasks }),
      h("span", {}, inst.name),
      h("span", { class: `badge ${cls}` }, label),
      h("span", { class: "grow" }),
      h("button", { class: "btn sm primary", onclick: () => runModal(inst) }, "▶ 运行"),
      h("button", {
        class: "btn ghost icon-only sm", title: "编辑参数", html: icons.edit,
        onclick: () => editParamsModal(inst),
      }),
      h("button", {
        class: "btn ghost icon-only sm", title: "删除实例", html: icons.trash,
        onclick: async () => {
          if (!confirm(`删除实例「${inst.name}」？其执行记录一并删除。`)) return;
          try {
            await api.delete(`/api/instances/${inst.instance_id}`);
            await refresh(document.getElementById("tasks-wrap"));
            toast("已删除", "success");
          } catch (e) { toast(String(e.message || e), "error"); }
        },
      })),
    h("div", { class: "card-desc" },
      `快照来源：「${snapshot.name || "?"}」 v${snapshot.version || "?"} · ${nodeCount} 个节点`),
    Object.keys(inst.params || {}).length
      ? h("div", { class: "small mt-8 mono muted" }, `参数: ${truncate(JSON.stringify(inst.params), 120)}`)
      : null,
    execRows);
}

/* ------------------------------------------------------------------ */
/* run / edit modals                                                  */
/* ------------------------------------------------------------------ */

function runModal(inst) {
  const variables = (inst.definition_snapshot || {}).variables || [];
  const paramsInput = h("textarea", { class: "textarea", rows: 4 });
  paramsInput.value = JSON.stringify(inst.params || {}, null, 2);
  const varHelp = variables.length
    ? h("div", { class: "hint mb-8" },
      `输入参数：${variables.map((v) => `${v.name}${v.required ? "*" : ""}`).join("、")}`)
    : null;

  const m = modal({
    title: `运行实例：${inst.name}`,
    body: h("div", {},
      varHelp,
      h("div", { class: "field" },
        h("label", {}, "输入参数（JSON）"),
        paramsInput,
        h("div", { class: "hint" }, "模板中以 {{inputs.名称}} 引用")),
      h("div", { class: "muted small" },
        "每次运行生成独立的执行记录（输入、输出、节点状态、事件日志）。")),
    footer: [
      h("button", { class: "btn", onclick: () => m.close() }, "取消"),
      h("button", {
        class: "btn primary", onclick: async () => {
          let inputs = {};
          try {
            inputs = paramsInput.value.trim() ? JSON.parse(paramsInput.value) : {};
          } catch (e) { toast("参数 JSON 无效", "error"); return; }
          try {
            const run = await api.post(`/api/instances/${inst.instance_id}/run`, { inputs });
            m.close();
            location.hash = `#/executions/${run.execution_id}`;
          } catch (e) { toast(String(e.message || e), "error"); }
        },
      }, "▶ 启动执行"),
    ],
  });
}

function editParamsModal(inst) {
  const nameInput = h("input", { class: "input", value: inst.name });
  const paramsInput = h("textarea", { class: "textarea", rows: 4 });
  paramsInput.value = JSON.stringify(inst.params || {}, null, 2);
  const m = modal({
    title: "编辑实例",
    body: h("div", {},
      h("div", { class: "field" }, h("label", {}, "名称"), nameInput),
      h("div", { class: "field" }, h("label", {}, "默认参数（JSON）"), paramsInput),
      h("div", { class: "hint" }, "定义快照不可修改（解耦保证）；运行时参数在「运行」时填写。")),
    footer: [
      h("button", { class: "btn", onclick: () => m.close() }, "取消"),
      h("button", {
        class: "btn primary", onclick: async () => {
          let params = {};
          try { params = paramsInput.value.trim() ? JSON.parse(paramsInput.value) : {}; }
          catch (e) { toast("参数 JSON 无效", "error"); return; }
          try {
            await api.patch(`/api/instances/${inst.instance_id}`, {
              name: nameInput.value.trim(), params,
            });
            m.close();
            await refresh(document.getElementById("tasks-wrap"));
            toast("已保存", "success");
          } catch (e) { toast(String(e.message || e), "error"); }
        },
      }, "保存"),
    ],
  });
}

export function renderContext(panelEl) {
  const running = instances.filter((i) => ["running", "waiting_input"].includes(i.status)).length;
  panelEl.append(h("div", { class: "ctx-section" },
    h("div", { class: "ctx-title" }, "概览"),
    h("div", { class: "ctx-card" },
      kv("实例", `${instances.length} 个`),
      kv("进行中", `${running} 个`))));
  panelEl.append(h("div", { class: "ctx-section" },
    h("div", { class: "ctx-title" }, "生命周期"),
    h("div", { class: "ctx-card small", style: { lineHeight: "1.8" } },
      "created → running ⇄ waiting_input",
      h("br"), "→ success | error | interrupted",
      h("div", { class: "muted mt-8" },
        "中断的执行可从断点恢复（已完成节点不重跑）。"))));
}

function kv(k, v) {
  return h("div", { class: "ctx-kv" }, h("span", { class: "k" }, k), h("span", { class: "v" }, String(v)));
}
