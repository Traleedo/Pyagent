/* Execution view: live workflow run — read-only node graph colored by real
 * node states, event timeline, per-node outputs, human-input prompt, stop/
 * resume. All state via SSE from the workflow executor. */

import { api, sseConnect } from "../api.js";
import { icons } from "../icons.js";
import { fmtDuration, fmtTime, h, modal, toast, truncate } from "../ui.js";
import { createCanvas } from "../canvas/graph_canvas.js";

export const id = "executions";
export const title = "Execution";
export const desc = "工作流执行详情";

let executionId = null;
let execution = null;
let instance = null;
let canvas = null;
let sse = null;
let timeline = null;
let inputShown = false;

export function render(viewEl, ctx) {
  const newId = ctx.params[0] || null;
  if (newId !== executionId) closeStream();
  executionId = newId;
  inputShown = false;

  viewEl.style.display = "flex";
  viewEl.style.flexDirection = "column";
  viewEl.style.overflow = "hidden";

  const canvasHost = h("div", { class: "wf-canvas-host", id: "exec-canvas-host" });
  timeline = h("div", { class: "exec-timeline" },
    h("div", { class: "ctx-title" }, "事件时间线"),
    h("div", { id: "exec-events", class: "exec-events" }),
    h("div", { class: "ctx-title mt-8" }, "节点输出"),
    h("div", { id: "exec-outputs", class: "exec-outputs muted small" }, "（运行后展示）"));
  viewEl.append(h("div", { class: "wf-editor-body" }, canvasHost, timeline));

  if (!executionId) {
    viewEl.append(h("div", { class: "empty", style: { position: "absolute" } }, "缺少执行 id"));
    return;
  }
  load();
}

async function load() {
  try {
    execution = await api.get(`/api/executions/${executionId}`);
    instance = await api.get(`/api/instances/${execution.instance_id}`);
  } catch (e) {
    toast(String(e.message || e), "error");
    return;
  }
  document.querySelector("#topbar .view-desc").textContent =
    `${instance.name} · ${execution.status}`;
  buildCanvas();
  renderHeaderActions();
  paintNodeStates();
  replayEvents();
  openStream();
}

function buildCanvas() {
  const host = document.getElementById("exec-canvas-host");
  if (!host) return;
  const graph = (instance.definition_snapshot || {}).graph || {};
  const nodes = (graph.nodes || []).map((n) => ({ ...n, next: n.next || [] }));
  canvas = createCanvas(host, { readOnly: true });
  canvas.render(nodes);
  setTimeout(() => canvas.fitView(), 50);
}

function paintNodeStates() {
  if (canvas && execution) canvas.markStates(execution.node_states || {});
}

/* ------------------------------------------------------------------ */
/* header actions + human input                                       */
/* ------------------------------------------------------------------ */

function renderHeaderActions() {
  const topbar = document.getElementById("topbar");
  const old = document.getElementById("exec-actions");
  if (old) old.remove();
  const actions = h("div", { class: "row", id: "exec-actions" });

  if (execution.status === "running" || execution.status === "waiting_input") {
    actions.append(h("button", {
      class: "btn danger sm", html: icons.stop, title: "停止执行",
      onclick: async () => {
        try {
          await api.post(`/api/executions/${executionId}/stop`);
          toast("已请求停止", "success");
        } catch (e) { toast(String(e.message || e), "error"); }
      },
    }));
  }
  if (execution.status === "interrupted") {
    actions.append(h("button", {
      class: "btn sm primary",
      onclick: async () => {
        try {
          await api.post(`/api/executions/${executionId}/resume`);
          toast("已恢复执行", "success");
        } catch (e) { toast(String(e.message || e), "error"); }
      },
    }, "↻ 恢复执行"));
  }
  actions.append(h("span", { class: "badge" }, `输入: ${JSON.stringify(execution.inputs || {})}`));
  topbar.append(actions);
}

function showHumanInput(nodeId, prompt) {
  if (inputShown) return;
  inputShown = true;
  const input = h("input", { class: "input", placeholder: prompt || "请输入…" });
  const m = modal({
    title: "工作流等待人工输入",
    body: h("div", {},
      h("div", { class: "ctx-card mb-8" }, prompt || "该节点需要你的输入才能继续。"),
      h("div", { class: "field" }, input)),
    footer: [
      h("button", { class: "btn", onclick: () => m.close() }, "稍后"),
      h("button", {
        class: "btn primary", onclick: async () => {
          if (!input.value.trim()) { toast("输入不能为空", "error"); return; }
          try {
            await api.post(`/api/executions/${executionId}/input`, { value: input.value });
            inputShown = false;
            m.close();
            toast("已提交输入", "success");
          } catch (e) { toast(String(e.message || e), "error"); }
        },
      }, "提交"),
    ],
  });
}

/* ------------------------------------------------------------------ */
/* SSE                                                                */
/* ------------------------------------------------------------------ */

function openStream() {
  if (sse || !executionId) return;
  sse = sseConnect({
    url: `/api/executions/${executionId}/stream`,
    onEvent: (event) => handleEvent(event),
    onError: () => { /* stream dropped; the DB replay on reload recovers */ },
  });
}

function closeStream() {
  if (sse) { sse.close(); sse = null; }
}

let lastSeq = 0;

function handleEvent(event) {
  if (event.seq <= lastSeq) return;
  lastSeq = Math.max(lastSeq, event.seq || 0);
  const data = event.data || {};
  appendTimeline(event.event, data);

  switch (event.event) {
    case "node_started":
      if (execution.node_states) execution.node_states[data.node] = "running";
      paintNodeStates();
      break;
    case "node_completed":
      if (execution.node_states) execution.node_states[data.node] = "success";
      paintNodeStates();
      appendOutput(data.node, data.output_preview);
      break;
    case "node_failed":
      if (execution.node_states) execution.node_states[data.node] = "failed";
      paintNodeStates();
      break;
    case "node_skipped":
      if (execution.node_states) execution.node_states[data.node] = "skipped";
      paintNodeStates();
      appendOutput(data.node, `skipped: ${data.error || ""}`);
      break;
    case "waiting_input":
      if (execution) execution.status = "waiting_input";
      paintNodeStates();
      renderHeaderActions();
      showHumanInput(data.node, data.prompt);
      break;
    case "workflow_completed":
      if (execution) execution.status = "success";
      refreshRow();
      break;
    case "workflow_failed":
      if (execution) { execution.status = "error"; execution.error_text = data.error; }
      refreshRow();
      break;
    case "execution_interrupted":
      if (execution) execution.status = "interrupted";
      refreshRow();
      break;
    case "stream_closed":
      closeStream();
      break;
    default:
      break;
  }
}

async function refreshRow() {
  try {
    execution = await api.get(`/api/executions/${executionId}`);
    paintNodeStates();
    renderHeaderActions();
    renderOutputs();
    const title = document.querySelector("#topbar .view-desc");
    if (title) title.textContent = `${instance.name} · ${execution.status}`;
  } catch { /* gone */ }
}

/* ------------------------------------------------------------------ */
/* timeline + outputs                                                 */
/* ------------------------------------------------------------------ */

const EVENT_LABEL = {
  workflow_started: ["▶ 工作流开始", "accent"],
  workflow_completed: ["✅ 工作流完成", "success"],
  workflow_failed: ["❌ 工作流失败", "danger"],
  execution_interrupted: ["⏸ 执行被中断（可恢复）", "warning"],
  node_started: ["▶ 节点开始", ""],
  node_completed: ["✅ 节点完成", "success"],
  node_failed: ["❌ 节点失败", "danger"],
  node_skipped: ["⏭ 节点跳过（optional）", "warning"],
  waiting_input: ["🙋 等待人工输入", "warning"],
  input_received: ["📥 收到输入", ""],
};

function appendTimeline(eventName, data) {
  const host = document.getElementById("exec-events");
  if (!host) return;
  const [label, cls] = EVENT_LABEL[eventName] || [eventName, ""];
  const detail = data.node ? ` ${data.node}` : "";
  const extra = data.error ? ` — ${truncate(data.error, 120)}`
    : data.output_preview ? ` — ${truncate(String(data.output_preview), 120)}`
    : data.prompt ? ` — ${truncate(String(data.prompt), 80)}` : "";
  host.append(h("div", { class: `exec-event ${cls}` },
    h("span", { class: "mono muted small" }, `${fmtTime(Date.now() / 1000)} `),
    h("span", { class: "small" }, label + detail + extra)));
  host.scrollTop = host.scrollHeight;
}

/** replay persisted events, then render outputs (reload-safe) */
async function replayEvents() {
  try {
    const events = await api.get(`/api/executions/${executionId}/events`);
    for (const row of events) {
      appendTimeline(row.event, row.data || {});
      if (row.event === "node_completed") appendOutput(row.data.node, row.data.output_preview);
      if (row.event === "node_skipped") appendOutput(row.data.node, `skipped: ${row.data.error || ""}`);
      if (row.seq > lastSeq) lastSeq = row.seq;
    }
    if (execution.status === "waiting_input") {
      const lastWait = [...events].reverse().find((e) => e.event === "waiting_input");
      if (lastWait) showHumanInput(lastWait.data.node, lastWait.data.prompt);
    }
    renderOutputs();
  } catch { /* endpoint down */ }
}

function appendOutput(nodeId, preview) {
  if (preview === undefined || preview === null) return;
  const host = document.getElementById("exec-outputs");
  if (!host) return;
  const existing = host.querySelector(`[data-out-node="${nodeId}"]`);
  const row = existing || h("div", { class: "ctx-card exec-output", dataset: { outNode: nodeId } });
  if (!existing) host.append(row);
  row.innerHTML = "";
  row.append(
    h("div", { class: "row" },
      h("span", { class: "mono small" }, nodeId),
      h("span", { class: "grow" }),
      h("button", {
        class: "btn ghost sm",
        onclick: () => showOutputModal(nodeId),
      }, "详情")),
    h("div", { class: "muted small mono" }, truncate(String(preview).replace(/\s+/g, " "), 140)));
}

function renderOutputs() {
  const host = document.getElementById("exec-outputs");
  if (!host || !execution) return;
  const outputs = execution.outputs || {};
  for (const [nodeId, value] of Object.entries(outputs)) {
    const existing = host.querySelector(`[data-out-node="${nodeId}"]`);
    if (!existing) {
      appendOutput(nodeId, typeof value === "string" ? value : JSON.stringify(value));
    }
  }
  if (!host.children.length) {
    host.textContent = "（运行后展示）";
  } else {
    const empty = host.textContent.includes("（运行后展示）");
    if (empty && host.children.length) host.textContent = "";
  }
}

function showOutputModal(nodeId) {
  const value = (execution.outputs || {})[nodeId];
  const text = typeof value === "string" ? value : JSON.stringify(value, null, 2);
  const m = modal({
    title: `节点输出：${nodeId}`,
    body: h("pre", { class: "mono small", style: {
      background: "var(--bg-0)", border: "1px solid var(--border-0)",
      borderRadius: "8px", padding: "12px", maxHeight: "50vh", overflow: "auto",
      whiteSpace: "pre-wrap", wordBreak: "break-word",
    } }, text || "（空）"),
    footer: [h("button", { class: "btn", onclick: () => m.close() }, "关闭")],
  });
}

export function renderContext(panelEl) {
  if (!execution || !instance) {
    panelEl.append(h("div", { class: "ctx-section ctx-card muted" }, "加载中…"));
    return;
  }
  const states = execution.node_states || {};
  const counts = {};
  for (const st of Object.values(states)) counts[st] = (counts[st] || 0) + 1;
  panelEl.append(h("div", { class: "ctx-section" },
    h("div", { class: "ctx-title" }, "执行状态"),
    h("div", { class: "ctx-card" },
      kv("实例", instance.name),
      kv("状态", execution.status),
      kv("开始", fmtTime(execution.created_at)),
      kv("总耗时", fmtDuration((execution.timing || {}).total_ms)),
      execution.error_text ? h("div", { class: "danger-text small mt-8" }, execution.error_text) : null)));
  panelEl.append(h("div", { class: "ctx-section" },
    h("div", { class: "ctx-title" }, "节点统计"),
    h("div", { class: "ctx-card" },
      ...Object.entries(counts).map(([st, n]) => kv(st, String(n))),
      Object.keys(states).length === 0 ? h("span", { class: "muted small" }, "尚无节点状态") : null)));
  panelEl.append(h("div", { class: "ctx-section" },
    h("div", { class: "ctx-title" }, "定义快照"),
    h("div", { class: "ctx-card muted small" },
      `来自「${(instance.definition_snapshot || {}).name || "?"}」v${(instance.definition_snapshot || {}).version || "?"} — 实例独立于后续定义编辑。`)));
}

function kv(k, v) {
  return h("div", { class: "ctx-kv" }, h("span", { class: "k" }, k), h("span", { class: "v" }, String(v)));
}
