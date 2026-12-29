/* Interaction cards (M10): approval gate + mid-run ask_user.
 *
 * Rendered from SSE events (approval_required / ask_user) and from the
 * /pending recovery fetch after a reconnect — every card tracks its state
 * locally so resolve events (approval_resolved / ask_user_answered) can
 * settle it from ANY attached tab, not only the one that answered.
 */

import { api } from "../api.js";
import { h, truncate } from "../ui.js";

function argumentsPreview(args) {
  try {
    return truncate(JSON.stringify(args ?? {}, null, 2), 400);
  } catch {
    return String(args);
  }
}

/**
 * Approval card for one dangerous tool call. Buttons POST .../respond with
 * {request_id, approved}; the server resolves the blocked run thread.
 */
export function approvalCard(sessionId, { request_id, tool_name, args, arguments: argsFromPending, reason, owner }) {
  const state = { resolved: false };
  // live events say ``args``; the /pending recovery list says ``arguments``
  // (destructured to argsFromPending — ``arguments`` is not a legal binding
  // name in strict mode / ES modules and would blank the whole app on load)
  const shownArgs = args ?? argsFromPending ?? {};

  const statusEl = h("div", { class: "ia-status small muted" }, "等待操作者批准…（超时默认拒绝）");
  const buttons = h("div", { class: "row mt-8", style: { gap: "8px" } },
    h("button", {
      class: "btn primary sm",
      onclick: () => respond(true),
    }, "✓ 批准"),
    h("button", {
      class: "btn danger sm",
      onclick: () => respond(false),
    }, "✕ 拒绝"));

  async function respond(approved) {
    if (state.resolved) return;
    for (const b of buttons.querySelectorAll("button")) b.disabled = true;
    try {
      await api.post(`/api/sessions/${sessionId}/respond`, { request_id, approved });
    } catch (e) {
      for (const b of buttons.querySelectorAll("button")) b.disabled = false;
      // 404 = already resolved elsewhere; the resolve event will settle the card
      if (!String(e?.status || e?.message || "").includes("404")) console.warn(e);
    }
  }

  const el = h("div", { class: `ia-card approval${owner ? " nested" : ""}`, dataset: { requestId: request_id } },
    h("div", { class: "ia-head" },
      h("span", { class: "badge warning" }, "审批"),
      owner ? h("span", { class: "tc-owner small muted", title: `由协作者/子 agent「${owner}」发起` }, `↳ ${owner} ›`) : null,
      h("span", { class: "mono small" }, tool_name),
      reason ? h("span", { class: "ia-reason small" }, reason) : null),
    h("pre", { class: "ia-args mono" }, argumentsPreview(shownArgs)),
    buttons, statusEl);

  function setResolved(approved, timedOut) {
    if (state.resolved) return;
    state.resolved = true;
    buttons.remove();
    const label = approved ? "✓ 已批准" : (timedOut ? "⏱ 超时未批准（已拒绝）" : "✕ 已拒绝");
    statusEl.textContent = label;
    statusEl.className = `ia-status small ${approved ? "success-text" : "muted"}`;
    el.classList.add("settled");
  }

  return { el, setResolved };
}

/**
 * ask_user card: question + optional option buttons + free-text input.
 * Answer POSTs {request_id, answer}; empty answer = dismissed.
 */
export function askUserCard(sessionId, { request_id, question, options }) {
  const state = { resolved: false };
  const input = h("input", { class: "input ia-answer", placeholder: "输入你的回答…" });

  async function respond(answer) {
    if (state.resolved) return;
    for (const b of el.querySelectorAll("button")) b.disabled = true;
    input.disabled = true;
    try {
      await api.post(`/api/sessions/${sessionId}/respond`, { request_id, answer });
    } catch (e) {
      for (const b of el.querySelectorAll("button")) b.disabled = false;
      input.disabled = false;
      if (!String(e?.status || e?.message || "").includes("404")) console.warn(e);
    }
  }

  const optionRow = (options || []).length
    ? h("div", { class: "row wrap mt-8", style: { gap: "6px" } },
      ...options.map((opt) => h("button", {
        class: "btn sm", onclick: () => respond(String(opt)),
      }, opt)))
    : null;

  const actions = h("div", { class: "row mt-8", style: { gap: "8px" } },
    input,
    h("button", { class: "btn primary sm", onclick: () => respond(input.value) }, "发送"),
    h("button", { class: "btn ghost sm", onclick: () => respond("") }, "跳过"));

  const statusEl = h("div", { class: "ia-status small muted" }, "等待回答…（超时后 Agent 将自行决策继续）");
  const el = h("div", { class: "ia-card question", dataset: { requestId: request_id } },
    h("div", { class: "ia-head" }, h("span", { class: "badge accent" }, "提问"), h("span", { class: "ia-reason" }, question || "")),
    optionRow, actions, statusEl);

  function setAnswered(answer, timedOut) {
    if (state.resolved) return;
    state.resolved = true;
    if (actions) actions.remove();
    if (optionRow) optionRow.querySelectorAll("button").forEach((b) => { b.disabled = true; });
    const label = timedOut ? "⏱ 超时未回答（Agent 已自行继续）"
      : (answer ? `你的回答：${answer}` : "已跳过（Agent 将自行决策）");
    statusEl.textContent = label;
    statusEl.className = "ia-status small muted";
    el.classList.add("settled");
  }

  return { el, setAnswered };
}
