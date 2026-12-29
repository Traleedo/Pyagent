/* Tool call card: the execution component for tool calls (chat + workflow).
 *
 * States: pending → running → success | failed | cancelled — driven ONLY by
 * runtime events; there is no simulated progress anywhere.
 *
 * ``owner`` marks a call made by a delegated worker / sub-agent: it renders
 * nested under the delegation card, labelled with who made it.
 */

import { fmtDuration, h, truncate } from "../ui.js";

const STATUS_LABEL = {
  pending: "待执行",
  running: "执行中",
  success: "成功",
  failed: "失败",
  cancelled: "已取消",
};

export function toolCallCard({ callId, name, args = {}, handoff = false, owner = null }) {
  let status = "pending";
  let expanded = false;
  let durationMs = null;
  let resultText = "";
  let errorText = "";

  const icon = h("span", { class: "tc-icon", html: handoff ? "🤝" : "🔧" });
  const ownerEl = owner
    ? h("span", { class: "tc-owner small muted", title: `由协作者/子 agent「${owner}」执行` }, `↳ ${owner} ›`)
    : null;
  const nameEl = h("span", { class: "tc-name mono" }, name);
  const badgeEl = handoff ? h("span", { class: "badge purple" }, "委派") : null;
  const dotEl = h("span", { class: "status-dot running" });
  const stateEl = h("span", { class: "tc-state" }, STATUS_LABEL[status]);
  const durationEl = h("span", { class: "tc-duration mono muted" }, "");
  const traceEl = h("span", { class: "tc-trace" }); // a delegation links to its own trace once it ran
  const previewEl = h("div", { class: "tc-preview muted small mono" }, "");
  const bodyEl = h("div", { class: "tc-body", style: { display: "none" } });

  const header = h("div", { class: "tc-header", onclick: () => { expanded = !expanded; paint(); } },
    icon, ownerEl, nameEl, badgeEl, h("span", { class: "grow" }), traceEl, durationEl, dotEl, stateEl,
    h("span", { class: "tc-chevron muted" }, "▾"));

  const el = h("div", { class: `tool-card${owner ? " nested" : ""}`, dataset: { callId } }, header, previewEl, bodyEl);

  function linkTrace(runId, onViewTrace) {
    if (!runId || typeof onViewTrace !== "function") return;
    traceEl.replaceChildren(h("button", {
      class: "btn ghost sm", title: "查看这次委派的 Trace（协作者/子 agent 的 run/step/tool spans）",
      onclick: (e) => { e.stopPropagation(); onViewTrace(runId); },
    }, "Trace"));
  }

  function paint() {
    dotEl.className = `status-dot ${status === "success" ? "success" : status}`;
    stateEl.textContent = STATUS_LABEL[status] || status;
    durationEl.textContent = durationMs !== null && durationMs !== undefined ? fmtDuration(durationMs) : "";
    el.classList.toggle("failed", status === "failed");
    el.classList.toggle("cancelled", status === "cancelled");
    header.querySelector(".tc-chevron").textContent = expanded ? "▴" : "▾";
    bodyEl.style.display = expanded ? "" : "none";

    if (status === "failed" || status === "cancelled") {
      previewEl.textContent = truncate(errorText, 160);
      previewEl.classList.add("danger-text");
    } else if (status === "success" && resultText) {
      previewEl.textContent = truncate(resultText.replace(/\s+/g, " "), 160);
      previewEl.classList.remove("danger-text");
    } else {
      previewEl.textContent = "";
    }

    if (expanded) {
      bodyEl.replaceChildren(
        argBlock(args),
        status === "failed" || status === "cancelled"
          ? detailBlock("错误", errorText, "danger-text")
          : detailBlock("结果", resultText),
      );
    }
  }

  function argBlock(argsValue) {
    let pretty;
    try {
      pretty = typeof argsValue === "string" ? JSON.stringify(JSON.parse(argsValue), null, 2) : JSON.stringify(argsValue, null, 2);
    } catch {
      pretty = String(argsValue);
    }
    return detailBlock("参数", pretty);
  }

  function detailBlock(label, text, extraClass = "") {
    return h("div", { class: "tc-detail" },
      h("div", { class: "tc-detail-label muted small" }, label),
      h("pre", { class: `tc-detail-body mono small ${extraClass}` }, text || "（空）"));
  }

  return {
    el,
    callId,
    name,
    get status() { return status; },
    setRunning() { status = "running"; paint(); },
    setCompleted({ duration = null, result = "", traceRunId = null, onViewTrace = null } = {}) {
      status = "success";
      durationMs = duration;
      resultText = String(result ?? "");
      linkTrace(traceRunId, onViewTrace);
      paint();
    },
    setFailed({ error = "", resultStatus = "failed", duration = null } = {}) {
      status = resultStatus === "cancelled" ? "cancelled" : "failed";
      durationMs = duration;
      errorText = String(error ?? "");
      paint();
    },
  };
}
