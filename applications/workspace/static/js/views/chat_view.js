/* Chat view — the core Agent conversation surface.
 *
 * All state comes from the runtime via the SSE event stream; history is
 * replayed from durable message rows. No simulated streaming anywhere.
 *
 * Event wiring (backend services/chat_service.py):
 *   message_started/message_delta/message_completed → streaming bubble
 *   tool_started/tool_completed/tool_failed         → tool call cards
 *   agent_handoff(_completed)                        → delegation cards
 *   planning_step                                   → plan note
 *   step_completed                                  → context panel stats
 *   run_completed / run_failed / execution_interrupted / stream_closed
 */

import { api, sseConnect } from "../api.js";
import { icons } from "../icons.js";
import { renderMarkdown } from "../markdown.js";
import { store } from "../store.js";
import { clear, copyText, fmtDuration, fmtTime, fmtTokens, h, modal, toast, truncate } from "../ui.js";
import { toolCallCard } from "../components/tool_call_card.js";

export const id = "chat";
export const title = "Chat";
export const desc = "Agent 对话（真实 Runtime 流式）";

let currentSessionId = null;
let sse = null;               // {close()} handle
let runActive = false;
let agentSelect = null;

// the streaming bubble currently being appended to
let bubble = null;            // {el, body, raw, timer}
let lastRunStats = null;      // {steps, tokens, duration_ms}

/* ------------------------------------------------------------------ */
/* render                                                             */
/* ------------------------------------------------------------------ */

export function render(viewEl, ctx) {
  const newId = ctx.params[0] || null;
  if (newId !== currentSessionId) {
    closeStream();
    currentSessionId = newId;
    bubble = null;
    runActive = false;
  }

  viewEl.style.display = "flex";
  viewEl.style.flexDirection = "column";
  viewEl.style.overflow = "hidden";

  if (!store.state.sessions.length && !currentSessionId) {
    viewEl.append(h("div", { class: "empty", style: { flex: "1" } },
      h("span", { class: "icon", html: icons.chat }),
      h("div", { class: "title" }, "开始一个 Agent 会话"),
      h("div", {}, "左侧新建会话，或先到 Agents 页创建你的 Agent。")));
    return;
  }

  viewEl.append(
    h("div", { id: "chat-scroll", style: { flex: "1 1 auto", minHeight: "0", overflowY: "auto" } },
      h("div", { id: "chat-messages", style: { maxWidth: "860px", margin: "0 auto", padding: "18px 20px" } })),
    h("div", { id: "composer-bar", style: { flex: "none" } }),
  );
  renderMessages();
}

async function renderMessages() {
  const container = document.getElementById("chat-messages");
  if (!container) return;
  clear(container);

  if (!currentSessionId) {
    container.append(h("div", { class: "empty", style: { padding: "120px 20px" } },
      h("span", { class: "icon", html: icons.chat }),
      h("div", { class: "title" }, "选择或新建一个会话")));
    renderComposer();
    return;
  }

  let rows = [];
  try {
    rows = await api.get(`/api/sessions/${currentSessionId}/messages`);
  } catch (e) {
    container.append(h("div", { class: "empty" }, String(e.message || e)));
    renderComposer();
    return;
  }

  if (!rows.length) {
    container.append(h("div", { class: "empty", style: { padding: "100px 20px" } },
      h("div", { class: "title" }, "新会话"),
      h("div", {}, "发送第一条消息，Agent 将基于真实 Runtime 开始工作。")));
  }
  for (const row of rows) {
    if (row.status === "empty") continue;
    container.append(nodeForHistoryRow(row));
  }
  renderComposer();
  scrollBottom(true);
}

function nodeForHistoryRow(row) {
  if (row.role === "user") return userBubble(row.content, row.created_at);
  if (row.role === "tool") {
    const call = (row.tool_calls && row.tool_calls[0]) || {};
    const card = toolCallCard({
      callId: row.tool_call_id || String(row.seq),
      name: call.name || "tool",
      args: call.arguments ?? {},
    });
    if (row.status === "failed") {
      card.setFailed({ error: row.error_text || row.content, duration: row.timing?.duration_ms });
    } else {
      card.setCompleted({ duration: row.timing?.duration_ms, result: row.content });
    }
    return card.el;
  }
  // assistant (skip streaming/empty leftovers — they are superseded rows)
  return assistantBubble(row.content || `（${row.status}）`, row.created_at, row.error_text);
}

/* ---------------- bubbles ---------------- */

function userBubble(content, ts) {
  return h("div", { class: "msg row", style: { justifyContent: "flex-end", marginBottom: "14px" } },
    h("div", { class: "msg-bubble user" },
      h("div", { class: "msg-meta" }, "You · ", fmtTime(ts)),
      h("div", { class: "msg-content", style: { whiteSpace: "pre-wrap" } }, content || "")));
}

function assistantBubble(content, ts, errorText = null, streaming = false) {
  const body = h("div", { class: "msg-content" });
  const el = h("div", { class: "msg row", style: { justifyContent: "flex-start", marginBottom: "14px" } },
    h("div", { class: `msg-bubble agent${streaming ? " streaming" : ""}` },
      h("div", { class: "msg-meta" }, "Agent · ", fmtTime(ts)),
      body,
      errorText ? h("div", { class: "danger-text small mt-8" }, errorText) : null));
  if (content) body.appendChild(renderMarkdown(content));
  else if (streaming) body.append(h("span", { class: "caret" }));
  return el;
}

/* ---------------- live streaming bubble ---------------- */

function openLiveBubble() {
  closeBubble();
  const body = h("div", { class: "msg-content" }, h("span", { class: "caret" }));
  const el = h("div", { class: "msg row", style: { justifyContent: "flex-start", marginBottom: "14px" } },
    h("div", { class: "msg-bubble agent streaming" },
      h("div", { class: "msg-meta" }, "Agent · 生成中…"),
      body));
  appendToChat(el);
  bubble = { el, body, raw: "", timer: null };
  scrollBottom();
}

function appendLiveText(text) {
  if (!bubble) openLiveBubble();
  bubble.raw += text;
  if (!bubble.timer) {
    bubble.timer = setTimeout(() => {
      bubble.timer = null;
      if (!bubble) return;
      bubble.body.replaceChildren(renderMarkdown(bubble.raw), h("span", { class: "caret" }));
      scrollBottom();
    }, 60);
  }
}

function closeBubble() {
  if (!bubble) return;
  if (bubble.timer) clearTimeout(bubble.timer);
  bubble.body.replaceChildren(renderMarkdown(bubble.raw));
  bubble.el.querySelector(".msg-bubble").classList.remove("streaming");
  bubble = null;
  scrollBottom();
}

/* ---------------- tool cards / plan notes ---------------- */

function appendToolCard(callId, name, args, handoff) {
  const card = toolCallCard({ callId, name, args, handoff });
  card.setRunning();
  appendToChat(card.el);
  scrollBottom();
  return card;
}

function appendPlanNote(plan) {
  const el = h("div", { class: "plan-note mb-8" },
    h("div", { class: "plan-head", onclick: (e) => {
      const b = e.currentTarget.parentElement.querySelector(".plan-body");
      b.style.display = b.style.display === "none" ? "" : "none";
    } }, "🧭 规划步骤", h("span", { class: "grow" }), h("span", { class: "muted" }, "点击展开")),
    h("div", { class: "plan-body", style: { display: "none" } }, renderMarkdown(plan)));
  appendToChat(el);
  scrollBottom();
}

/* ------------------------------------------------------------------ */
/* composer                                                           */
/* ------------------------------------------------------------------ */

function renderComposer() {
  const bar = document.getElementById("composer-bar");
  if (!bar) return;
  clear(bar);
  const session = store.state.sessions.find((s) => s.session_id === currentSessionId);
  const agents = store.state.agents;

  agentSelect = h("select", { class: "select", style: { width: "200px" }, title: "当前会话使用的 Agent" },
    ...agents.map((a) => h("option", {
      value: a.agent_id,
      selected: session && session.agent_id === a.agent_id || undefined,
    }, a.name)),
    agents.length ? "" : h("option", {}, "（无 Agent）"));
  agentSelect.addEventListener("change", async () => {
    if (!currentSessionId || !agentSelect.value) return;
    try {
      await api.patch(`/api/sessions/${currentSessionId}`, { agent_id: agentSelect.value });
      toast("已切换 Agent（下一轮对话生效）", "success");
      await store.refreshSessions();
    } catch (e) { toast(String(e.message || e), "error"); }
  });

  const textarea = h("textarea", {
    class: "textarea composer-input",
    placeholder: currentSessionId
      ? (runActive ? "Agent 正在执行…" : "给 Agent 派任务…（Enter 发送，Shift+Enter 换行）")
      : "先选择或新建会话",
    rows: 2,
    disabled: !currentSessionId || runActive || undefined,
    onkeydown: (e) => {
      if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); }
    },
  });

  const sendBtn = h("button", {
    class: "btn primary", title: "发送", html: icons.send,
    disabled: !currentSessionId || runActive || undefined,
    onclick: () => send(),
  });
  const stopBtn = h("button", {
    class: "btn danger", title: "停止执行", html: icons.stop,
    style: { display: runActive ? "" : "none" },
    onclick: () => stopRun(),
  });
  const regenBtn = h("button", {
    class: "btn ghost", title: "重新生成上一条回答",
    onclick: () => regenerate(),
  }, "↻ 重新生成");
  regenBtn.style.display = runActive ? "none" : "";

  bar.style.cssText = "flex:none;border-top:1px solid var(--border-0);background:var(--bg-1);padding:10px 20px;";
  bar.append(h("div", { style: { maxWidth: "860px", margin: "0 auto" } },
    h("div", { class: "row mb-8" },
      agentSelect,
      h("span", { class: "grow" }),
      regenBtn),
    h("div", { class: "row", style: { alignItems: "flex-end" } },
      h("div", { class: "grow" }, textarea),
      stopBtn, sendBtn)));
}

async function send() {
  const textarea = document.querySelector(".composer-input");
  if (!textarea || !textarea.value.trim() || !currentSessionId) return;
  const text = textarea.value.trim();
  textarea.value = "";
  const ok = await startRun(`/api/sessions/${currentSessionId}/chat`, { text });
  if (!ok) textarea.value = text; // restore the draft when the run did not start
}

async function regenerate() {
  if (!currentSessionId || runActive) return;
  await startRun(`/api/sessions/${currentSessionId}/regenerate`, {});
}

async function startRun(url, body) {
  let resp;
  try {
    resp = await api.post(url, body);
  } catch (e) {
    toast(String(e.message || e), "error");
    return false;
  }
  setRunActive(true);
  openStream();
  return true;
}

async function stopRun() {
  if (!currentSessionId) return;
  try {
    const resp = await api.post(`/api/sessions/${currentSessionId}/stop`, {});
    if (!resp.stopped) toast("当前没有正在运行的任务");
  } catch (e) { toast(String(e.message || e), "error"); }
}

function setRunActive(active) {
  runActive = active;
  renderComposer();
  if (active) {
    lastRunStats = { steps: 0, tokens: null, startedAt: Date.now() };
  }
  renderContextPanelLive();
}

/* ------------------------------------------------------------------ */
/* SSE event stream                                                   */
/* ------------------------------------------------------------------ */

let liveCards = new Map(); // callId → card

function openStream() {
  if (sse || !currentSessionId) return;
  sse = sseConnect({
    url: `/api/sessions/${currentSessionId}/stream`,
    onEvent: handleEvent,
    onError: () => { /* stream broken without stream_closed: recover to idle */ },
  });
}

function closeStream() {
  if (sse) { sse.close(); sse = null; }
  liveCards = new Map();
}

let lastSeq = 0;

function handleEvent(event) {
  if (event.seq <= lastSeq) return; // dedupe replays
  lastSeq = Math.max(lastSeq, event.seq || 0);
  const data = event.data || {};

  switch (event.event) {
    case "run_started":
      setRunActive(true);
      refreshSessionsQuiet();
      if (data.resumed_from) appendStatusLine(`↻ 已从暂停点恢复运行（checkpoint: ${data.resumed_from.slice(0, 8)}…）`, "");
      break;
    case "message_started":
      openLiveBubble();
      break;
    case "message_delta":
      appendLiveText(data.text || "");
      break;
    case "message_completed":
      // replace the streaming bubble with the authoritative final content
      replaceLastAssistant(data.content);
      break;
    case "tool_started":
      liveCards.set(data.call_id, appendToolCard(data.call_id, data.tool_name, data.arguments, data.handoff));
      noteToolInContext(data.tool_name, "running");
      break;
    case "agent_handoff":
      liveCards.set(data.call_id, appendToolCard(data.call_id, data.tool_name, data.arguments, true));
      break;
    case "tool_completed":
    case "agent_handoff_completed": {
      const card = liveCards.get(data.call_id);
      if (card) card.setCompleted({ duration: data.duration_ms, result: data.result_preview });
      noteToolInContext(data.tool_name, "success", data.duration_ms);
      break;
    }
    case "tool_failed": {
      const card = liveCards.get(data.call_id);
      if (card) card.setFailed({ error: data.error, resultStatus: data.status });
      noteToolInContext(data.tool_name, data.status || "failed");
      break;
    }
    case "planning_step":
      appendPlanNote(data.plan || "");
      break;
    case "step_completed":
      if (lastRunStats) {
        lastRunStats.steps += 1;
        if (data.token_usage) lastRunStats.tokens = data.token_usage;
        renderContextPanelLive();
      }
      break;
    case "run_completed":
      closeBubble();
      lastRunStats = { ...(lastRunStats || {}), duration_ms: data.duration_ms, steps: data.steps, tokens: data.token_usage };
      setRunActive(false);
      refreshSessionsQuiet();
      refreshRunsPanel();
      break;
    case "run_failed":
      closeBubble();
      appendStatusLine(`执行失败：${data.error || "未知错误"}`, "danger-text");
      setRunActive(false);
      break;
    case "execution_interrupted":
      closeBubble();
      for (const [, card] of liveCards) {
        if (card.status === "running" || card.status === "pending") {
          card.setFailed({ error: "已由用户取消", resultStatus: "cancelled" });
        }
      }
      appendStatusLine("执行已被中断（任务已暂停，可重新生成或继续对话）", "");
      setRunActive(false);
      break;
    case "stream_closed":
      closeStream();
      break;
    default:
      break;
  }
}

function replaceLastAssistant(content) {
  closeBubble();
  // If the bubble already shows this text, keep it; otherwise patch the last
  // assistant bubble (the runtime may reuse the row without extra deltas).
  const container = document.getElementById("chat-messages");
  if (!container) return;
  const bubbles = container.querySelectorAll(".msg-bubble.agent .msg-content");
  const last = bubbles[bubbles.length - 1];
  if (last && !last.textContent.trim()) {
    last.replaceChildren(renderMarkdown(content));
  }
  scrollBottom();
}

function appendStatusLine(text, cls) {
  appendToChat(h("div", { class: `small ${cls} mb-8`, style: { opacity: 0.85 } }, text));
  scrollBottom();
}

function appendToChat(el) {
  const container = document.getElementById("chat-messages");
  if (!container) return;
  container.appendChild(el);
}

let scrollPinned = true;
function scrollBottom(force = false) {
  const scroller = document.getElementById("chat-scroll");
  if (!scroller) return;
  if (force) scrollPinned = true;
  if (!scrollPinned) return;
  scroller.scrollTop = scroller.scrollHeight;
}

function refreshSessionsQuiet() {
  store.refreshSessions().catch(() => {});
}

/* ------------------------------------------------------------------ */
/* context panel                                                      */
/* ------------------------------------------------------------------ */

export function renderContext(panelEl, ctx) {
  const session = ctx.params[0]
    ? store.state.sessions.find((s) => s.session_id === ctx.params[0]) : null;
  const agent = session && session.agent_id
    ? store.state.agents.find((a) => a.agent_id === session.agent_id) : null;

  panelEl.append(h("div", { class: "ctx-section" },
    h("div", { class: "ctx-title" }, "当前会话"),
    session
      ? h("div", { class: "ctx-card" },
        kv("标题", session.title),
        kv("状态", session.status),
        kv("创建", fmtTime(session.created_at)),
        kv("更新", fmtTime(session.updated_at)))
      : h("div", { class: "ctx-card muted" }, "未选择会话")));

  panelEl.append(h("div", { class: "ctx-section" },
    h("div", { class: "ctx-title" }, "当前 Agent"),
    agent
      ? h("div", { class: "ctx-card" },
        kv("名称", agent.name),
        kv("模型", agent.model_id || "默认"),
        kv("max_steps", agent.max_steps),
        agent.description ? h("div", { class: "muted small mt-8" }, agent.description) : null,
        h("div", { class: "row wrap mt-8" },
          agent.enable_file_tools ? h("span", { class: "badge teal" }, "文件工具") : null,
          agent.enable_shell ? h("span", { class: "badge warning" }, "Shell") : null,
          agent.enable_memory ? h("span", { class: "badge purple" }, "记忆") : null,
          (agent.tool_names || []).length ? h("span", { class: "badge" }, `${agent.tool_names.length} 插件工具`) : null))
      : h("div", { class: "ctx-card muted" }, "未绑定 Agent")));

  panelEl.append(h("div", { id: "ctx-run", class: "ctx-section" }));
  renderContextPanelLive();

  panelEl.append(h("div", { id: "ctx-runs", class: "ctx-section" }));
  refreshRunsPanel();

  const health = store.state.health;
  if (health) {
    panelEl.append(h("div", { class: "ctx-section" },
      h("div", { class: "ctx-title" }, "Runtime"),
      h("div", { class: "ctx-card" },
        kv("模型", health.model ? health.model.model_id : "-"),
        kv("API", health.model && health.model.api_key_set ? "已配置" : "缺少 PYAGENT_API_KEY"))));
  }
}

function renderContextPanelLive() {
  const host = document.getElementById("ctx-run");
  if (!host) return;
  clear(host);
  host.append(h("div", { class: "ctx-title" }, "运行状态"));
  if (runActive) {
    host.append(h("div", { class: "ctx-card" },
      h("div", { class: "row mb-8" },
        h("span", { class: "status-dot running" }),
        h("span", {}, "执行中…")),
      kv("步数", String(lastRunStats?.steps ?? 0)),
      lastRunStats?.tokens
        ? kv("Token", `${fmtTokens(lastRunStats.tokens.input_tokens)} → ${fmtTokens(lastRunStats.tokens.output_tokens)}`)
        : null,
      lastRunStats?.tokens?.cached_tokens
        ? kv("缓存命中", fmtTokens(lastRunStats.tokens.cached_tokens))
        : null,
      h("div", { class: "muted small mt-8" }, "工具调用与流式输出见聊天区")));
  } else if (lastRunStats && lastRunStats.steps) {
    host.append(h("div", { class: "ctx-card" },
      h("div", { class: "row mb-8" }, h("span", { class: "status-dot success" }), h("span", {}, "空闲")),
      kv("上次步数", String(lastRunStats.steps)),
      kv("上次耗时", fmtDuration(lastRunStats.duration_ms)),
      lastRunStats.tokens
        ? kv("Token", `${fmtTokens(lastRunStats.tokens.input_tokens)} → ${fmtTokens(lastRunStats.tokens.output_tokens)}`)
        : null,
      lastRunStats?.tokens?.cached_tokens
        ? kv("缓存命中", fmtTokens(lastRunStats.tokens.cached_tokens))
        : null));
  } else {
    host.append(h("div", { class: "ctx-card muted" }, "尚未运行"));
  }
}

/* ---------------- checkpoint runs (M9): list / resume / trace ---------------- */

const RUN_STATUS_BADGE = {
  success: ["success", "成功"], running: ["accent", "运行中"], paused: ["warning", "已暂停"],
  error: ["danger", "失败"], max_steps_error: ["warning", "步数耗尽"],
};

async function refreshRunsPanel() {
  const host = document.getElementById("ctx-runs");
  if (!host || !currentSessionId) return;
  let runs = [];
  try {
    runs = await api.get(`/api/sessions/${currentSessionId}/runs`);
  } catch { return; }
  clear(host);
  host.append(h("div", { class: "ctx-title" }, `运行记录（${runs.length}）`));
  if (!runs.length) {
    host.append(h("div", { class: "ctx-card muted small" }, "暂无 checkpoint 运行。"));
    return;
  }
  const card = h("div", { class: "ctx-card" });
  for (const run of runs.slice(0, 6)) {
    const [cls, label] = RUN_STATUS_BADGE[run.status] || ["", run.status];
    card.append(h("div", { class: "row", style: { padding: "3px 0", fontSize: "12px" } },
      h("span", { class: `badge ${cls}` }, label),
      h("span", { class: "muted", style: { minWidth: "44px" } }, fmtTime(run.created_at)),
      h("span", { class: "grow", style: { overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" } },
        truncate(run.task || "", 18)),
      h("button", {
        class: "btn ghost sm", title: "查看 M9 Trace（run/step/tool spans）",
        onclick: () => showTraceModal(run),
      }, "Trace"),
      run.resumable && !runActive
        ? h("button", {
          class: "btn sm primary", title: "从暂停点恢复执行",
          onclick: () => resumeRun(),
        }, "恢复") : null));
  }
  host.append(card);
  if (runs.some((r) => r.resumable) && !runActive) {
    host.append(h("button", {
      class: "btn sm primary mt-8", style: { width: "100%" },
      onclick: () => resumeRun(),
    }, "↻ 恢复最近的暂停运行"));
  }
}

async function resumeRun() {
  if (!currentSessionId || runActive) return;
  try {
    await api.post(`/api/sessions/${currentSessionId}/resume`);
    setRunActive(true);
    openStream();
    toast("已开始恢复执行", "success");
  } catch (e) { toast(String(e.message || e), "error"); }
}

async function showTraceModal(run) {
  let spans = [];
  try {
    spans = await api.get(`/api/sessions/${currentSessionId}/trace/${run.run_id.slice(0, 16)}`);
  } catch (e) { toast(String(e.message || e), "error"); return; }
  const KIND_ICON = { run: "▶", step: "⚡", planning: "🧭", answer: "✅", tool: "🔧" };
  const body = h("div", { style: { display: "flex", flexDirection: "column", gap: "6px" } });
  for (const span of spans) {
    body.append(h("div", { class: "ctx-card", style: { padding: "6px 10px" } },
      h("div", { class: "row" },
        h("span", {}, KIND_ICON[span.kind] || "•"),
        h("span", { class: "small", style: { fontWeight: 600 } }, span.name),
        h("span", { class: "grow" }),
        span.duration !== null && span.duration !== undefined
          ? h("span", { class: "muted small mono" }, fmtDuration(span.duration * 1000)) : null,
        span.status && span.status !== "ok"
          ? h("span", { class: "badge danger" }, span.status) : null),
      Object.keys(span.attributes || {}).length
        ? h("div", { class: "muted small mono mt-8", style: { wordBreak: "break-all" } },
          truncate(JSON.stringify(span.attributes), 160)) : null));
  }
  const m = modal({
    title: `Trace：${truncate(run.task || run.run_id, 30)}（${spans.length} spans）`,
    body,
    footer: [h("button", { class: "btn", onclick: () => m.close() }, "关闭")],
  });
}

function noteToolInContext() { /* reserved: aggregated tool list lands with plugin logs */ }

function kv(k, v) {
  return h("div", { class: "ctx-kv" }, h("span", { class: "k" }, k), h("span", { class: "v" }, String(v)));
}

/* ---------------- session helpers used by the sidebar ---------------- */

export function newSession() {
  const agents = store.state.agents;
  const body = h("div", {},
    h("div", { class: "field" },
      h("label", {}, "会话标题（可选）"),
      h("input", { class: "input", id: "ns-title", placeholder: "留空自动命名" })),
    h("div", { class: "field" },
      h("label", {}, "选择 Agent"),
      agents.length
        ? h("select", { class: "select", id: "ns-agent" },
          ...agents.map((a, i) => h("option", {
            value: a.agent_id, selected: i === 0 || undefined,
          }, `${a.name}${a.description ? ` — ${truncate(a.description, 40)}` : ""}`)))
        : h("div", { class: "muted small" }, "当前工作空间还没有 Agent，先到 Agents 页创建。")));
  const m = modal({
    title: "新建会话",
    body,
    footer: [
      h("button", { class: "btn", onclick: () => m.close() }, "取消"),
      h("button", {
        class: "btn primary", onclick: async () => {
          const agentSel = body.querySelector("#ns-agent");
          try {
            const session = await api.post(
              `/api/workspaces/${store.state.workspaceId}/sessions`,
              {
                title: body.querySelector("#ns-title").value || null,
                agent_id: agentSel && agentSel.value ? agentSel.value : null,
              });
            await store.refreshSessions();
            m.close();
            location.hash = `#/chat/${session.session_id}`;
          } catch (e) { toast(String(e.message || e), "error"); }
        },
      }, "创建"),
    ],
  });
}

export function renameSession(session) {
  const input = h("input", { class: "input", value: session.title });
  const m = modal({
    title: "重命名会话",
    body: h("div", { class: "field" }, input),
    footer: [
      h("button", { class: "btn", onclick: () => m.close() }, "取消"),
      h("button", {
        class: "btn primary", onclick: async () => {
          await api.patch(`/api/sessions/${session.session_id}`, { title: input.value });
          await store.refreshSessions();
          m.close();
        },
      }, "保存"),
    ],
  });
}
