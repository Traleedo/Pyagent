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
 *
 * Stream lifecycle: the SSE stream attaches when a session view opens (with
 * the server's current seq as since_seq, so nothing old is replayed and
 * nothing new is missed) and survives page-level navigation via reconnect on
 * error — entering a session mid-run resumes live updates from the durable
 * streaming row. lastSeq is per-session state and resets on session switch.
 */

import { api, sseConnect } from "../api.js";
import { icons } from "../icons.js";
import { renderMarkdown } from "../markdown.js";
import { store } from "../store.js";
import { clear, fmtDuration, fmtTime, fmtTokens, h, modal, toast, truncate } from "../ui.js";
import { toolCallCard } from "../components/tool_call_card.js";
import { approvalCard, askUserCard } from "../components/interaction_cards.js";

export const id = "chat";
export const title = "Chat";
export const desc = "Agent 对话（真实 Runtime 流式）";

let currentSessionId = null;
let sse = null;               // {close()} handle
let sseConnecting = false;
let reconnectTimer = null;
let runActive = false;

// the streaming bubble currently being appended to
let bubble = null;            // {el, body, raw, timer, seq}
let lastRunStats = null;      // {steps, tokens, duration_ms}
let lastSeq = 0;              // per-session SSE high-water mark
let liveCards = new Map();    // callId → card
let interactionCards = new Map(); // request_id → interaction card (M10)

/* ------------------------------------------------------------------ */
/* render                                                             */
/* ------------------------------------------------------------------ */

export function render(viewEl, ctx) {
  const newId = ctx.params[0] || null;
  if (newId !== currentSessionId) {
    resetSessionState();
    currentSessionId = newId;
  }

  viewEl.style.display = "flex";
  viewEl.style.flexDirection = "column";
  viewEl.style.overflow = "hidden";

  if (!currentSessionId) {
    renderLanding(viewEl);
    return;
  }

  viewEl.append(
    h("div", { id: "chat-scroll", style: { flex: "1 1 auto", minHeight: "0", overflowY: "auto" } },
      h("div", { id: "chat-messages", style: { maxWidth: "780px", margin: "0 auto", padding: "24px 24px 12px" } })),
    h("div", { id: "composer-bar", style: { flex: "none" } }),
  );
  wireScrollPinning();
  renderMessages().then(() => {
    openStream();      // always-on stream: live updates + other-tab runs
    attachIfRunning(); // composer state when entering a session mid-run
    recoverPendingInteractions(); // unresolved approval/ask cards (M10)
    refreshTodosPanel();
  });
}

export function onLeave() {
  closeStream();
  clearTimeout(reconnectTimer);
  bubble = null;
  runActive = false;
  lastRunStats = null;
}

function resetSessionState() {
  closeStream();
  clearTimeout(reconnectTimer);
  bubble = null;
  runActive = false;
  lastRunStats = null;
  lastSeq = 0;
  liveCards = new Map();
  interactionCards = new Map();
}

async function renderMessages() {
  const container = document.getElementById("chat-messages");
  if (!container) return;
  delete container.dataset.loaded;
  clear(container);

  if (!currentSessionId) return;

  let rows = [];
  try {
    rows = await api.get(`/api/sessions/${currentSessionId}/messages`);
  } catch (e) {
    container.append(h("div", { class: "empty" }, String(e.message || e)));
    renderComposer();
    container.dataset.loaded = "1";
    return;
  }

  if (!rows.length) {
    container.append(h("div", { class: "chat-hello" },
      h("div", { class: "chat-hello-icon", html: icons.chat }),
      h("div", { class: "chat-hello-title" }, "新会话"),
      h("div", { class: "chat-hello-sub" }, "发送第一条消息，Agent 将基于真实 Runtime 开始工作。")));
  }
  for (const row of rows) {
    if (row.status === "empty") continue;
    if (row.status === "streaming" && row.role === "assistant") {
      // entering mid-run: rehydrate the durable streaming row as the live bubble
      openLiveBubble(row.seq, row.content || "");
      continue;
    }
    container.append(nodeForHistoryRow(row));
  }
  renderComposer();
  container.dataset.loaded = "1";
  scrollBottom(true);
}

function nodeForHistoryRow(row) {
  if (row.role === "user") return userBubble(row.content, row.created_at, row.seq);
  if (row.role === "tool") {
    const call = (row.tool_calls && row.tool_calls[0]) || {};
    const isDelegation = Boolean(call.delegation_run_id);
    const card = toolCallCard({
      callId: row.tool_call_id || String(row.seq),
      name: call.display_name || call.name || "tool",
      args: call.arguments ?? {},
      handoff: isDelegation,
      owner: call.owner || null, // a step made inside a delegation by its worker
    });
    if (row.status === "failed") {
      card.setFailed({ error: row.error_text || row.content, duration: row.timing?.duration_ms });
    } else {
      card.setCompleted({
        duration: row.timing?.duration_ms, result: row.content,
        traceRunId: call.delegation_run_id || null,
        onViewTrace: (runId) => openDelegationTrace(runId, call.display_name || call.name),
      });
    }
    card.el.dataset.seq = row.seq;
    return card.el;
  }
  // assistant (skip streaming/empty leftovers — they are superseded rows)
  return assistantBubble(row.content || `（${row.status}）`, row.created_at, row.error_text, false, row.seq);
}

/* ---------------- bubbles ---------------- */

function userBubble(content, ts, seq = null) {
  const el = h("div", { class: "msg row user-row" },
    h("div", { class: "msg-bubble user" },
      h("div", { class: "msg-content", style: { whiteSpace: "pre-wrap" } }, content || "")));
  if (seq !== null) el.dataset.seq = seq;
  return el;
}

function assistantBubble(content, ts, errorText = null, streaming = false, seq = null) {
  const body = h("div", { class: "msg-content" });
  const el = h("div", { class: "msg row" },
    h("div", { class: `msg-bubble agent${streaming ? " streaming" : ""}` },
      body,
      errorText ? h("div", { class: "danger-text small mt-8" }, errorText) : null));
  if (seq !== null) el.dataset.seq = seq;
  if (content) body.appendChild(renderMarkdown(content));
  else if (streaming) body.append(h("span", { class: "caret" }));
  return el;
}

/* ---------------- live streaming bubble ---------------- */

function openLiveBubble(seq = null, initialText = "") {
  closeBubble();
  const body = h("div", { class: "msg-content" });
  const el = h("div", { class: "msg row" },
    h("div", { class: "msg-bubble agent streaming" }, body));
  if (seq !== null) el.dataset.seq = seq;
  appendToChat(el);
  bubble = { el, body, raw: initialText, timer: null, seq };
  if (initialText) body.replaceChildren(renderMarkdown(initialText), h("span", { class: "caret" }));
  else body.append(h("span", { class: "caret" }));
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

function appendToolCard(callId, name, args, handoff, owner = null) {
  const card = toolCallCard({ callId, name, args, handoff, owner });
  card.setRunning();
  appendToChat(card.el);
  scrollBottom();
  return card;
}

// A delegation (worker / sub-agent) links to its own trace once it has run.
function openDelegationTrace(runId, label) {
  showTraceModal({ run_id: runId, task: label });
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

function appendReflectionNote(reflection) {
  const lines = [];
  if (reflection && reflection.note) {
    lines.push(reflection.note);
  } else {
    lines.push(`方向判断：${reflection && reflection.on_track === false ? "偏离，需要调整" : "正常"}`);
    for (const issue of ((reflection && reflection.issues) || [])) lines.push(`问题：${issue}`);
    for (const check of ((reflection && reflection.verify_actions) || [])) {
      lines.push(`建议检查：${check.tool} ${JSON.stringify(check.arguments || {})}${check.why ? `（${check.why}）` : ""}`);
    }
    if (reflection && reflection.need_replan) lines.push("结论：需要重新规划");
  }
  const el = h("div", { class: "plan-note mb-8 reflection-note" },
    h("div", { class: "plan-head", onclick: (e) => {
      const b = e.currentTarget.parentElement.querySelector(".plan-body");
      b.style.display = b.style.display === "none" ? "" : "none";
    } }, "🔁 反思", h("span", { class: "grow" }), h("span", { class: "muted" }, "点击展开")),
    h("div", { class: "plan-body" }, renderMarkdown(lines.join("\n\n"))));
  appendToChat(el);
  scrollBottom();
}

function appendReportNote(report) {
  const el = h("div", { class: "plan-note mb-8 report-note" },
    h("div", { class: "plan-head" }, "📣 进度汇报"),
    h("div", { class: "plan-body" }, renderMarkdown(report || "")));
  appendToChat(el);
  scrollBottom();
}

/* ------------------------------------------------------------------ */
/* landing (no session): type to start a new conversation              */
/* ------------------------------------------------------------------ */

function renderLanding(viewEl) {
  const agents = store.state.agents;
  const inner = h("div", { class: "landing-inner" },
    h("div", { class: "landing-logo", html: icons.bolt }),
    h("div", { class: "landing-title" }, "今天要做什么？"),
    h("div", { class: "landing-sub" }, agents.length
      ? "描述你的任务，回车即创建新会话并开始执行"
      : "当前工作空间还没有 Agent，先创建一个"),
    composerCard({ landing: true }),
    !agents.length
      ? h("button", {
        class: "btn primary mt-8", onclick: createDefaultAgent,
      }, "创建默认 Agent")
      : null);
  viewEl.append(h("div", { class: "chat-landing" }, inner));
}

async function createDefaultAgent() {
  try {
    await api.post(`/api/workspaces/${store.state.workspaceId}/agents`, {
      name: "assistant",
      description: "通用助手 Agent（基于 ToolCallingAgent）",
      instructions: "你是 PyAgent 工作台中的通用助手，回答要简洁、准确，需要时调用可用工具。",
      enable_file_tools: false,
      enable_shell: false,
      enable_memory: false,
    });
    await store.refreshAgents();
    const viewEl = document.getElementById("view");
    if (viewEl) { clear(viewEl); render(viewEl, store.state.route); }
    toast("已创建默认 Agent，可以开始对话了", "success");
  } catch (e) { toast(String(e.message || e), "error"); }
}

/* ------------------------------------------------------------------ */
/* composer                                                           */
/* ------------------------------------------------------------------ */

function autoSize(ta) {
  ta.style.height = "auto";
  ta.style.height = `${Math.min(ta.scrollHeight, 180)}px`;
}

function composerCard({ landing = false } = {}) {
  const agents = store.state.agents;
  const session = landing
    ? null
    : store.state.sessions.find((s) => s.session_id === currentSessionId);

  const agentSelect = h("select", {
    class: "composer-agent", title: "使用的 Agent",
    onchange: async () => {
      if (landing || !currentSessionId || !agentSelect.value) return;
      try {
        await api.patch(`/api/sessions/${currentSessionId}`, { agent_id: agentSelect.value });
        toast("已切换 Agent（下一轮对话生效）", "success");
        await store.refreshSessions();
      } catch (e) { toast(String(e.message || e), "error"); }
    },
  },
  ...agents.map((a) => h("option", {
    value: a.agent_id,
    selected: (session ? session.agent_id === a.agent_id : false) || undefined,
  }, a.name)),
  !agents.length ? h("option", {}, "（无 Agent）") : "");

  const textarea = h("textarea", {
    class: "composer-input",
    placeholder: landing
      ? "给 Agent 派个任务…"
      : (runActive ? "Agent 正在执行…" : "给 Agent 派任务…（Enter 发送，Shift+Enter 换行）"),
    rows: 1,
    disabled: !landing && (!currentSessionId || runActive) || undefined,
    onkeydown: (e) => {
      if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); submit(textarea, agentSelect, landing); }
    },
    oninput: () => autoSize(textarea),
  });

  const sendBtn = h("button", {
    class: "btn primary icon-only composer-send", title: "发送", html: icons.send,
    disabled: !landing && (!currentSessionId || runActive) || undefined,
    onclick: () => submit(textarea, agentSelect, landing),
  });
  const stopBtn = h("button", {
    class: "btn danger icon-only", title: "停止执行", html: icons.stop,
    style: { display: runActive ? "" : "none" },
    onclick: () => stopRun(),
  });
  const regenBtn = h("button", {
    class: "btn ghost icon-only sm", title: "重新生成上一条回答", html: icons.refresh,
    style: { display: landing || runActive ? "none" : "" },
    onclick: () => regenerate(),
  });

  const card = h("div", { class: "composer-card" },
    h("div", { class: "composer-box" }, textarea),
    h("div", { class: "composer-foot" },
      agentSelect,
      h("span", { class: "grow" }),
      regenBtn,
      stopBtn,
      sendBtn));
  setTimeout(() => autoSize(textarea), 0);
  return card;
}

async function submit(textarea, agentSelect, landing) {
  const text = textarea.value.trim();
  if (!text) return;
  if (landing || !currentSessionId) {
    textarea.disabled = true;
    await createSessionAndSend(text, agentSelect && agentSelect.value ? agentSelect.value : null);
  } else {
    if (runActive) return;
    textarea.value = "";
    autoSize(textarea);
    await sendText(text, true);
  }
}

async function createSessionAndSend(text, agentId) {
  try {
    const session = await api.post(
      `/api/workspaces/${store.state.workspaceId}/sessions`,
      { title: null, agent_id: agentId });
    await store.refreshSessions();
    currentSessionId = session.session_id; // hashchange render keeps this identity
    location.hash = `#/chat/${session.session_id}`;
    // wait until the router has re-rendered AND history fetch has settled,
    // so the optimistic bubble below cannot be wiped by renderMessages
    if (!(await waitForDom(".composer-input"))) throw new Error("会话视图未就绪");
    if (!(await waitForDom("#chat-messages[data-loaded]"))) throw new Error("会话视图未就绪");
    await sendText(text, true);
  } catch (e) {
    toast(String(e.message || e), "error");
    if (document.querySelector(".composer-input")) document.querySelector(".composer-input").disabled = false;
  }
}

function waitForDom(selector, tries = 40) {
  return (async () => {
    for (let i = 0; i < tries; i++) {
      if (document.querySelector(selector)) return true;
      await new Promise((r) => setTimeout(r, 50));
    }
    return false;
  })();
}

function renderComposer() {
  const bar = document.getElementById("composer-bar");
  if (!bar) return;
  clear(bar);
  bar.append(h("div", { class: "composer-wrap" }, composerCard({ landing: false })));
}

async function sendText(text, optimistic) {
  const sessionId = currentSessionId;
  if (!sessionId) return null;
  let optimisticEl = null;
  if (optimistic) {
    const container = document.getElementById("chat-messages");
    if (container) {
      container.querySelector(".chat-hello")?.remove();
      optimisticEl = userBubble(text, Date.now() / 1000);
      container.append(optimisticEl);
      scrollBottom(true);
    }
  }
  let resp;
  try {
    resp = await api.post(`/api/sessions/${sessionId}/chat`, { text });
  } catch (e) {
    toast(String(e.message || e), "error");
    optimisticEl?.remove(); // the run did not start — drop the optimistic bubble
    return null;
  }
  setRunActive(true);
  openStream(); // no-op when already attached; recovers a dropped connection
  return resp;
}

async function regenerate() {
  if (!currentSessionId || runActive) return;
  try {
    await api.post(`/api/sessions/${currentSessionId}/regenerate`, {});
    setRunActive(true);
    openStream();
  } catch (e) { toast(String(e.message || e), "error"); }
}

async function stopRun() {
  if (!currentSessionId) return;
  try {
    const resp = await api.post(`/api/sessions/${currentSessionId}/stop`, {});
    if (!resp.stopped) toast("当前没有正在运行的任务");
    else toast("已请求停止：等待中的审批/提问已关闭，生成与工具将立即中断", "success");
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

async function openStream() {
  if (!currentSessionId || sse || sseConnecting) return;
  sseConnecting = true;
  const sessionId = currentSessionId;
  let since = 0;
  try {
    const state = await api.get(`/api/sessions/${sessionId}/run`);
    since = state.seq || 0; // attach at "now": no stale replay, no missed events
  } catch { since = 0; }
  if (sessionId !== currentSessionId) { sseConnecting = false; return; } // switched meanwhile
  lastSeq = Math.max(lastSeq, since);
  sse = sseConnect({
    url: `/api/sessions/${sessionId}/stream`,
    sinceSeq: since,
    onEvent: handleEvent,
    onError: scheduleReconnect,
  });
  sseConnecting = false;
}

function scheduleReconnect() {
  sse = null;
  if (!currentSessionId) return;
  clearTimeout(reconnectTimer);
  reconnectTimer = setTimeout(() => { openStream().catch(() => {}); }, 2000);
}

async function attachIfRunning() {
  if (!currentSessionId) return;
  try {
    const state = await api.get(`/api/sessions/${currentSessionId}/run`);
    if (state.active) setRunActive(true);
    else closeBubble(); // stale streaming row (crashed run): paint it statically
  } catch { /* server unavailable */ }
}

function closeStream() {
  if (sse) { sse.close(); sse = null; }
  liveCards = new Map();
}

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
      openLiveBubble(data.message_seq || null);
      break;
    case "message_delta":
      appendLiveText(data.text || "");
      break;
    case "message_completed":
      finalizeAssistant(data.message_seq, data.content);
      break;
    case "tool_started":
      // task = ephemeral subagent delegation — render with the 委派 style so
      // it reads as an agent invocation, not a plain tool call. ``owner`` = a
      // call made INSIDE a delegation by the worker/sub-agent: nested card.
      liveCards.set(data.call_id, appendToolCard(
        data.call_id, data.tool_name, data.arguments, data.handoff || data.tool_name === "task", data.owner || null));
      break;
    case "agent_handoff":
      liveCards.set(data.call_id, appendToolCard(
        data.call_id, data.display_name || data.tool_name, data.arguments, true));
      break;
    case "tool_completed":
    case "agent_handoff_completed": {
      const card = liveCards.get(data.call_id);
      if (card) card.setCompleted({
        duration: data.duration_ms, result: data.result_preview,
        traceRunId: data.delegation_run_id || null,
        onViewTrace: (runId) => openDelegationTrace(runId, data.display_name || data.tool_name),
      });
      if ((data.tool_name || "").startsWith("todo_")) refreshTodosPanel();
      break;
    }
    case "tool_failed": {
      const card = liveCards.get(data.call_id);
      if (card) card.setFailed({ error: data.error, resultStatus: data.status });
      break;
    }
    case "planning_step":
      appendPlanNote(data.plan || "");
      break;
    case "reflection":
      appendReflectionNote(data.reflection || {});
      break;
    case "progress_report":
      appendReportNote(data.report || "");
      break;
    // --- M10 human-in-the-loop: approvals + ask_user -------------------
    case "approval_required":
      appendInteractionCard(approvalCard(currentSessionId, { ...data, args: data.arguments }));
      break;
    case "approval_resolved": {
      const approval = interactionCards.get(data.request_id);
      if (approval) approval.setResolved(data.approved, data.timed_out);
      break;
    }
    case "ask_user":
      appendInteractionCard(askUserCard(currentSessionId, data));
      break;
    case "ask_user_answered": {
      const ask = interactionCards.get(data.request_id);
      if (ask) ask.setAnswered(data.answer || "", data.timed_out);
      break;
    }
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
      refreshTodosPanel();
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

function finalizeAssistant(messageSeq, content) {
  closeBubble();
  const container = document.getElementById("chat-messages");
  if (!container) return;
  const target = messageSeq !== null && messageSeq !== undefined
    ? container.querySelector(`[data-seq="${messageSeq}"] .msg-content`)
    : null;
  if (target) {
    target.replaceChildren(renderMarkdown(content || ""));
  } else if ((content || "").trim()) {
    // no matching row rendered (e.g. stream attached after completion): append
    container.append(assistantBubble(content, Date.now() / 1000));
  }
  scrollBottom();
}

function appendStatusLine(text, cls) {
  appendToChat(h("div", { class: `small ${cls} mb-8 status-line`, style: { opacity: 0.85 } }, text));
  scrollBottom();
}

/* ---------------- M10: interaction cards + recovery ---------------- */

function appendInteractionCard(card) {
  if (interactionCards.has(card.el.dataset.requestId)) return; // duplicate delivery
  interactionCards.set(card.el.dataset.requestId, card);
  appendToChat(card.el);
  scrollBottom();
}

/** Reconnect / late-attach recovery: pending cards live only server-side
 * (their events published once), so poll them instead of relying on replay. */
async function recoverPendingInteractions() {
  if (!currentSessionId) return;
  let pending = [];
  try {
    pending = await api.get(`/api/sessions/${currentSessionId}/pending`);
  } catch { return; }
  for (const req of pending || []) {
    if (interactionCards.has(req.request_id)) continue;
    if (req.kind === "approval") {
      appendInteractionCard(approvalCard(currentSessionId, req));
    } else {
      appendInteractionCard(askUserCard(currentSessionId, req));
    }
  }
}

/* ---------------- M10: session task list panel ---------------- */

const TODO_MARKS = { pending: "[ ]", in_progress: "[~]", completed: "[x]" };

async function refreshTodosPanel() {
  const host = document.getElementById("ctx-todos");
  if (!host || !currentSessionId) return;
  let data = null;
  try {
    data = await api.get(`/api/sessions/${currentSessionId}/todos`);
  } catch { return; }
  clear(host);
  const items = data.items || [];
  const done = items.filter((t) => t.status === "completed").length;
  host.append(h("div", { class: "ctx-title" }, `任务清单（${done}/${items.length}）`));
  if (!items.length) {
    host.append(h("div", { class: "ctx-card muted small" }, "Agent 尚未创建任务清单（todo_write）。"));
    return;
  }
  const card = h("div", { class: "ctx-card" });
  for (const item of items) {
    const mark = TODO_MARKS[item.status] || "[ ]";
    card.append(h("div", {
      class: `row todo-row${item.status === "completed" ? " done" : ""}`,
      style: { padding: "3px 0", fontSize: "12.5px", gap: "6px" },
      title: item.status,
    },
    h("span", { class: `mono${item.status === "in_progress" ? " accent-text" : " muted"}` }, mark),
    h("span", { class: "grow" }, item.content)));
  }
  host.append(card);
}

function appendToChat(el) {
  const container = document.getElementById("chat-messages");
  if (!container) return;
  container.appendChild(el);
}

let scrollPinned = true;
function wireScrollPinning() {
  const scroller = document.getElementById("chat-scroll");
  if (!scroller) return;
  scroller.onscroll = () => {
    scrollPinned = scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < 90;
  };
}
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
      : h("div", { class: "ctx-card muted" }, "输入消息即可开启新会话")));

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
          agent.enable_python ? h("span", { class: "badge teal" }, "Python") : null,
          agent.enable_web ? h("span", { class: "badge teal" }, "Web") : null,
          agent.enable_tasks ? h("span", { class: "badge teal" }, "任务清单") : null,
          agent.enable_memory ? h("span", { class: "badge purple" }, "记忆") : null,
          agent.enable_subagents !== false ? h("span", { class: "badge purple" }, "子agent") : null,
          (agent.tool_names || []).length ? h("span", { class: "badge" }, `${agent.tool_names.length} 插件工具`) : null))
      : h("div", { class: "ctx-card muted" }, "未绑定 Agent")));

  panelEl.append(h("div", { id: "ctx-run", class: "ctx-section" }));
  renderContextPanelLive();

  panelEl.append(h("div", { id: "ctx-todos", class: "ctx-section" }));
  refreshTodosPanel();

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

function kv(k, v) {
  return h("div", { class: "ctx-kv" }, h("span", { class: "k" }, k), h("span", { class: "v" }, String(v)));
}

/* ---------------- session helpers used by the sidebar ---------------- */

export function newSession() {
  const agents = store.state.agents;
  const titleInput = h("input", { class: "input", placeholder: "留空自动命名" });
  const agentSelect = agents.length
    ? h("select", { class: "select" },
      ...agents.map((a, i) => h("option", {
        value: a.agent_id, selected: i === 0 || undefined,
      }, `${a.name}${a.description ? ` — ${truncate(a.description, 40)}` : ""}`)))
    : h("div", { class: "muted small" }, "当前工作空间还没有 Agent，先到 Agents 页创建。");
  const m = modal({
    title: "新建会话",
    body: h("div", {},
      h("div", { class: "field" }, h("label", {}, "会话标题（可选）"), titleInput),
      h("div", { class: "field" }, h("label", {}, "选择 Agent"), agentSelect),
      h("div", { class: "hint" }, "提示：在 Chat 页直接输入消息也会自动创建会话。")),
    footer: [
      h("button", { class: "btn", onclick: () => m.close() }, "取消"),
      h("button", {
        class: "btn primary", onclick: async () => {
          try {
            const session = await api.post(
              `/api/workspaces/${store.state.workspaceId}/sessions`,
              {
                title: titleInput.value || null,
                agent_id: agentSelect && agentSelect.value ? agentSelect.value : null,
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
