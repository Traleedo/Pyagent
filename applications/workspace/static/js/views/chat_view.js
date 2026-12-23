/* Chat view — session-based Agent conversation.
 *
 * Phase 2: layout + session management + history loading (real REST).
 * Phase 3: composer wires the real runtime stream (SSE), tool-call cards,
 *          stop/regenerate. The composer is visibly disabled until then. */

import { api } from "../api.js";
import { icons } from "../icons.js";
import { store } from "../store.js";
import { clear, fmtTime, h, modal, toast, truncate } from "../ui.js";

export const id = "chat";
export const title = "Chat";
export const desc = "Agent 对话";

let currentSessionId = null;
let messagesCache = [];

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
        : h("div", { class: "muted small" }, "当前工作空间还没有 Agent，将在设置中创建。")));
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
          if (currentSessionId === session.session_id) renderMessages();
        },
      }, "保存"),
    ],
  });
}

/* ------------------------------------------------------------------ */
/* main render                                                        */
/* ------------------------------------------------------------------ */

export function render(viewEl, ctx) {
  currentSessionId = ctx.params[0] || null;
  messagesCache = [];

  // The view container doubles as a flex column: messages scroll, composer stays pinned.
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

  try {
    messagesCache = await api.get(`/api/sessions/${currentSessionId}/messages`);
  } catch (e) {
    container.append(h("div", { class: "empty" }, String(e.message || e)));
    renderComposer();
    return;
  }

  if (!messagesCache.length) {
    container.append(h("div", { class: "empty", style: { padding: "120px 20px" } },
      h("div", { class: "title" }, "新会话"),
      h("div", {}, "发送第一条消息，Agent 将基于真实 Runtime 开始工作。")));
  }
  for (const msg of messagesCache) container.append(messageBubble(msg));
  renderComposer();
  scrollBottom();
}

function messageBubble(msg) {
  const isUser = msg.role === "user";
  const bubble = h("div", {
    style: {
      display: "flex",
      justifyContent: isUser ? "flex-end" : "flex-start",
      marginBottom: "14px",
    },
  },
  h("div", {
    style: {
      maxWidth: "78%",
      background: isUser ? "var(--bubble-user)" : "var(--bubble-agent)",
      border: "1px solid var(--border-0)",
      borderRadius: "var(--radius-m)",
      padding: "10px 14px",
      whiteSpace: "pre-wrap",
      wordBreak: "break-word",
      lineHeight: "1.6",
    },
  },
  h("div", { class: "muted small mb-8" },
    isUser ? "You" : "Agent", " · ", fmtTime(msg.created_at),
    msg.status && msg.status !== "done" ? ` · ${msg.status}` : ""),
  h("div", {}, msg.content || (msg.status === "streaming" ? "…" : "")),
  msg.error_text ? h("div", { class: "danger-text small mt-8" }, msg.error_text) : null));
  return bubble;
}

/* ---------------- composer ---------------- */

function renderComposer() {
  const bar = document.getElementById("composer-bar");
  if (!bar) return;
  clear(bar);
  const disabled = !currentSessionId;

  const textarea = h("textarea", {
    class: "textarea",
    placeholder: disabled ? "先选择或新建会话" : "给 Agent 派任务…（Enter 发送，Shift+Enter 换行）",
    rows: 3,
    disabled: disabled || undefined,
    onkeydown: (e) => {
      if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); }
    },
  });
  bar.style.cssText =
    "flex:none;border-top:1px solid var(--border-0);background:var(--bg-1);padding:12px 20px;";
  bar.append(h("div", { style: { maxWidth: "860px", margin: "0 auto" }, class: "row" },
    h("div", { class: "grow" }, textarea),
    h("button", {
      class: "btn primary",
      disabled: disabled || undefined,
      title: "发送",
      html: icons.send,
      onclick: () => send(),
    })));
}

async function send() {
  /* Phase 3 wires this to the chat service stream. Kept as an explicit,
     honest stub — no fake streaming on the frontend. */
  toast("Chat Runtime 将在 Phase 3 接入：真实流式 + 工具调用可视化", "success");
}

function scrollBottom() {
  const scroller = document.getElementById("chat-scroll");
  if (scroller) scroller.scrollTop = scroller.scrollHeight;
}

/* ------------------------------------------------------------------ */
/* context panel                                                      */
/* ------------------------------------------------------------------ */

export function renderContext(panelEl, ctx) {
  const session = currentSessionId
    ? store.state.sessions.find((s) => s.session_id === currentSessionId) : null;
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
        agent.description ? h("div", { class: "muted small mt-8" }, agent.description) : null)
      : h("div", { class: "ctx-card muted" }, "未绑定 Agent")));

  const health = store.state.health;
  if (health) {
    panelEl.append(h("div", { class: "ctx-section" },
      h("div", { class: "ctx-title" }, "Runtime"),
      h("div", { class: "ctx-card" },
        kv("模型", health.model ? health.model.model_id : "-"),
        kv("API", health.model && health.model.api_key_set ? "已配置" : "缺少 PYAGENT_API_KEY"),
        kv("版本", health.version))));
  }
}

function kv(k, v) {
  return h("div", { class: "ctx-kv" }, h("span", { class: "k" }, k), h("span", { class: "v" }, String(v)));
}
