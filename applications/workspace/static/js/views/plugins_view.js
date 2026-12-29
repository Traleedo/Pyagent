/* Plugins view — plugin management + tool catalog + execution logs.
 * Everything renders from the real plugin service (builtin tools + MCP). */

import { api } from "../api.js";
import { icons } from "../icons.js";
import { store } from "../store.js";
import { clear, fmtDuration, fmtTime, h, modal, toast, truncate } from "../ui.js";

export const id = "plugins";
export const title = "Plugins";
export const desc = "工具插件：为 Agent Runtime 提供真实可调用的工具";

let plugins = [];
let tools = [];
let logs = [];

export function topbarExtras() {
  return h("button", { class: "btn primary", onclick: addMcpModal },
    h("span", { html: icons.plus }), "添加 MCP 服务器");
}

export function render(viewEl) {
  const wrap = h("div", { class: "page-pad", id: "plugins-wrap" });
  viewEl.append(wrap);
  refresh(wrap);
}

async function refresh(wrap) {
  clear(wrap);
  try {
    [plugins, tools, logs] = await Promise.all([
      api.get(`/api/workspaces/${store.state.workspaceId}/plugins`),
      api.get(`/api/workspaces/${store.state.workspaceId}/tools`),
      api.get(`/api/workspaces/${store.state.workspaceId}/tool-logs?limit=30`),
    ]);
  } catch (e) {
    wrap.append(h("div", { class: "empty" }, String(e.message || e)));
    return;
  }
  // data arrived after the context panel rendered — refresh it with real counts
  const panel = document.getElementById("context-panel");
  if (panel) { clear(panel); renderContext(panel, store.state.route); }

  wrap.append(section("插件", h("div", { class: "card-grid" }, ...plugins.map(pluginCard))));
  wrap.append(section(
    `工具目录（${tools.length}）`,
    h("div", { class: "card", style: { padding: "0", overflow: "hidden" } }, toolsTable(tools))));
  wrap.append(section("最近执行日志", logsTable(logs)));
}

function section(titleText, ...children) {
  return h("div", { class: "mb-16" },
    h("div", { class: "ctx-title" }, titleText), ...children);
}

/* ---------------- plugin cards ---------------- */

const KIND_BADGE = { builtin: ["badge teal", "内置"], mcp: ["badge purple", "MCP"] };
const STATUS_BADGE = {
  connected: ["success", "已连接"], connecting: ["accent", "连接中"],
  disconnected: ["", "未连接"], error: ["danger", "错误"],
};

function pluginCard(plugin) {
  const [kindCls, kindLabel] = KIND_BADGE[plugin.kind] || ["", plugin.kind];
  const isMcp = plugin.kind === "mcp";
  // builtin plugins have no connection lifecycle — their availability IS the
  // enabled flag. Showing the MCP-style "未连接" here read as "tools broken".
  const [stCls, stLabel] = isMcp
    ? (STATUS_BADGE[plugin.status] || ["", plugin.status])
    : (plugin.enabled ? ["success", "已启用"] : ["", "已停用"]);

  const card = h("div", { class: "card", "data-plugin-id": plugin.plugin_id },
    h("div", { class: "card-title" },
      h("span", { html: icons.plugins }),
      h("span", {}, plugin.name),
      h("span", { class: kindCls }, kindLabel),
      isMcp ? h("span", { class: "badge", title: "传输方式" },
        (plugin.config?.transport || "stdio") === "sdk" ? "SDK" : "stdio") : null,
      h("span", { class: "grow" }),
      h("span", { class: `badge ${stCls}` }, stLabel)),
    h("div", { class: "card-desc" }, plugin.description || "（无描述）"),
    plugin.error_text ? h("div", { class: "danger-text small mt-8" }, truncate(plugin.error_text, 120)) : null,
    h("div", { class: "card-meta" },
      h("span", {}, `${plugin.tool_count ?? 0} 个工具`),
      h("span", {}, `更新 ${fmtTime(plugin.updated_at)}`)),
    h("div", { class: "row mt-8", style: { justifyContent: "flex-end" } },
      h("button", {
        class: "btn sm",
        onclick: () => toggleEnabled(plugin),
      }, plugin.enabled ? "停用" : "启用"),
      isMcp && plugin.status !== "connected"
        ? h("button", { class: "btn sm primary", onclick: () => connect(plugin) }, "连接")
        : null,
      isMcp && plugin.status === "connected"
        ? h("button", { class: "btn sm", onclick: () => disconnect(plugin) }, "断开")
        : null,
      isMcp ? h("button", {
        class: "btn ghost icon-only sm", title: "编辑配置", html: icons.edit,
        onclick: () => editMcpModal(plugin),
      }) : null,
      isMcp ? h("button", {
        class: "btn ghost icon-only sm", title: "删除", html: icons.trash,
        onclick: () => removePlugin(plugin),
      }) : null));
  return card;
}

async function toggleEnabled(plugin) {
  try {
    await api.patch(`/api/plugins/${plugin.plugin_id}`, { enabled: !plugin.enabled });
    await refresh(document.getElementById("plugins-wrap"));
    toast(plugin.enabled ? "已停用" : "已启用", "success");
  } catch (e) { toast(String(e.message || e), "error"); }
}

async function connect(plugin) {
  try {
    await api.post(`/api/plugins/${plugin.plugin_id}/connect`);
    await refresh(document.getElementById("plugins-wrap"));
    toast("已连接", "success");
  } catch (e) {
    await refresh(document.getElementById("plugins-wrap"));
    toast(String(e.message || e), "error");
  }
}

async function disconnect(plugin) {
  try {
    await api.post(`/api/plugins/${plugin.plugin_id}/disconnect`);
    await refresh(document.getElementById("plugins-wrap"));
    toast("已断开", "success");
  } catch (e) { toast(String(e.message || e), "error"); }
}

async function removePlugin(plugin) {
  if (!confirm(`删除插件「${plugin.name}」？（连接将关闭，工具从注册表移除）`)) return;
  try {
    await api.delete(`/api/plugins/${plugin.plugin_id}`);
    await refresh(document.getElementById("plugins-wrap"));
    toast("已删除", "success");
  } catch (e) { toast(String(e.message || e), "error"); }
}

/* ---------------- MCP add/edit modal ---------------- */

function mcpForm(plugin) {
  const cfg = (plugin && plugin.config) || {};
  const name = h("input", { class: "input", value: plugin ? plugin.name : "", placeholder: "如：filesystem" });
  const desc = h("input", { class: "input", value: plugin ? plugin.description : "", placeholder: "这个 MCP 服务器提供什么能力" });
  const transport = h("select", { class: "select" },
    h("option", { value: "stdio", selected: (cfg.transport || "stdio") === "stdio" || undefined }, "stdio（零依赖内置）"),
    h("option", { value: "sdk", selected: cfg.transport === "sdk" || undefined }, "SDK（官方 mcp 包）"));
  const command = h("input", { class: "input", value: cfg.command || "", placeholder: "如：npx 或 python" });
  const args = h("input", { class: "input", value: (cfg.args || []).join(" "), placeholder: "空格分隔，如：-y @modelcontextprotocol/server-filesystem D:\\path" });
  const env = h("input", { class: "input", value: Object.entries(cfg.env || {}).map(([k, v]) => `${k}=${v}`).join(" "), placeholder: "KEY=VALUE 空格分隔（可选）" });
  return { name, desc, transport, command, args, env };
}

function transportConfig(f) {
  return {
    transport: f.transport.value,
    command: f.command.value.trim(),
    args: f.args.value.trim() ? f.args.value.trim().split(/\s+/) : [],
    env: parseEnv(f.env.value),
  };
}

function addMcpModal() {
  const f = mcpForm(null);
  const m = modal({
    title: "添加 MCP 服务器",
    body: h("div", {},
      field("名称 *", f.name),
      field("描述", f.desc),
      field("传输方式", f.transport, "SDK 需已安装官方 mcp 包（pip install mcp）；两种传输走同一契约"),
      field("启动命令 *", f.command, "stdio JSON-RPC；工具将以「名称_工具名」注册"),
      field("参数", f.args),
      field("环境变量", f.env)),
    footer: [
      h("button", { class: "btn", onclick: () => m.close() }, "取消"),
      h("button", {
        class: "btn primary", onclick: async () => {
          try {
            const row = await api.post(`/api/workspaces/${store.state.workspaceId}/plugins`, {
              kind: "mcp", name: f.name.value.trim(), description: f.desc.value,
              config: transportConfig(f),
            });
            m.close();
            await refresh(document.getElementById("plugins-wrap"));
            toast("已创建，点击「连接」发现工具", "success");
          } catch (e) { toast(String(e.message || e), "error"); }
        },
      }, "创建"),
    ],
  });
}

function editMcpModal(plugin) {
  const f = mcpForm(plugin);
  const m = modal({
    title: `编辑 MCP：${plugin.name}`,
    body: h("div", {},
      field("名称", f.name),
      field("描述", f.desc),
      field("传输方式", f.transport, "SDK 需已安装官方 mcp 包（pip install mcp）"),
      field("启动命令", f.command),
      field("参数", f.args),
      field("环境变量", f.env),
      plugin.status === "connected"
        ? h("div", { class: "muted small" }, "修改配置后需重新连接生效。") : null),
    footer: [
      h("button", { class: "btn", onclick: () => m.close() }, "取消"),
      h("button", {
        class: "btn primary", onclick: async () => {
          try {
            await api.patch(`/api/plugins/${plugin.plugin_id}`, {
              name: f.name.value.trim(), description: f.desc.value,
              config: transportConfig(f),
            });
            m.close();
            await refresh(document.getElementById("plugins-wrap"));
            toast("已保存", "success");
          } catch (e) { toast(String(e.message || e), "error"); }
        },
      }, "保存"),
    ],
  });
}

function field(label, input, hint) {
  return h("div", { class: "field" }, h("label", {}, label), input,
    hint ? h("div", { class: "hint" }, hint) : null);
}

function parseEnv(text) {
  const env = {};
  for (const part of (text || "").split(/\s+/)) {
    if (!part || !part.includes("=")) continue;
    const idx = part.indexOf("=");
    env[part.slice(0, idx)] = part.slice(idx + 1);
  }
  return env;
}

/* ---------------- tools catalog ---------------- */

function toolsTable(tools) {
  const table = h("table", { class: "md-table", style: { width: "100%", margin: 0 } });
  table.appendChild(h("tr", {},
    h("th", {}, "工具"), h("th", {}, "描述"), h("th", {}, "来源"),
    h("th", {}, "状态"), h("th", {}, "参数 Schema")));
  for (const tool of tools) {
    table.appendChild(h("tr", {},
      h("td", {}, h("span", { class: "mono small" }, tool.name)),
      h("td", { class: "small muted" }, truncate(tool.description, 60)),
      h("td", {}, h("span", { class: `badge ${tool.kind === "mcp" ? "purple" : "teal"}` }, tool.plugin || "-")),
      h("td", {}, tool.enabled
        ? h("span", { class: "badge success" }, "可用")
        : h("span", { class: "badge" }, "停用")),
      h("td", {}, h("button", {
        class: "btn ghost sm", onclick: () => schemaModal(tool),
      }, "查看"))));
  }
  return table;
}

function schemaModal(tool) {
  const inputs = tool.inputs || {};
  const rows = Object.entries(inputs).map(([name, spec]) => h("div", { class: "ctx-kv" },
    h("span", { class: "k mono" }, name),
    h("span", { class: "v small" },
      `${spec.type || "any"}${spec.optional || spec.nullable ? "（可选）" : ""} — ${spec.description || ""}`)));
  const m = modal({
    title: `工具：${tool.name}`,
    body: h("div", {},
      h("div", { class: "ctx-card mb-8" },
        h("div", { class: "row" },
          h("span", { class: "badge accent" }, tool.plugin || "-"),
          h("span", { class: "badge" }, `返回类型: ${tool.output_type}`)),
        h("div", { class: "muted small mt-8" }, tool.description)),
      h("div", { class: "ctx-title mt-16" }, "参数"),
      rows.length ? h("div", { class: "ctx-card" }, ...rows)
        : h("div", { class: "muted small" }, "无参数"),
      h("div", { class: "hint mt-16" },
        "调用路径：模型请求 → ToolDispatcher（参数校验 → 权限 → 超时执行）→ 归一化结果")),
    footer: [h("button", { class: "btn", onclick: () => m.close() }, "关闭")],
  });
}

/* ---------------- execution logs ---------------- */

function logsTable(logs) {
  if (!logs.length) {
    return h("div", { class: "empty" }, "暂无工具执行记录（在 Chat 中触发一次工具调用后即可看到）");
  }
  const table = h("table", { class: "md-table", style: { width: "100%" } });
  table.appendChild(h("tr", {},
    h("th", {}, "时间"), h("th", {}, "工具"), h("th", {}, "状态"),
    h("th", {}, "耗时"), h("th", {}, "参数"), h("th", {}, "错误")));
  const dot = (s) => `<span class="status-dot ${s === "success" ? "success" : s === "denied" ? "denied" : s === "timeout" ? "cancelled" : "failed"}"></span>`;
  for (const log of logs) {
    table.appendChild(h("tr", {},
      h("td", { class: "small muted" }, fmtTime(log.created_at)),
      h("td", {}, h("span", { class: "mono small" }, log.tool_name)),
      h("td", { class: "small", html: `${dot(log.status)} ${log.status}` }),
      h("td", { class: "small mono" }, fmtDuration(log.duration_ms)),
      h("td", { class: "small muted mono" }, truncate(JSON.stringify(log.arguments), 60)),
      h("td", { class: "small danger-text" }, truncate(log.error_text || "", 50))));
  }
  return table;
}

export function renderContext(panelEl) {
  panelEl.append(h("div", { class: "ctx-section" },
    h("div", { class: "ctx-title" }, "插件 → Runtime"),
    h("div", { class: "ctx-card small", style: { lineHeight: "1.8" } },
      "插件提供 Tool → 进入工作空间 master registry →",
      h("br"), "Agent 按名称绑定（Agents 页或勾选能力）→",
      h("br"), "调用统一经 ToolDispatcher（校验/权限/超时）。",
      h("div", { class: "muted mt-8" },
        "运行中的会话在插件变化时热注册新工具（下一轮对话即可用）。"))));
  panelEl.append(h("div", { class: "ctx-section" },
    h("div", { class: "ctx-title" }, "统计"),
    h("div", { class: "ctx-card" },
      kv("插件", `${plugins.length} 个`),
      kv("工具", `${tools.length} 个`),
      kv("日志", `${logs.length} 条`))));
}

function kv(k, v) {
  return h("div", { class: "ctx-kv" }, h("span", { class: "k" }, k), h("span", { class: "v" }, String(v)));
}
