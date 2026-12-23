/* Settings view — model environment, server info, workspace settings. */

import { api } from "../api.js";
import { icons } from "../icons.js";
import { store } from "../store.js";
import { clear, h, toast } from "../ui.js";

export const id = "settings";
export const title = "Settings";
export const desc = "模型环境与工作空间设置";

export function render(viewEl) {
  const wrap = h("div", { class: "page-pad", style: { maxWidth: "820px" } });
  viewEl.append(wrap);
  refresh(wrap);
}

async function refresh(wrap) {
  clear(wrap);
  let settings;
  try {
    settings = await api.get("/api/settings");
  } catch (e) {
    wrap.append(h("div", { class: "empty" }, String(e.message || e)));
    return;
  }

  const model = settings.model || {};
  wrap.append(section("模型环境（环境变量驱动，与 coding-agent CLI 约定一致）",
    card(
      kv("PYAGENT_API_KEY", model.api_key_set ? "✅ 已配置" : "❌ 未设置（Chat 不可用）",
        model.api_key_set ? "success-text" : "danger-text"),
      kv("PYAGENT_API_BASE", model.api_base),
      kv("PYAGENT_MODEL_ID", model.model_id),
      h("div", { class: "muted small mt-8" },
        "设置方式：启动前 set PYAGENT_API_KEY=sk-...（DeepSeek 默认；可用 API_BASE/MODEL_ID 覆盖）"))));

  wrap.append(section("服务",
    card(
      kv("监听", `${settings.server.host}:${settings.server.port}`),
      kv("元数据目录", settings.home),
      kv("前端", "原生 ES Modules（零构建）"))));

  // M9 runtime metrics (live counters from the workspace MetricsRegistry)
  const metricsPre = h("pre", {
    class: "mono small",
    style: {
      background: "var(--bg-0)", border: "1px solid var(--border-0)",
      borderRadius: "8px", padding: "12px", maxHeight: "300px",
      overflow: "auto", whiteSpace: "pre-wrap", margin: 0,
    },
  }, "加载中…");
  wrap.append(section(
    h("span", {},
      "Runtime 指标 ",
      h("button", {
        class: "btn ghost sm", html: icons.refresh, title: "刷新",
        onclick: () => loadMetrics(metricsPre),
      })),
    card(metricsPre)));
  loadMetrics(metricsPre);

  const ws = store.currentWorkspace();
  if (ws) {
    const nameInput = h("input", { class: "input", value: ws.name });
    wrap.append(section("当前工作空间",
      card(
        h("div", { class: "field" }, h("label", {}, "名称"), nameInput),
        kv("根目录", ws.root_path),
        kv("创建于", new Date(ws.created_at * 1000).toLocaleString()),
        h("div", { class: "row mt-8", style: { justifyContent: "flex-end" } },
          h("button", {
            class: "btn primary sm", onclick: async () => {
              try {
                await api.patch(`/api/workspaces/${ws.workspace_id}`, { name: nameInput.value });
                await store.refreshWorkspaces(ws.workspace_id);
                toast("已保存", "success");
              } catch (e) { toast(String(e.message || e), "error"); }
            },
          }, "保存")))));
  }
}

async function loadMetrics(pre) {
  try {
    const data = await api.get("/api/metrics");
    pre.textContent = data.text || "（暂无数据：与 Agent 完成一次对话后此处出现步数/Token/工具计数）";
  } catch (e) {
    pre.textContent = `加载失败：${e.message || e}`;
  }
}

function section(titleText, ...children) {
  return h("div", { class: "mb-16" },
    h("div", { class: "ctx-title" }, titleText), ...children);
}

function card(...children) {
  return h("div", { class: "card" }, ...children);
}

function kv(k, v, cls = "") {
  return h("div", { class: "ctx-kv" },
    h("span", { class: "k" }, k),
    h("span", { class: `v ${cls}` }, String(v)));
}

export function renderContext(panelEl) {
  panelEl.append(h("div", { class: "ctx-section" },
    h("div", { class: "ctx-title" }, "说明"),
    h("div", { class: "ctx-card small muted", style: { lineHeight: "1.8" } },
      "模型密钥只从环境变量读取，永不下发到浏览器；",
      h("br"), "工作台元数据独立于 pyagent 框架的 checkpoint 存储。")));
}
