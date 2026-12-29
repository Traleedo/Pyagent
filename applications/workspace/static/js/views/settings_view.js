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
  wrap.append(section("模型接入（运行时可配置，保存后立即生效，无需重启）",
    modelCard(model)));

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

/* ---------------- model provider card (runtime-editable) ---------------- */

function modelCard(model) {
  const apiBase = h("input", {
    class: "input", value: model.api_base || "",
    placeholder: `留空用环境默认（${model.env_api_base || "https://api.deepseek.com"}）`,
  });
  const modelId = h("input", {
    class: "input", value: model.model_id || "",
    placeholder: `留空用环境默认（${model.env_model_id || "deepseek-chat"}）`,
  });
  const apiKey = h("input", {
    class: "input", type: "password", autocomplete: "new-password",
    placeholder: model.api_key_masked
      ? `已配置（${model.api_key_masked}）— 输入新值可更换，留空保持不变`
      : "sk-...",
  });

  const sourceBadge = () => model.source === "saved"
    ? h("span", { class: "badge success" }, "已保存配置（优先于环境变量）")
    : h("span", { class: "badge" }, "环境变量");
  const statusLine = h("div", { class: "row mt-8" },
    sourceBadge(),
    h("span", { class: "grow" }),
    model.api_key_set
      ? h("span", { class: "success-text small" }, `Key: ${model.api_key_masked}`)
      : h("span", { class: "danger-text small" }, "Key 未设置（Chat 不可用）"));
  const testResult = h("div", { class: "small mt-8", style: { display: "none" } });

  const refreshHeader = async () => {
    await store.refreshHealth();
    const fresh = (await api.get("/api/settings")).model;
    apiBase.placeholder = `留空用环境默认（${fresh.env_api_base}）`;
    modelId.placeholder = `留空用环境默认（${fresh.env_model_id}）`;
    apiKey.placeholder = fresh.api_key_masked
      ? `已配置（${fresh.api_key_masked}）— 输入新值可更换，留空保持不变`
      : "sk-...";
    statusLine.replaceChildren(
      fresh.source === "saved"
        ? h("span", { class: "badge success" }, "已保存配置（优先于环境变量）")
        : h("span", { class: "badge" }, "环境变量"),
      h("span", { class: "grow" }),
      fresh.api_key_set
        ? h("span", { class: "success-text small" }, `Key: ${fresh.api_key_masked}`)
        : h("span", { class: "danger-text small" }, "Key 未设置（Chat 不可用）"));
  };

  const collect = () => ({
    api_base: apiBase.value.trim(),
    model_id: modelId.value.trim(),
    api_key: apiKey.value, // empty string = keep saved; never echoed back
  });

  return card(
    h("div", { class: "field" }, h("label", {}, "API Base（OpenAI 兼容地址）"), apiBase),
    h("div", { class: "field" }, h("label", {}, "Model ID"), modelId),
    h("div", { class: "field" },
      h("label", {}, "API Key"),
      apiKey,
      h("div", { class: "hint" }, "仅保存在本机元数据库，永不明文下发到浏览器；留空保持已存值。")),
    h("div", { class: "row wrap" },
      h("button", {
        class: "btn primary sm",
        onclick: async () => {
          try {
            const payload = collect();
            if (!payload.api_key) delete payload.api_key; // empty → keep saved
            await api.put("/api/settings/model", payload);
            apiKey.value = "";
            await refreshHeader();
            toast("已保存，后续运行立即使用新配置", "success");
          } catch (e) { toast(String(e.message || e), "error"); }
        },
      }, "保存"),
      h("button", {
        class: "btn sm",
        onclick: async () => {
          testResult.style.display = "";
          testResult.className = "small mt-8 muted";
          testResult.textContent = "测试中…";
          try {
            const payload = collect();
            if (!payload.api_key) delete payload.api_key;
            const result = await api.post("/api/settings/model/test", payload);
            if (result.ok) {
              testResult.className = "small mt-8 success-text";
              testResult.textContent =
                `✅ 连接成功（${result.model_id} @ ${result.api_base}）` +
                (result.sample_models && result.sample_models.length
                  ? ` · 可用模型示例：${result.sample_models.join(", ")}` : "");
            } else {
              testResult.className = "small mt-8 danger-text";
              testResult.textContent = `❌ 连接失败：${result.error}`;
            }
          } catch (e) {
            testResult.className = "small mt-8 danger-text";
            testResult.textContent = `❌ 测试请求失败：${e.message || e}`;
          }
        },
      }, "测试连接"),
      model.has_override
        ? h("button", {
          class: "btn ghost sm",
          title: "删除已保存配置，回退到环境变量",
          onclick: async () => {
            try {
              await api.put("/api/settings/model", { reset: true });
              apiBase.value = ""; modelId.value = ""; apiKey.value = "";
              await refreshHeader();
              toast("已恢复环境变量默认", "success");
            } catch (e) { toast(String(e.message || e), "error"); }
          },
        }, "恢复环境变量默认") : null),
    statusLine,
    testResult,
  );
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
