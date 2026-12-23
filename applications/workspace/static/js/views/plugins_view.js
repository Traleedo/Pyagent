/* Plugins view — tool plugin management.
 * Phase 4 delivers: builtin tool groups + MCP servers, master registry,
 * dynamic registration, permission control, execution logs. The page keeps
 * an honest placeholder until then. */

import { icons } from "../icons.js";
import { h, toast } from "../ui.js";

export const id = "plugins";
export const title = "Plugins";
export const desc = "工具插件（Phase 4 接入 ToolRegistry 与 MCP）";

export function topbarExtras() {
  return h("button", {
    class: "btn primary",
    onclick: () => toast("插件安装在 Phase 4 交付：builtin 工具组 + MCP 服务器 → master ToolRegistry"),
  }, h("span", { html: icons.plus }), "安装插件");
}

export function render(viewEl) {
  viewEl.append(h("div", { class: "page-pad" },
    h("div", { class: "empty" },
      h("span", { class: "icon", html: icons.plugins }),
      h("div", { class: "title" }, "插件系统在 Phase 4 接入"),
      h("div", { style: { maxWidth: "520px", lineHeight: "1.8" } },
        "插件将为 Agent Runtime 提供真实可调用的工具：",
        h("div", { class: "mt-8" }, "• builtin 工具组（文件 / 记忆 / Shell …）",
          h("br"), "• MCP 服务器（stdio JSON-RPC，注册即成为普通 Tool）",
          h("br"), "• 参数 Schema 查看、权限控制、执行日志")))));
}

export function renderContext(panelEl) {
  panelEl.append(h("div", { class: "ctx-section" },
    h("div", { class: "ctx-title" }, "插件模型"),
    h("div", { class: "ctx-card small", style: { lineHeight: "1.8" } },
      "Plugin 1 — N Tool；Agent 按名称绑定工具；",
      h("br"), "工具调用统一经过 ToolDispatcher（校验 → 权限 → 超时执行）。")));
}
