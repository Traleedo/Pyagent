/* Agents view — manage agent configurations (real CRUD over the store). */

import { api } from "../api.js";
import { icons } from "../icons.js";
import { store } from "../store.js";
import { clear, fmtTime, h, modal, toast, truncate } from "../ui.js";

export const id = "agents";
export const title = "Agents";
export const desc = "创建和管理 Agent（工具绑定与多 Agent 协作在 Phase 3/4 接入 Runtime）";

let selectedId = null;

export function topbarExtras() {
  return h("button", { class: "btn primary", onclick: () => openEditor(null) },
    h("span", { html: icons.plus }), "新建 Agent");
}

export function render(viewEl) {
  const grid = h("div", { class: "card-grid", id: "agents-grid" });
  viewEl.append(h("div", { class: "page-pad" }, grid));
  refresh(grid);
  renderPresetRow(viewEl);
}

/* ---------------- M10: preset role templates ---------------- */

const PRESET_ICONS = {
  general_assistant: "💬", coder: "⌨️", researcher: "🔍",
  reviewer: "🔎", planner: "🧭", supervisor: "🎯",
};

async function renderPresetRow(viewEl) {
  let presets = [];
  try {
    presets = await api.get("/api/agents/presets");
  } catch { return; } // presets are optional sugar
  const row = h("div", { class: "preset-row", style: { margin: "0 0 16px" } },
    h("div", { class: "ctx-title" }, "从模板创建（M10 预置角色）"),
    h("div", { class: "row wrap", style: { gap: "8px" } },
      ...presets.map((p) => h("button", {
        class: "btn preset-chip", title: p.instructions,
        onclick: () => createFromPreset(p),
      }, `${PRESET_ICONS[p.preset_id] || "🤖"} ${p.name}`,
      h("span", { class: "muted small", style: { marginLeft: "6px" } }, truncate(p.description, 30))))));
  viewEl.querySelector(".page-pad").prepend(row);
}

async function createFromPreset(preset) {
  try {
    const agent = await api.post(
      `/api/workspaces/${store.state.workspaceId}/agents/from-preset`,
      { preset_id: preset.preset_id });
    await store.refreshAgents();
    const grid = document.getElementById("agents-grid");
    if (grid) await refresh(grid);
    selectedId = agent.agent_id;
    document.dispatchEvent(new Event("ctx:refresh"));
    toast(`已从模板创建「${agent.name}」`, "success");
  } catch (e) { toast(String(e.message || e), "error"); }
}

async function refresh(grid) {
  await store.refreshAgents();
  clear(grid);
  if (!store.state.agents.length) {
    grid.append(h("div", { class: "empty", style: { gridColumn: "1/-1" } },
      h("span", { class: "icon", html: icons.agents }),
      h("div", { class: "title" }, "还没有 Agent"),
      h("div", {}, "点击右上角「新建 Agent」创建第一个。")));
    return;
  }
  for (const agent of store.state.agents) {
    grid.append(agentCard(agent, () => {
      selectedId = agent.agent_id;
      document.dispatchEvent(new Event("ctx:refresh"));
    }));
  }
}

function agentCard(agent, onSelect) {
  const badges = [
    agent.model_id ? h("span", { class: "badge accent" }, agent.model_id) : null,
    agent.enable_file_tools ? h("span", { class: "badge teal" }, "文件工具") : null,
    agent.enable_shell ? h("span", { class: "badge warning" }, "Shell") : null,
    agent.enable_python ? h("span", { class: "badge teal" }, "Python") : null,
    agent.enable_web ? h("span", { class: "badge teal" }, "Web") : null,
    agent.enable_tasks ? h("span", { class: "badge teal" }, "任务清单") : null,
    agent.enable_memory ? h("span", { class: "badge purple" }, "记忆") : null,
    agent.enable_subagents !== false ? h("span", { class: "badge purple" }, "子agent") : null,
    agent.worker_ids && agent.worker_ids.length
      ? h("span", { class: "badge" }, `${agent.worker_ids.length} 个 worker`) : null,
    agent.tool_names && agent.tool_names.length
      ? h("span", { class: "badge" }, `${agent.tool_names.length} 个工具`) : null,
  ].filter(Boolean);

  return h("div", {
    class: "card hover",
    onclick: onSelect,
    "data-agent-id": agent.agent_id,
  },
  h("div", { class: "card-title" },
    h("span", { html: icons.agents }),
    h("span", {}, agent.name)),
  h("div", { class: "card-desc" }, agent.description || truncate(agent.instructions, 90) || "（无描述）"),
  h("div", { class: "row wrap mt-8" }, ...badges),
  h("div", { class: "card-meta" },
    h("span", {}, `max_steps: ${agent.max_steps}`),
    agent.planning_interval ? h("span", {}, `🧭 每${agent.planning_interval}步规划`) : null,
    h("span", {}, fmtTime(agent.updated_at)),
    h("span", { class: "grow" }),
    h("button", {
      class: "btn ghost icon-only sm", title: "编辑", html: icons.edit,
      onclick: (e) => { e.stopPropagation(); openEditor(agent); },
    }),
    h("button", {
      class: "btn ghost icon-only sm", title: "删除", html: icons.trash,
      onclick: async (e) => {
        e.stopPropagation();
        if (!confirm(`删除 Agent「${agent.name}」？`)) return;
        try {
          await api.delete(`/api/agents/${agent.agent_id}`);
          await store.refreshAgents();
          const grid = document.getElementById("agents-grid");
          if (grid) refresh(grid);
          toast("已删除", "success");
        } catch (err) { toast(String(err.message || err), "error"); }
      },
    })));
}

/* ------------------------------------------------------------------ */
/* create / edit modal                                                */
/* ------------------------------------------------------------------ */

async function openEditor(agent) {
  const isEdit = !!agent;
  const val = (key, fallback = "") => (agent ? agent[key] : fallback);

  // tool catalog + candidate workers (real data, plugin service powered)
  let catalog = [];
  try {
    catalog = await api.get(`/api/workspaces/${store.state.workspaceId}/tools`);
  } catch { /* catalog is optional for editing */ }
  const workers = store.state.agents.filter((a) => !agent || a.agent_id !== agent.agent_id);
  const bound = new Set(val("tool_names", []));
  const workerSet = new Set(val("worker_ids", []));

  const name = h("input", { class: "input", value: val("name"), placeholder: "标识名，如 coder" });
  const description = h("input", { class: "input", value: val("description"), placeholder: "一句话描述这个 Agent 的职责" });
  const instructions = h("textarea", { class: "textarea", rows: 5, placeholder: "系统指令（角色、约束、输出要求）…" },
    val("instructions"));
  const modelId = h("input", { class: "input", value: val("model_id") || "", placeholder: "留空用环境默认（PYAGENT_MODEL_ID）" });
  const maxSteps = h("input", { class: "input", type: "number", min: 1, max: 200, value: val("max_steps", 40) });
  const planningInterval = h("input", {
    class: "input", type: "number", min: 0, max: 20,
    value: val("planning_interval", 0),
    title: "每 N 步生成一次事实梳理与计划（聊天中以 🧭 规划步骤 展示）；0 = 关闭",
  });

  const fileTools = h("input", { type: "checkbox", ...(val("enable_file_tools") ? { checked: true } : {}) });
  const shell = h("input", { type: "checkbox", ...(val("enable_shell") ? { checked: true } : {}) });
  const memory = h("input", { type: "checkbox", ...(val("enable_memory") ? { checked: true } : {}) });
  const python = h("input", { type: "checkbox", ...(val("enable_python") ? { checked: true } : {}) });
  const web = h("input", { type: "checkbox", ...(val("enable_web") ? { checked: true } : {}) });
  const tasks = h("input", { type: "checkbox", ...(val("enable_tasks") ? { checked: true } : {}) });
  const subagents = h("input", { type: "checkbox", ...(val("enable_subagents") === false ? {} : { checked: true }) });

  // capability-mapped names are covered by the checkboxes above; only truly
  // plugin-specific tools (MCP etc.) stay in the per-tool binding list.
  const CAPABILITY_TOOLS = ["shell", "read_file", "write_file", "edit_file", "list_dir",
    "glob", "grep", "apply_patch", "memory_add", "memory_search", "memory_forget",
    "python_exec", "web_fetch", "web_search", "todo_write", "todo_read"];
  const toolChecks = catalog
    .filter((t) => !CAPABILITY_TOOLS.includes(t.name))
    .map((t) => {
      const box = h("input", { type: "checkbox", ...(bound.has(t.name) ? { checked: true } : {}) });
      box.dataset.toolName = t.name;
      return h("label", { class: "checkbox-row" },
        box,
        h("span", {}, t.name, " "),
        h("span", { class: "badge", style: { fontSize: "10px" } }, t.plugin || "-"),
        h("span", { class: "muted small grow", style: { marginLeft: "8px" } }, truncate(t.description, 60)));
    });

  const workerChecks = workers.map((w) => {
    const box = h("input", { type: "checkbox", ...(workerSet.has(w.agent_id) ? { checked: true } : {}) });
    box.dataset.workerId = w.agent_id;
    return h("label", { class: "checkbox-row" }, box,
      h("span", {}, w.name, " "),
      h("span", { class: "muted small" }, truncate(w.description || "", 50)));
  });

  const body = h("div", {},
    h("div", { class: "field" }, h("label", {}, "名称 *"), name),
    h("div", { class: "field" }, h("label", {}, "描述"), description),
    h("div", { class: "field" },
      h("label", {}, "指令"),
      instructions,
      h("div", { class: "hint" }, "将注入 system prompt（Runtime: instructions → prompt_templates）")),
    h("div", { class: "row" },
      h("div", { class: "field grow" }, h("label", {}, "模型"), modelId),
      h("div", { class: "field", style: { width: "110px" } }, h("label", {}, "max_steps"), maxSteps),
      h("div", { class: "field", style: { width: "120px" } },
        h("label", {}, "规划间隔（步）"), planningInterval,
        h("div", { class: "hint" }, "0 = 关闭；开启后每 N 步展示 🧭 规划"))),
    h("div", { class: "field" },
      h("label", {}, "能力（映射到内置插件工具）"),
      h("label", { class: "checkbox-row" }, fileTools, "文件工具（read/write/edit/glob/grep + apply_patch 统一 diff）"),
      h("label", { class: "checkbox-row" }, shell, "Shell 工具（危险命令弹出审批卡，超时默认拒绝）"),
      h("label", { class: "checkbox-row" }, python, "Python 执行（python_exec 隔离解释器；危险代码需审批）"),
      h("label", { class: "checkbox-row" }, web, "Web 工具（web_fetch 网页抓取 / web_search 搜索）"),
      h("label", { class: "checkbox-row" }, tasks, "任务清单（todo_write / todo_read，聊天页右栏可视化）"),
      h("label", { class: "checkbox-row" }, memory, "长期记忆（MemoryStore 注入 + 自动提取）"),
      h("label", { class: "checkbox-row" }, subagents, "子 agent 委派（task 工具：临时派生受限子 agent）")),
    h("div", { class: "field" },
      h("label", {}, "插件工具绑定"),
      toolChecks.length ? h("div", {}, ...toolChecks)
        : h("div", { class: "muted small" }, "工具目录为空（到 Plugins 页安装/启用插件）。"),
      h("div", { class: "hint" }, "按名称绑定插件提供的工具；插件停用时该工具自动不可用。")),
    workers.length ? h("div", { class: "field" },
      h("label", {}, "协作者（多 Agent：本 Agent 可将子任务委派给他们）"),
      h("div", {}, ...workerChecks),
      h("div", { class: "hint" }, "委派经框架 managed_agents 路径，聊天中以「委派」卡片展示。")) : null,
  );

  const m = modal({
    title: isEdit ? `编辑 Agent：${agent.name}` : "新建 Agent",
    body,
    footer: [
      h("button", { class: "btn", onclick: () => m.close() }, "取消"),
      h("button", {
        class: "btn primary", onclick: async () => {
          const toolNames = [...body.querySelectorAll("input[data-tool-name]")]
            .filter((b) => b.checked).map((b) => b.dataset.toolName);
          const workerIds = [...body.querySelectorAll("input[data-worker-id]")]
            .filter((b) => b.checked).map((b) => b.dataset.workerId);
          const payload = {
            name: name.value.trim(),
            description: description.value,
            instructions: instructions.value,
            model_id: modelId.value.trim() || null,
            max_steps: parseInt(maxSteps.value, 10) || 40,
            planning_interval: parseInt(planningInterval.value, 10) || 0,
            enable_file_tools: fileTools.checked,
            enable_shell: shell.checked,
            enable_memory: memory.checked,
            enable_python: python.checked,
            enable_web: web.checked,
            enable_tasks: tasks.checked,
            enable_subagents: subagents.checked,
            tool_names: toolNames,
            worker_ids: workerIds,
          };
          if (!payload.name) { toast("名称必填", "error"); return; }
          try {
            if (isEdit) await api.patch(`/api/agents/${agent.agent_id}`, payload);
            else await api.post(`/api/workspaces/${store.state.workspaceId}/agents`, payload);
            await store.refreshAgents();
            const grid = document.getElementById("agents-grid");
            if (grid) await refresh(grid);
            m.close();
            toast(isEdit ? "已保存（运行中的会话下一轮生效）" : "已创建", "success");
          } catch (err) { toast(String(err.message || err), "error"); }
        },
      }, isEdit ? "保存" : "创建"),
    ],
  });
}

/* ------------------------------------------------------------------ */

export function renderContext(panelEl) {
  const agent = store.state.agents.find((a) => a.agent_id === selectedId);
  panelEl.append(h("div", { class: "ctx-section" },
    h("div", { class: "ctx-title" }, "工作空间 Agent"),
    h("div", { class: "ctx-card" }, `共 ${store.state.agents.length} 个`)));
  if (agent) {
    panelEl.append(h("div", { class: "ctx-section" },
      h("div", { class: "ctx-title" }, "详情"),
      h("div", { class: "ctx-card" },
        h("div", {}, h("strong", {}, agent.name)),
        h("div", { class: "muted small mt-8" }, agent.description || ""),
        h("div", { class: "mt-8 small" },
          `模型: ${agent.model_id || "默认"} · max_steps: ${agent.max_steps}`),
        agent.instructions
          ? h("div", { class: "muted small mt-8", style: { whiteSpace: "pre-wrap" } },
            truncate(agent.instructions, 200))
          : null,
        h("div", { class: "mt-8 row wrap" },
          agent.enable_file_tools ? h("span", { class: "badge teal" }, "文件工具") : null,
          agent.enable_shell ? h("span", { class: "badge warning" }, "Shell") : null,
          agent.enable_python ? h("span", { class: "badge teal" }, "Python") : null,
          agent.enable_web ? h("span", { class: "badge teal" }, "Web") : null,
          agent.enable_tasks ? h("span", { class: "badge teal" }, "任务清单") : null,
          agent.enable_memory ? h("span", { class: "badge purple" }, "记忆") : null,
          agent.enable_subagents !== false ? h("span", { class: "badge purple" }, "子agent") : null))));
  }
}
