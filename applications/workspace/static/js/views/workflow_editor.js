/* Workflow editor: visual node canvas + per-node property panel + variables
 * + save/validate/import/export. Graph document model:
 *   {nodes: [{id, type, label, x, y, config, next}], viewport}
 * Edges are node.next; the canvas renders and mutates them.
 */

import { api } from "../api.js";
import { icons } from "../icons.js";
import { store } from "../store.js";
import { clear, debounce, h, modal, toast, truncate } from "../ui.js";
import { createCanvas } from "../canvas/graph_canvas.js";

export const id = "workflow_editor";
export const title = "Workflow Editor";
export const desc = "可视化工作流设计器";

const NODE_TYPES = [
  ["start", "Start", "工作流入口（唯一）"],
  ["end", "End", "工作流出口"],
  ["agent", "Agent", "调用一个真实 Agent（ToolCallingAgent）"],
  ["tool", "Tool", "执行一个已注册工具"],
  ["llm", "LLM", "直接调用模型"],
  ["condition", "Condition", "条件分支（then / otherwise）"],
  ["router", "Router", "多路路由（按值匹配）"],
  ["transform", "Transform", "数据转换（jinja 模板）"],
  ["human_input", "Human Input", "暂停等待用户输入"],
];

let definitionId = null;
let graph = { nodes: [], viewport: {} };
let variables = [];
let canvas = null;
let selected = null;
let dirty = false;
let editorRoot = null;

export function render(viewEl, ctx) {
  definitionId = ctx.params[0] || null;
  selected = null;
  dirty = false;
  // module state binds to the previous visit's DOM; a SPA re-entry rebuilds
  // the host, so the old canvas instance must never survive (otherwise
  // repaint() renders into a detached tree and nodes stay invisible).
  canvas = null;
  graph = { nodes: [], viewport: {} };
  variables = [];
  currentName = "";
  currentDesc = "";
  editorRoot = viewEl;
  build(viewEl);
  load();
}

export function renderContext(panelEl) {
  const nodeCount = graph.nodes.length;
  const edgeCount = graph.nodes.reduce((acc, n) => acc + (n.next ? n.next.length : 0), 0);
  panelEl.append(h("div", { class: "ctx-section" },
    h("div", { class: "ctx-title" }, "当前定义"),
    h("div", { class: "ctx-card" },
      kv("节点", String(nodeCount)),
      kv("连线", String(edgeCount)),
      kv("输入参数", String(variables.length)),
      kv("未保存修改", dirty ? "有" : "无"))));
  panelEl.append(h("div", { class: "ctx-section" },
    h("div", { class: "ctx-title" }, "节点类型"),
    h("div", { class: "ctx-card small muted", style: { lineHeight: "1.9" } },
      ...NODE_TYPES.map(([t, label, hint]) => h("div", {}, `${label} — ${hint}`)))));
}

function kv(k, v) {
  return h("div", { class: "ctx-kv" }, h("span", { class: "k" }, k), h("span", { class: "v" }, String(v)));
}

/* ------------------------------------------------------------------ */
/* layout                                                             */
/* ------------------------------------------------------------------ */

function build(viewEl) {
  clear(viewEl);
  viewEl.style.display = "flex";
  viewEl.style.flexDirection = "column";
  viewEl.style.overflow = "hidden";

  const palette = h("div", { class: "wf-palette" },
    ...NODE_TYPES.map(([type, label, hint]) => h("button", {
      class: "btn ghost sm",
      title: hint,
      onclick: () => addNode(type),
    }, `+ ${label}`)));

  const toolbar = h("div", { class: "wf-toolbar row" },
    h("button", { class: "btn ghost sm", onclick: () => { location.hash = "#/workflows"; } }, "← 返回列表"),
    h("button", { class: "btn sm", onclick: validateNow }, "校验"),
    h("button", { class: "btn sm", onclick: exportJson }, "导出"),
    h("button", {
      class: "btn sm", onclick: () => {
        const input = document.createElement("input");
        input.type = "file";
        input.accept = ".json";
        input.onchange = async () => {
          const file = input.files[0];
          if (!file) return;
          try {
            const doc = JSON.parse(await file.text());
            if (doc.graph && doc.variables !== undefined) {
              graph = doc.graph;
              variables = doc.variables;
            } else if (doc.nodes) {
              graph = doc;
            } else {
              throw new Error("无法识别的文件结构");
            }
            markDirty();
            repaint();
            toast("已导入", "success");
          } catch (e) { toast(String(e.message || e), "error"); }
        };
        input.click();
      },
    }, "导入"),
    h("span", { class: "grow" }),
    h("button", {
      class: "btn sm primary",
      onclick: () => createInstanceFromGraph(),
    }, "实例化为任务"),
    h("button", { class: "btn sm primary", onclick: save }, "保存"),
    h("button", {
      class: "btn ghost icon-only sm", title: "适应画布", html: icons.refresh,
      onclick: () => canvas && canvas.fitView(),
    }));

  const canvasHost = h("div", { class: "wf-canvas-host", id: "wf-canvas-host" });
  const propPanel = h("div", { class: "wf-prop-panel", id: "wf-prop-panel" },
    h("div", { class: "ctx-title" }, "属性"),
    h("div", { class: "muted small" }, "点击节点编辑属性；从节点右侧圆点拖动连线。"));

  viewEl.append(toolbar, h("div", { class: "wf-editor-body" },
    h("div", { class: "wf-left" }, palette, canvasHost),
    propPanel));
}

async function load() {
  if (!definitionId) { toast("缺少定义 id", "error"); return; }
  try {
    const definition = await api.get(`/api/workflows/${definitionId}`);
    graph = definition.graph && definition.graph.nodes ? definition.graph : { nodes: [], viewport: {} };
    variables = definition.variables || [];
    currentName = definition.name;
    currentDesc = definition.description;
    document.querySelector("#topbar .view-desc").textContent =
      `${definition.name} · v${definition.version}`;
    repaint();
    // the context panel rendered before the fetch settled — refresh its counts
    const panel = document.getElementById("context-panel");
    if (panel) { clear(panel); renderContext(panel, store.state.route); }
    setTimeout(() => canvas && canvas.fitView(), 50);
  } catch (e) { toast(String(e.message || e), "error"); }
}

function repaint() {
  const host = document.getElementById("wf-canvas-host");
  if (!host) return;
  const first = !canvas;
  if (first) {
    canvas = createCanvas(host, {
      onSelection: (node) => { selected = node; renderPropPanel(); },
      onConnect: (from, to) => {
        const node = graph.nodes.find((n) => n.id === from);
        if (node && !(node.next || []).includes(to)) {
          node.next = [...(node.next || []), to];
          markDirty();
          canvas.drawEdges();
          if (selected && selected.id === from) renderPropPanel();
        }
      },
      onDisconnect: (from, to) => {
        const node = graph.nodes.find((n) => n.id === from);
        if (node) {
          node.next = (node.next || []).filter((t) => t !== to);
          markDirty();
          canvas.drawEdges();
        }
      },
      onMove: () => markDirty(),
    });
  }
  canvas.render(graph.nodes);
  if (!first) canvas.drawEdges();
  renderPropPanel();
}

function markDirty() {
  if (!dirty) {
    dirty = true;
    const title = document.querySelector("#topbar .view-desc");
    if (title) title.textContent += "（未保存）";
  }
}

/* ------------------------------------------------------------------ */
/* node operations                                                    */
/* ------------------------------------------------------------------ */

function addNode(type) {
  if (!canvas) return;
  let id = type;
  let i = 1;
  while (graph.nodes.some((n) => n.id === id)) id = `${type}_${++i}`;
  const pos = canvas.centerToAdd();
  graph.nodes.push({ id, type, label: id, x: pos.x + (graph.nodes.length % 4) * 30,
                     y: pos.y + (graph.nodes.length % 3) * 30, config: defaultConfig(type), next: [] });
  markDirty();
  repaint();
  canvas.select(id);
}

function defaultConfig(type) {
  return {
    start: {}, end: {},
    agent: { task: "{{inputs.task}}", max_steps: 12, enable_file_tools: false, enable_shell: false, tool_names: [] },
    tool: { tool_name: "", arguments: {} },
    llm: { system: "", prompt: "" },
    condition: { when_path: "outputs.", equals: "", then: "", otherwise: "" },
    router: { when_path: "outputs.", routes: [{ equals: "", target: "" }], fallback: "" },
    transform: { mappings: { result: "{{outputs.}}" } },
    human_input: { prompt: "请输入：" },
  }[type] || {};
}

function deleteNode(node) {
  graph.nodes = graph.nodes.filter((n) => n.id !== node.id);
  for (const other of graph.nodes) {
    other.next = (other.next || []).filter((t) => t !== node.id);
    const cfg = other.config || {};
    for (const key of ["then", "otherwise", "fallback"]) {
      if (cfg[key] === node.id) cfg[key] = "";
    }
    for (const route of cfg.routes || []) {
      if (route.target === node.id) route.target = "";
    }
  }
  selected = null;
  markDirty();
  repaint();
}

/* ------------------------------------------------------------------ */
/* property panel                                                     */
/* ------------------------------------------------------------------ */

function renderPropPanel() {
  const panel = document.getElementById("wf-prop-panel");
  if (!panel) return;
  clear(panel);

  if (!selected) {
    panel.append(h("div", { class: "ctx-title" }, "属性"),
      h("div", { class: "muted small", style: { padding: "10px" } },
        "点击节点编辑属性；从节点右侧圆点拖到目标节点建立连线；点击连线删除。"));
    return;
  }
  const node = selected;
  panel.append(h("div", { class: "ctx-title" }, `节点：${node.id}`,
    h("button", {
      class: "btn ghost icon-only sm danger-text", title: "删除节点", html: icons.trash,
      onclick: () => deleteNode(node),
    })));

  const form = h("div", { style: { padding: "0 4px" } });

  form.append(field("ID", h("input", {
    class: "input", value: node.id, disabled: true,
  }), "节点 id 创建后固定（连线引用它）"));
  form.append(field("显示名", inputFor(node, "label", { placeholder: node.id })));

  const config = node.config || {};
  switch (node.type) {
    case "tool": {
      const selectEl = h("select", { class: "select" },
        h("option", { value: "" }, "（选择工具）"),
        ...store.state.workspaceId ? [] : []);
      api.get(`/api/workspaces/${store.state.workspaceId}/tools`).then((tools) => {
        for (const tool of tools) {
          selectEl.append(h("option", {
            value: tool.name,
            selected: config.tool_name === tool.name || undefined,
          }, `${tool.name}（${tool.plugin}）`));
        }
      }).catch(() => {});
      selectEl.addEventListener("change", () => { config.tool_name = selectEl.value; markDirty(); });
      form.append(field("工具（来自插件目录）", selectEl));
      form.append(field("参数（JSON，支持 {{inputs.x}} / {{outputs.node}} 模板）",
        textareaFor(node, "arguments", JSON.stringify(config.arguments || {}, null, 2), (raw) => {
          try { config.arguments = JSON.parse(raw || "{}"); return null; }
          catch (e) { return "JSON 无效"; }
        })));
      form.append(checkboxFor(config, "optional", "可选节点（失败后下游继续，输出 __failed__）"));
      break;
    }
    case "agent": {
      form.append(field("任务模板", textareaFor(node, "task", config.task || "",
        null, (v) => { config.task = v; }), "支持 {{inputs.x}} / {{outputs.nodeId}} 模板"));
      form.append(field("Agent 角色名", inputFor(node, "agent_name_ro", {
        value: config.agent_name || "", placeholder: "如 reviewer",
        oninput: (e) => { config.agent_name = e.target.value; markDirty(); },
      })));
      form.append(field("指令（追加 system prompt）", textareaFor(node, "instructions", config.instructions || "",
        null, (v) => { config.instructions = v; })));
      form.append(field("max_steps", inputFor(node, "max_steps_ro", {
        type: "number", value: config.max_steps ?? 12, min: 1, max: 100,
        oninput: (e) => { config.max_steps = parseInt(e.target.value, 10) || 12; markDirty(); },
      })));
      form.append(checkboxFor(config, "enable_file_tools", "文件工具"));
      form.append(checkboxFor(config, "enable_shell", "Shell 工具"));
      break;
    }
    case "llm": {
      form.append(field("System", textareaFor(node, "system", config.system || "", null,
        (v) => { config.system = v; })));
      form.append(field("Prompt", textareaFor(node, "prompt", config.prompt || "", null,
        (v) => { config.prompt = v; }), "支持模板变量"));
      break;
    }
    case "condition": {
      form.append(field("when_path（点路径，如 outputs.fetch）",
        inputFor(node, "when_path_ro", { value: config.when_path || "",
          oninput: (e) => { config.when_path = e.target.value; markDirty(); } })));
      form.append(field("equals（字符串相等比较）",
        inputFor(node, "equals_ro", { value: config.equals ?? "",
          oninput: (e) => { config.equals = e.target.value; markDirty(); } })));
      const targets = graph.nodes.map((n) => n.id);
      form.append(field("then（真 → ）", targetSelect(config, "then", targets)));
      form.append(field("otherwise（假 → ）", targetSelect(config, "otherwise", targets)));
      break;
    }
    case "router": {
      form.append(field("when_path", inputFor(node, "r_when", { value: config.when_path || "",
        oninput: (e) => { config.when_path = e.target.value; markDirty(); } })));
      const routesBox = h("div", {});
      const renderRoutes = () => {
        clear(routesBox);
        for (const [i, route] of (config.routes || []).entries()) {
          const eq = h("input", { class: "input", value: route.equals || "",
            placeholder: "匹配值", style: { width: "80px" } });
          const tg = targetSelectRoute(config.routes, i, graph.nodes.map((n) => n.id));
          eq.addEventListener("input", () => { route.equals = eq.value; markDirty(); });
          routesBox.append(h("div", { class: "row mb-8" }, eq, tg,
            h("button", {
              class: "btn ghost icon-only sm", html: icons.trash, title: "删除分支",
              onclick: () => { config.routes.splice(i, 1); markDirty(); renderRoutes(); },
            })));
        }
        routesBox.append(h("button", {
          class: "btn ghost sm", onclick: () => {
            config.routes = config.routes || [];
            config.routes.push({ equals: "", target: graph.nodes[0] ? graph.nodes[0].id : "" });
            markDirty(); renderRoutes();
          },
        }, "+ 添加分支"));
      };
      renderRoutes();
      form.append(field("分支（按值匹配，顺序生效）", routesBox));
      form.append(field("fallback（无匹配 → ）", targetSelect(config, "fallback", graph.nodes.map((n) => n.id))));
      break;
    }
    case "transform": {
      const box = h("div", {});
      const renderMappings = () => {
        clear(box);
        const mappings = config.mappings || {};
        for (const [key, value] of Object.entries(mappings)) {
          const keyInput = h("input", { class: "input", value: key, style: { width: "110px" } });
          const valInput = h("input", { class: "input", value: value,
            placeholder: "{{outputs.x}}" });
          keyInput.addEventListener("change", () => {
            delete mappings[key];
            mappings[keyInput.value] = value;
            markDirty(); renderMappings();
          });
          valInput.addEventListener("input", () => { mappings[key] = valInput.value; markDirty(); });
          box.append(h("div", { class: "row mb-8" }, keyInput, valInput,
            h("button", {
              class: "btn ghost icon-only sm", html: icons.trash,
              onclick: () => { delete mappings[key]; markDirty(); renderMappings(); },
            })));
        }
        box.append(h("button", {
          class: "btn ghost sm", onclick: () => {
            config.mappings = config.mappings || {};
            let k = "out";
            let i = 1;
            while (config.mappings[k]) k = `out_${++i}`;
            config.mappings[k] = "";
            markDirty(); renderMappings();
          },
        }, "+ 添加映射"));
      };
      renderMappings();
      form.append(field("输出映射（键 → 模板）", box));
      break;
    }
    case "human_input": {
      form.append(field("提示语", textareaFor(node, "prompt", config.prompt || "", null,
        (v) => { config.prompt = v; })));
      break;
    }
    default:
      form.append(h("div", { class: "muted small" }, "该节点无需配置。"));
  }

  panel.append(form);

  if (!["start"].includes(node.type)) {
    panel.append(h("div", { class: "ctx-title mt-16" }, "下游节点（next）"),
      h("div", { class: "ctx-card small mono", style: { margin: "0 4px" } },
        (node.next || []).join(", ") || "（无）"));
  }
}

function targetSelect(config, key, targets) {
  const select = h("select", { class: "select" },
    h("option", { value: "" }, "（选择目标）"),
    ...targets.map((t) => h("option", { value: t, selected: config[key] === t || undefined }, t)));
  select.addEventListener("change", () => { config[key] = select.value; markDirty(); });
  return select;
}

function targetSelectRoute(routes, index, targets) {
  const select = h("select", { class: "select", style: { width: "130px" } },
    h("option", { value: "" }, "（目标）"),
    ...targets.map((t) => h("option", { value: t, selected: routes[index].target === t || undefined }, t)));
  select.addEventListener("change", () => { routes[index].target = select.value; markDirty(); });
  return select;
}

function inputFor(node, key, props = {}) {
  const input = h("input", { class: "input", ...props });
  if (!props.oninput) {
    input.addEventListener("input", () => {
      node[key] = input.value;
      markDirty();
      repaintSoon();
    });
  }
  return input;
}

function textareaFor(node, key, value, validate, onChange) {
  const area = h("textarea", { class: "textarea", rows: 3 });
  area.value = value ?? "";
  area.addEventListener("input", () => {
    if (validate) {
      const error = validate(area.value);
      area.style.borderColor = error ? "var(--danger)" : "";
      if (error) return;
    } else if (onChange) {
      onChange(area.value);
      markDirty();
      repaintSoon();
      return;
    }
    node[key] = area.value;
    markDirty();
    repaintSoon();
  });
  return area;
}

function checkboxFor(config, key, label) {
  const box = h("input", { type: "checkbox", ...(config[key] ? { checked: true } : {}) });
  box.addEventListener("change", () => { config[key] = box.checked; markDirty(); });
  return h("label", { class: "checkbox-row" }, box, label);
}

function field(label, control, hint) {
  return h("div", { class: "field" }, h("label", {}, label), control,
    hint ? h("div", { class: "hint" }, hint) : null);
}

const repaintSoon = debounce(() => {
  // refresh canvas subtitle for the edited node
  if (canvas) canvas.render(graph.nodes);
  const panel = document.getElementById("context-panel");
  if (panel && editorRoot) { clear(panel); renderContext(panel, store.state.route); }
}, 350);

/* ------------------------------------------------------------------ */
/* save / validate / export / instantiate                             */
/* ------------------------------------------------------------------ */

async function validateNow(silent = false) {
  try {
    const result = await api.post("/api/workflows/validate", {
      name: "draft", description: "", graph, variables,
    });
    if (result.errors.length) {
      toast(`校验失败：${result.errors.join("；")}`, "error");
      return false;
    }
    if (!silent) toast("校验通过", "success");
    return true;
  } catch (e) {
    toast(String(e.message || e), "error");
    return false;
  }
}

async function save() {
  if (!(await validateNow(true))) return;
  try {
    await api.patch(`/api/workflows/${definitionId}`, {
      name: currentName, description: currentDesc, graph, variables,
    });
    dirty = false;
    const title = document.querySelector("#topbar .view-desc");
    if (title) title.textContent = title.textContent.replace("（未保存）", "");
    toast("已保存", "success");
  } catch (e) { toast(String(e.message || e), "error"); }
}

function exportJson() {
  const blob = new Blob([JSON.stringify({ name: currentName, graph, variables }, null, 2)],
    { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `workflow-${definitionId}.json`;
  a.click();
  URL.revokeObjectURL(a.href);
}

async function createInstanceFromGraph() {
  if (dirty && !(await validateNow(true))) {
    toast("存在校验错误，无法实例化", "error");
    return;
  }
  const nameInput = h("input", { class: "input", placeholder: "如：分析 PyAgent 项目" });
  const paramsBox = h("div", {});
  const renderParams = () => {
    clear(paramsBox);
    for (const variable of variables) {
      const input = h("input", { class: "input", value: variable.default || "",
        placeholder: variable.description || variable.name });
      input.dataset.varName = variable.name;
      paramsBox.append(h("div", { class: "field" },
        h("label", {}, `${variable.name}${variable.required ? " *" : ""}`), input));
    }
    if (!variables.length) {
      paramsBox.append(h("div", { class: "muted small" }, "该工作流没有输入参数。"));
    }
  };
  renderParams();

  const m = modal({
    title: "从当前定义创建实例",
    body: h("div", {},
      h("div", { class: "field" }, h("label", {}, "实例名称（可选）"), nameInput),
      paramsBox,
      h("div", { class: "hint" }, "实例将冻结当前定义快照，之后的编辑不影响它。")),
    footer: [
      h("button", { class: "btn", onclick: () => m.close() }, "取消"),
      h("button", {
        class: "btn primary", onclick: async () => {
          try {
            const params = {};
            for (const input of paramsBox.querySelectorAll("input[data-var-name]")) {
              if (input.value) params[input.dataset.varName] = input.value;
            }
            const instance = await api.post(`/api/workflows/${definitionId}/instances`, {
              name: nameInput.value.trim() || null, params,
            });
            m.close();
            toast("实例已创建，可在 Tasks 页运行", "success");
            location.hash = "#/tasks";
          } catch (e) { toast(String(e.message || e), "error"); }
        },
      }, "创建实例"),
    ],
  });
}

/* name/desc come from the definition; kept in module state by load() */
let currentName = "";
let currentDesc = "";
