/* Workflow graph canvas: pan / zoom / node drag / port connections / edge
 * click-to-delete, on plain DOM + SVG (no framework).
 *
 * World coordinates: nodes carry {x, y}; the viewport div is transformed.
 * Edges are derived from node.next (workspace graph model) and rendered as
 * bezier paths through an SVG layer sized to the world bounds.
 */

const NODE_W = 190;
const NODE_H = 62;

export function createCanvas(container, { onSelection, onConnect, onDisconnect, onMove, readOnly = false } = {}) {
  const state = {
    nodes: [],
    scale: 1,
    panX: 0,
    panY: 0,
    selectedId: null,
    linking: null, // {fromId, x, y} world coords while dragging a connection
  };

  const viewport = document.createElement("div");
  viewport.className = "wf-viewport";
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.classList.add("wf-edges");
  // world↔svg alignment at ANY zoom: user units (u,v) land at world (u,v)
  // because the viewBox origin cancels the CSS -4000px offset 1:1.
  svg.setAttribute("viewBox", "-4000 -4000 12000 12000");
  const edgesGroup = document.createElementNS("http://www.w3.org/2000/svg", "g");
  svg.appendChild(edgesGroup);
  const nodesLayer = document.createElement("div");
  nodesLayer.className = "wf-nodes";
  viewport.append(svg, nodesLayer);
  container.appendChild(viewport);

  /* ---------------- transforms ---------------- */

  const applyTransform = () => {
    viewport.style.transform = `translate(${state.panX}px, ${state.panY}px) scale(${state.scale})`;
  };
  const toWorld = (clientX, clientY) => {
    const rect = container.getBoundingClientRect();
    return {
      x: (clientX - rect.left - state.panX) / state.scale,
      y: (clientY - rect.top - state.panY) / state.scale,
    };
  };

  /* ---------------- panning ---------------- */

  container.addEventListener("mousedown", (e) => {
    if (e.target === container || e.target === viewport || e.target === nodesLayer
        || e.target.classList.contains("wf-edges")) {
      if (e.button !== 0) return;
      state.selectedId = null;
      if (onSelection) onSelection(null);
      const start = { x: e.clientX, y: e.clientY, panX: state.panX, panY: state.panY };
      const move = (ev) => {
        state.panX = start.panX + (ev.clientX - start.x);
        state.panY = start.panY + (ev.clientY - start.y);
        applyTransform();
      };
      const up = () => {
        window.removeEventListener("mousemove", move);
        window.removeEventListener("mouseup", up);
      };
      window.addEventListener("mousemove", move);
      window.addEventListener("mouseup", up);
    }
  });

  container.addEventListener("wheel", (e) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.12 : 0.89;
    const newScale = Math.min(2.2, Math.max(0.35, state.scale * factor));
    const rect = container.getBoundingClientRect();
    const cx = e.clientX - rect.left;
    const cy = e.clientY - rect.top;
    // keep the point under the cursor stable
    state.panX = cx - ((cx - state.panX) / state.scale) * newScale;
    state.panY = cy - ((cy - state.panY) / state.scale) * newScale;
    state.scale = newScale;
    applyTransform();
  }, { passive: false });

  /* ---------------- rendering ---------------- */

  const TYPE_STYLE = {
    start: ["wf-node-start", "▶"], end: ["wf-node-end", "■"],
    agent: ["wf-node-agent", "🤖"], tool: ["wf-node-tool", "🔧"],
    llm: ["wf-node-llm", "✨"], condition: ["wf-node-condition", "◈"],
    router: ["wf-node-condition", "🔀"], transform: ["wf-node-transform", "⇄"],
    human_input: ["wf-node-human", "🙋"],
  };

  function nodeEl(node) {
    const [cls, icon] = TYPE_STYLE[node.type] || ["", "?"];
    const config = node.config || {};
    const subtitle = {
      tool: config.tool_name || "（未选工具）",
      agent: (config.task || "（未配置任务）").slice(0, 26),
      llm: (config.prompt || "（未配置提示词）").slice(0, 26),
      condition: config.when_path || "（未配置条件）",
      router: config.when_path || "（未配置路由）",
      transform: `${Object.keys(config.mappings || {}).length} 个映射`,
      human_input: (config.prompt || "等待用户输入").slice(0, 26),
      start: "工作流入口",
      end: "工作流出口",
    }[node.type] || "";

    const el = document.createElement("div");
    el.className = `wf-node ${cls}${state.selectedId === node.id ? " selected" : ""}`;
    el.style.left = `${node.x}px`;
    el.style.top = `${node.y}px`;
    el.dataset.nodeId = node.id;
    el.innerHTML = `
      <div class="wf-node-title"><span class="wf-node-icon">${icon}</span>${escapeHtml(node.label || node.id)}</div>
      <div class="wf-node-sub">${escapeHtml(subtitle)}</div>
      <div class="wf-port wf-port-out" title="拖动连接到目标节点"></div>
      ${node.type !== "start" ? '<div class="wf-port wf-port-in" title="输入"></div>' : ""}`;
    el.title = node.type;

    if (!readOnly) {
      el.addEventListener("mousedown", (e) => {
        if (e.target.classList.contains("wf-port")) return;
        e.stopPropagation();
        select(node.id);
        const start = { x: e.clientX, y: e.clientY, nx: node.x, ny: node.y };
        const move = (ev) => {
          node.x = Math.round(start.nx + (ev.clientX - start.x) / state.scale);
          node.y = Math.round(start.ny + (ev.clientY - start.y) / state.scale);
          el.style.left = `${node.x}px`;
          el.style.top = `${node.y}px`;
          drawEdges();
          if (onMove) onMove(node);
        };
        const up = () => {
          window.removeEventListener("mousemove", move);
          window.removeEventListener("mouseup", up);
        };
        window.addEventListener("mousemove", move);
        window.addEventListener("mouseup", up);
      });

      const outPort = el.querySelector(".wf-port-out");
      outPort.addEventListener("mousedown", (e) => {
        e.stopPropagation();
        e.preventDefault();
        const world = toWorld(e.clientX, e.clientY);
        state.linking = { fromId: node.id, x: world.x, y: world.y };
        const move = (ev) => {
          const w = toWorld(ev.clientX, ev.clientY);
          state.linking.x = w.x;
          state.linking.y = w.y;
          drawEdges();
        };
        const up = (ev) => {
          window.removeEventListener("mousemove", move);
          window.removeEventListener("mouseup", up);
          const target = document.elementFromPoint(ev.clientX, ev.clientY);
          const targetNode = target && target.closest ? target.closest(".wf-node") : null;
          if (targetNode && state.linking) {
            const toId = targetNode.dataset.nodeId;
            if (toId !== node.id && onConnect) onConnect(node.id, toId);
          }
          state.linking = null;
          drawEdges();
        };
        window.addEventListener("mousemove", move);
        window.addEventListener("mouseup", up);
      });
    } else {
      el.addEventListener("click", (e) => {
        e.stopPropagation();
        select(node.id);
      });
    }
    return el;
  }

  function select(nodeId) {
    if (state.selectedId === nodeId) return;
    state.selectedId = nodeId;
    nodesLayer.querySelectorAll(".wf-node").forEach((el) => {
      el.classList.toggle("selected", el.dataset.nodeId === nodeId);
    });
    if (onSelection) onSelection(state.nodes.find((n) => n.id === nodeId) || null);
  }

  function edgePath(from, to) {
    const x1 = from.x + NODE_W;
    const y1 = from.y + NODE_H / 2;
    const x2 = to.x;
    const y2 = to.y + NODE_H / 2;
    const dx = Math.max(40, Math.abs(x2 - x1) / 2);
    return `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`;
  }

  function drawEdges() {
    edgesGroup.innerHTML = "";
    const byId = new Map(state.nodes.map((n) => [n.id, n]));
    for (const node of state.nodes) {
      for (const targetId of node.next || []) {
        const target = byId.get(targetId);
        if (!target) continue;
        const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
        path.setAttribute("d", edgePath(node, target));
        path.setAttribute("class", "wf-edge");
        if (!readOnly) {
          const hit = document.createElementNS("http://www.w3.org/2000/svg", "path");
          hit.setAttribute("d", edgePath(node, target));
          hit.setAttribute("class", "wf-edge-hit");
          hit.title = "点击删除连线";
          hit.addEventListener("click", (e) => {
            e.stopPropagation();
            if (onDisconnect) onDisconnect(node.id, targetId);
          });
          edgesGroup.appendChild(hit);
        }
        edgesGroup.appendChild(path);
      }
    }
    if (state.linking) {
      const from = byId.get(state.linking.fromId);
      if (from) {
        const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
        path.setAttribute("d", edgePath(from, { x: state.linking.x - 1, y: state.linking.y - NODE_H / 2 }));
        path.setAttribute("class", "wf-edge linking");
        edgesGroup.appendChild(path);
      }
    }
  }

  function render(nodes) {
    state.nodes = nodes;
    nodesLayer.innerHTML = "";
    for (const node of nodes) nodesLayer.appendChild(nodeEl(node));
    drawEdges();
  }

  function markStates(nodeStates = {}) {
    nodesLayer.querySelectorAll(".wf-node").forEach((el) => {
      const st = nodeStates[el.dataset.nodeId];
      el.classList.remove("st-running", "st-success", "st-failed", "st-skipped", "st-waiting");
      if (st) el.classList.add(`st-${st}`);
    });
  }

  function fitView() {
    if (!state.nodes.length) return;
    const rect = container.getBoundingClientRect();
    const minX = Math.min(...state.nodes.map((n) => n.x));
    const minY = Math.min(...state.nodes.map((n) => n.y));
    const maxX = Math.max(...state.nodes.map((n) => n.x + NODE_W));
    const maxY = Math.max(...state.nodes.map((n) => n.y + NODE_H));
    const scale = Math.min(1.1, Math.min((rect.width - 60) / (maxX - minX + 40), (rect.height - 60) / (maxY - minY + 40)));
    state.scale = Math.max(0.35, scale);
    state.panX = (rect.width - (maxX - minX) * state.scale) / 2 - minX * state.scale;
    state.panY = (rect.height - (maxY - minY) * state.scale) / 2 - minY * state.scale;
    applyTransform();
  }

  function centerToAdd() {
    const rect = container.getBoundingClientRect();
    const w = toWorld(rect.left + rect.width / 2, rect.top + rect.height / 2);
    return { x: Math.round(w.x - NODE_W / 2), y: Math.round(w.y - NODE_H / 2) };
  }

  applyTransform();
  return { render, drawEdges, markStates, fitView, centerToAdd, select, viewport,
           get scale() { return state.scale; } };
}

function escapeHtml(text) {
  return String(text ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}
