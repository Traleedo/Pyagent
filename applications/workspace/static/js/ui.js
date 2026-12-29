/* Tiny DOM toolkit for the workspace SPA (no framework, no build step). */

/** Hyperscript-style element builder.
 * h("div", {class: "row", onclick: fn, dataset: {id}}, child, [children], "text")
 * Children: strings → text nodes, null/undefined/false skipped, arrays flattened. */
export function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") el.className = value;
    else if (key === "style" && typeof value === "object") Object.assign(el.style, value);
    else if (key === "dataset") Object.assign(el.dataset, value);
    else if (key === "html") el.innerHTML = value; // only for trusted static content
    else if (key.startsWith("on") && typeof value === "function") {
      el.addEventListener(key.slice(2).toLowerCase(), value);
    } else if (value === true) el.setAttribute(key, "");
    else el.setAttribute(key, String(value));
  }
  append(el, children);
  return el;
}

function append(el, children) {
  for (const child of children) {
    if (child === null || child === undefined || child === false) continue;
    if (Array.isArray(child)) append(el, child);
    else if (child instanceof Node) el.appendChild(child);
    else el.appendChild(document.createTextNode(String(child)));
  }
}

export function clear(el) {
  while (el.firstChild) el.removeChild(el.firstChild);
  return el;
}

/* ---------------- modal ---------------- */

export function modal({ title, body, footer, onClose }) {
  const root = document.getElementById("modal-root");
  const close = () => {
    mask.remove();
    document.removeEventListener("keydown", onKey);
    if (onClose) onClose();
  };
  const onKey = (e) => { if (e.key === "Escape") close(); };
  const mask = h("div", { class: "modal-mask", onclick: (e) => { if (e.target === mask) close(); } },
    h("div", { class: "modal", role: "dialog" },
      h("header", {},
        h("span", {}, title),
        h("button", { class: "btn ghost icon-only sm", onclick: close, "aria-label": "关闭" }, "✕")),
      h("div", { class: "modal-body" }, body),
      footer ? h("footer", {}, footer) : null,
    ));
  root.appendChild(mask);
  document.addEventListener("keydown", onKey);
  return { close, mask };
}

/* ---------------- toast ---------------- */

export function toast(message, kind = "") {
  const root = document.getElementById("toast-root");
  const item = h("div", { class: `toast ${kind}` }, message);
  root.appendChild(item);
  setTimeout(() => {
    item.style.opacity = "0";
    item.style.transition = "opacity 0.25s";
    setTimeout(() => item.remove(), 260);
  }, kind === "error" ? 4200 : 2400);
}

/* ---------------- formatters ---------------- */

export function fmtTime(ts) {
  if (!ts) return "";
  const d = new Date(ts * 1000);
  const today = new Date();
  const sameDay = d.toDateString() === today.toDateString();
  const hm = `${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`;
  return sameDay ? hm : `${d.getMonth() + 1}/${d.getDate()} ${hm}`;
}

export function fmtDuration(ms) {
  if (ms === null || ms === undefined) return "";
  if (ms < 1000) return `${Math.round(ms)}ms`;
  if (ms < 60000) return `${(ms / 1000).toFixed(1)}s`;
  const m = Math.floor(ms / 60000);
  return `${m}m${Math.round((ms % 60000) / 1000)}s`;
}

export function fmtTokens(n) {
  if (n === null || n === undefined) return "";
  if (n < 1000) return String(n);
  if (n < 1000000) return `${(n / 1000).toFixed(1)}k`;
  return `${(n / 1000000).toFixed(2)}M`;
}

export function truncate(text, max = 60) {
  const s = String(text ?? "");
  return s.length > max ? `${s.slice(0, max)}…` : s;
}

/* ---------------- misc ---------------- */

export async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    toast("已复制", "success");
  } catch {
    toast("复制失败", "error");
  }
}

export function debounce(fn, wait = 200) {
  let timer = null;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), wait);
  };
}
