/* Folder picker: browse the SERVER's local filesystem and return an absolute
 * directory path. The workspace app is a single-user localhost tool, so the
 * browser cannot hand us a real path — the backend /api/fs/browse endpoint
 * lists directories instead. Used for workspace creation / root changes.
 */

import { api } from "../api.js";
import { icons } from "../icons.js";
import { h, modal, toast, truncate } from "../ui.js";

/**
 * pickFolder({ title, confirmLabel, initial }) → Promise<string|null>
 * Resolves with the chosen absolute path, or null on cancel/dismiss.
 */
export function pickFolder({ title = "选择文件夹", confirmLabel = "选择此文件夹", initial = "" } = {}) {
  return new Promise((resolve) => {
    let current = initial || "";
    let parent = null;
    let entries = [];

    const pathLabel = h("div", { class: "fp-path mono", title: "" });
    const listEl = h("div", { class: "fp-list" });

    async function load(path) {
      listEl.replaceChildren(h("div", { class: "fp-loading muted small" }, "加载中…"));
      try {
        const data = await api.get(`/api/fs/browse${path ? `?path=${encodeURIComponent(path)}` : ""}`);
        current = data.path;
        parent = data.parent;
        entries = data.entries || [];
        paint();
      } catch (e) {
        toast(String(e.message || e), "error");
        listEl.replaceChildren(h("div", { class: "fp-loading muted small" }, "无法读取该目录，请返回上级。"));
      }
    }

    function paint() {
      pathLabel.textContent = current || "（选择一个盘符或目录）";
      pathLabel.title = current;
      confirmBtn.disabled = !current; // roots screen: nothing selected yet
      clearList();
      if (parent !== null && parent !== undefined) {
        listEl.append(h("div", { class: "fp-entry fp-up", onclick: () => load(parent) },
          h("span", { class: "fp-icon", html: icons.refresh }),
          h("span", { class: "fp-name muted" }, "..　上级目录")));
      }
      if (!entries.length && current) {
        listEl.append(h("div", { class: "fp-loading muted small", style: { padding: "8px 12px" } }, "（空目录，可直接选择它）"));
      }
      for (const entry of entries) {
        listEl.append(h("div", { class: "fp-entry", onclick: () => load(entry.path) },
          h("span", { class: "fp-icon", html: icons.folder }),
          h("span", { class: "fp-name" }, truncate(entry.name, 60))));
      }
    }

    function clearList() { while (listEl.firstChild) listEl.removeChild(listEl.firstChild); }

    const confirmBtn = h("button", {
      class: "btn primary",
      // resolve BEFORE close: onClose resolves null, which must be the no-op
      onclick: () => { resolve(current); m.close(); },
    }, confirmLabel);

    const m = modal({
      title,
      body: h("div", { class: "fp-body" }, pathLabel, listEl),
      onClose: () => resolve(null),
      footer: [
        h("button", {
          class: "btn", onclick: () => { m.close(); },
        }, "取消"),
        confirmBtn,
      ],
    });

    // modal.close() runs onClose → resolve(null); a confirmed pick resolves
    // first and onClose's second resolve() is a no-op for promises.
    load(current);
  });
}
