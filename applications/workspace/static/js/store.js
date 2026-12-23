/* Global app state: tiny observable store (no framework reactivity needed). */

import { api } from "./api.js";

const state = {
  workspaces: [],
  workspaceId: null,
  agents: [],          // agents of the current workspace
  sessions: [],        // active sessions of the current workspace (chat view)
  route: { name: "chat", params: [] },
  health: null,
};

const listeners = new Set();

export const store = {
  get state() { return state; },

  subscribe(fn) {
    listeners.add(fn);
    return () => listeners.delete(fn);
  },

  set(patch) {
    Object.assign(state, patch);
    for (const fn of listeners) fn(state);
  },

  /* ---------------- persistence helpers ---------------- */

  loadSaved() {
    const saved = JSON.parse(localStorage.getItem("workspace-ui") || "{}");
    return saved;
  },

  saveSaved(patch) {
    const saved = { ...JSON.parse(localStorage.getItem("workspace-ui") || "{}"), ...patch };
    localStorage.setItem("workspace-ui", JSON.stringify(saved));
  },

  currentWorkspace() {
    return state.workspaces.find((w) => w.workspace_id === state.workspaceId) || null;
  },

  /* ---------------- data refreshers ---------------- */

  async refreshWorkspaces(preferredId) {
    const workspaces = await api.get("/api/workspaces");
    const saved = this.loadSaved();
    const candidate = preferredId || state.workspaceId || saved.workspaceId;
    const workspaceId = workspaces.some((w) => w.workspace_id === candidate)
      ? candidate
      : (workspaces[0] ? workspaces[0].workspace_id : null);
    this.set({ workspaces, workspaceId });
    if (workspaceId) this.saveSaved({ workspaceId });
    return workspaceId;
  },

  async refreshAgents() {
    if (!state.workspaceId) { this.set({ agents: [] }); return; }
    this.set({ agents: await api.get(`/api/workspaces/${state.workspaceId}/agents`) });
  },

  async refreshSessions() {
    if (!state.workspaceId) { this.set({ sessions: [] }); return; }
    this.set({ sessions: await api.get(`/api/workspaces/${state.workspaceId}/sessions`) });
  },

  async refreshHealth() {
    try { this.set({ health: await api.get("/api/health") }); } catch { /* server gone */ }
  },
};
