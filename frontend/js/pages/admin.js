import { api } from "../api.js";
import { tile, toast } from "../ui.js";
import { esc, num } from "../helpers.js";

const when = (iso) => (iso ? new Date(iso).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" }) : "never");

export async function renderAdmin(root, { refreshConfig } = {}) {
  async function draw() {
    const [stats, users, models] = await Promise.all([api("/api/admin/stats"), api("/api/admin/users"), api("/api/admin/models")]);
    const urows = users.users.map((u) => `<tr><td>${esc(u.email)}</td><td>${esc(u.name)}</td><td>${esc(u.role)}</td><td>${esc(u.provider)}</td>
      <td>${esc(when(u.last_login))}</td><td>${u.is_active ? '<span class="badge tier-low">Active</span>' : '<span class="badge tier-critical">Disabled</span>'}</td>
      <td>${u.role === "admin" ? "" : `<button class="small" data-toggle="${u.id}" data-active="${u.is_active ? 0 : 1}">${u.is_active ? "Disable" : "Enable"}</button>`}</td></tr>`).join("");
    const mrows = models.runs.map((m) => `<tr><td><code>${esc(m.run_id)}</code>${m.run_id === models.active ? ' <span class="badge tier-low">active</span>' : ""}</td>
      <td>${esc(m.algorithm.replaceAll("_", " "))}</td><td>${esc(m.data_source === "real" ? "Real data" : "Synthetic demo")}</td>
      <td class="num">${num(m.cv_roc_auc, 4)}</td><td class="num">${num(m.test_roc_auc, 4)}</td>
      <td>${m.run_id === models.active ? "" : `<button class="small" data-promote="${esc(m.run_id)}">Make active</button>`}</td></tr>`).join("");
    root.innerHTML = `<div class="page-head"><h1>Admin</h1><p class="muted">Manage people and models.</p></div>
      <div class="grid cols-4">${tile("Users", stats.users)}${tile("Single predictions", stats.predictions)}${tile("Batch uploads", stats.batch_runs)}${tile("Rows scored in batches", stats.batch_rows_scored)}</div>
      <div class="card" style="margin-top:1rem"><h2>People</h2><div class="table-wrap"><table><thead><tr><th>Email</th><th>Name</th><th>Role</th><th>Sign-in</th><th>Last sign-in</th><th>Status</th><th></th></tr></thead><tbody>${urows}</tbody></table></div></div>
      <div class="card"><div style="display:flex;justify-content:space-between;align-items:center;gap:1rem;flex-wrap:wrap"><h2 style="margin:0">Models</h2><button class="small" id="rollback">Roll back to previous</button></div>
        <p class="muted small">Train new models with <code>python -m churnscope.train</code>. A new model becomes active only if its cross-validated AUC is at least as good as the current one; otherwise promote it here.</p>
        <div class="table-wrap"><table><thead><tr><th>Run</th><th>Algorithm</th><th>Data</th><th class="num">CV AUC</th><th class="num">Test AUC</th><th></th></tr></thead><tbody>${mrows}</tbody></table></div></div>`;

    root.querySelectorAll("[data-toggle]").forEach((b) => b.addEventListener("click", async () => {
      try { await api(`/api/admin/users/${b.dataset.toggle}`, { method: "PATCH", json: { is_active: b.dataset.active === "1" } }); toast("User updated."); draw(); }
      catch (e) { toast(e.message, "error"); }
    }));
    root.querySelectorAll("[data-promote]").forEach((b) => b.addEventListener("click", async () => {
      if (!confirm("Switch the live model to this run?")) return;
      try { await api("/api/admin/models/promote", { method: "POST", json: { run_id: b.dataset.promote } }); toast("Model switched."); await refreshConfig?.(); draw(); }
      catch (e) { toast(e.message, "error"); }
    }));
    root.querySelector("#rollback").addEventListener("click", async () => {
      if (!confirm("Roll back to the previously registered model?")) return;
      try { await api("/api/admin/models/rollback", { method: "POST", json: {} }); toast("Rolled back."); await refreshConfig?.(); draw(); }
      catch (e) { toast(e.message, "error"); }
    });
  }
  await draw();
}
