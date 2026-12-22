import { api } from "../api.js";
import { esc, pct, tierClass } from "../helpers.js";

const when = (iso) => new Date(iso).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });

export async function renderHistory(root, { user }) {
  const admin = user.role === "admin";
  let all = false;
  async function draw() {
    const d = await api(`/api/history?limit=100${all ? "&all=1" : ""}`);
    const preds = d.predictions.map((p) => `<tr><td>${esc(when(p.created_at))}</td>${all ? `<td>${esc(p.user)}</td>` : ""}
      <td class="num">${pct(p.churn_probability ?? p.probability, 1)}</td><td><span class="badge ${tierClass(p.risk_tier)}">${esc(p.risk_tier)}</span></td>
      <td>${esc(p.input.Contract)}</td><td class="num">${esc(p.input.tenure)} mo</td><td class="num">$${esc(p.input.MonthlyCharges)}</td></tr>`).join("");
    const batches = d.batches.map((b) => `<tr><td>${esc(when(b.created_at))}</td>${all ? `<td>${esc(b.email)}</td>` : ""}
      <td>${esc(b.filename)}</td><td class="num">${b.n_scored}/${b.n_rows}</td><td class="num">${b.n_flagged}</td></tr>`).join("");
    root.innerHTML = `<div class="page-head"><h1>History</h1><p class="muted">${all ? "Everyone's" : "Your"} recent predictions.</p>
      ${admin ? `<label style="display:inline-flex;gap:.5rem;align-items:center;font-weight:500"><input type="checkbox" id="all" style="width:auto;min-height:0" ${all ? "checked" : ""}> Show all users</label>` : ""}</div>
      <div class="card"><h2>Single predictions</h2>${preds ? `<div class="table-wrap"><table><thead><tr><th>When</th>${all ? "<th>User</th>" : ""}<th class="num">Risk</th><th>Level</th><th>Contract</th><th class="num">Tenure</th><th class="num">Monthly</th></tr></thead><tbody>${preds}</tbody></table></div>` : '<p class="muted">Nothing yet. Make a prediction and it will show up here.</p>'}</div>
      <div class="card"><h2>Batch uploads</h2>${batches ? `<div class="table-wrap"><table><thead><tr><th>When</th>${all ? "<th>User</th>" : ""}<th>File</th><th class="num">Scored</th><th class="num">Flagged</th></tr></thead><tbody>${batches}</tbody></table></div>` : '<p class="muted">No batch uploads yet.</p>'}</div>`;
    root.querySelector("#all")?.addEventListener("change", (e) => { all = e.target.checked; draw(); });
  }
  await draw();
}
