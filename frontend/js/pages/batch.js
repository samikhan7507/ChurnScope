import { api, ApiError } from "../api.js";
import { busy, download, errorBox, tile, toast } from "../ui.js";
import { esc, pct, templateCsv, tierClass, toCsv } from "../helpers.js";

const TIER_COLORS = { Low: "#55b97d", Medium: "#f0b429", High: "#ec8a4b", Critical: "#e05252" };
const SHOW = 25;

function summaryHtml(data) {
  const s = data.summary;
  const total = s.n_scored || 1;
  const stack = ["Low", "Medium", "High", "Critical"].map((t) =>
    `<span style="width:${(s.tiers[t] / total) * 100}%;background:${TIER_COLORS[t]}" title="${t}: ${s.tiers[t]}"></span>`).join("");
  const legend = ["Low", "Medium", "High", "Critical"].map((t) =>
    `<span><i class="dot" style="background:${TIER_COLORS[t]}"></i>${t}: <strong>${s.tiers[t]}</strong></span>`).join("");
  return `<div class="grid cols-4">
      ${tile("Customers scored", s.n_scored.toLocaleString(), `of ${s.n_rows.toLocaleString()} rows`)}
      ${tile("Flagged as likely to churn", s.n_flagged.toLocaleString(), s.n_scored ? pct(s.n_flagged / s.n_scored) + " of customers" : "")}
      ${tile("Average risk", pct(s.mean_probability, 1))}
      ${tile("Rows with problems", s.n_invalid.toLocaleString(), s.n_invalid ? "listed below" : "all good")}
    </div>
    <div class="card" style="margin-top:1rem"><h3>Risk levels</h3><div class="stack">${stack}</div><div class="legend">${legend}</div></div>`;
}

function tableHtml(rows, shown) {
  const body = rows.slice(0, shown).map((r) => `<tr>
    <td>${esc(r.customerID || `row ${r.row}`)}</td><td class="num">${pct(r.churn_probability, 1)}</td>
    <td><span class="badge ${tierClass(r.risk_tier)}">${esc(r.risk_tier)}</span></td><td>${r.predicted_churn ? "Yes" : "No"}</td></tr>`).join("");
  return `<div class="table-wrap"><table><thead><tr><th>Customer</th><th class="num">Churn risk</th><th>Risk level</th><th>Flagged</th></tr></thead><tbody>${body}</tbody></table></div>`;
}

export async function renderBatch(root, { config }) {
  root.innerHTML = `
  <div class="page-head"><h1>Score many customers at once</h1>
    <p class="muted">Upload a CSV with one customer per row. You get a risk score for each, sorted from highest risk down.</p></div>
  <div class="card">
    <div class="grid cols-2" style="align-items:center">
      <div><h3>1. Get the template</h3><p class="muted small">Same columns as the Telco data. <code>customerID</code> is optional, extra columns such as <code>Churn</code> are ignored, and <code>TotalCharges</code> may be blank.</p>
        <button id="tpl" class="small">Download CSV template</button></div>
      <div><h3>2. Upload your file</h3>
        <label class="dropzone" id="drop" for="file"><strong>Choose a CSV file</strong> or drop it here<br><span class="muted small">Up to 5 MB</span></label>
        <input id="file" type="file" accept=".csv,text/csv" class="hidden"></div>
    </div>
  </div>
  <div id="out" aria-live="polite"></div>`;
  const out = root.querySelector("#out"), drop = root.querySelector("#drop"), file = root.querySelector("#file");
  root.querySelector("#tpl").addEventListener("click", () => download("churnscope_template.csv", templateCsv()));

  async function upload(f) {
    if (!f) return;
    if (!/\.csv$/i.test(f.name)) return toast("Please choose a .csv file.", "error");
    out.innerHTML = `<div class="card center"><span class="spinner"></span> Scoring ${esc(f.name)}…</div>`;
    const form = new FormData(); form.append("file", f);
    try {
      const data = await api("/api/predict/batch", { method: "POST", form });
      const rows = [...data.rows].sort((a, b) => b.churn_probability - a.churn_probability);
      let shown = SHOW;
      const errs = data.errors.length ? `<div class="card"><h3>Rows that could not be scored</h3>
        <div class="table-wrap"><table><thead><tr><th>Row</th><th>Problem</th></tr></thead><tbody>${data.errors.map((e) =>
          `<tr><td>${e.row}</td><td style="white-space:normal">${esc(Object.entries(e.errors).map(([k, v]) => `${k}: ${v}`).join("; "))}</td></tr>`).join("")}</tbody></table></div>
        ${data.errors_truncated ? `<p class="hint">Only the first 50 problems are shown.</p>` : ""}</div>` : "";
      const draw = () => {
        out.innerHTML = `${summaryHtml(data)}
          <div class="card"><div style="display:flex;justify-content:space-between;gap:1rem;flex-wrap:wrap;align-items:center">
            <h2 style="margin:0">Highest-risk customers</h2><button class="primary small" id="dl">Download scored CSV</button></div>
            ${rows.length ? tableHtml(rows, shown) : "<p class='muted'>No rows could be scored.</p>"}
            ${shown < rows.length ? `<p class="center" style="margin:.75rem 0 0"><button id="more" class="small">Show more (${rows.length - shown} left)</button></p>` : ""}</div>${errs}`;
        out.querySelector("#dl")?.addEventListener("click", () => download("churnscope_scored.csv",
          toCsv(rows.map((r) => ({ ...r, churn_probability: r.churn_probability.toFixed(4) })), ["customerID", "row", "churn_probability", "risk_tier", "predicted_churn"])));
        out.querySelector("#more")?.addEventListener("click", () => { shown += SHOW; draw(); });
      };
      draw();
    } catch (e) { out.innerHTML = errorBox(e instanceof ApiError ? e.message : "Upload failed."); }
  }
  file.addEventListener("change", () => upload(file.files[0]));
  ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("drag"); }));
  ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("drag"); }));
  drop.addEventListener("drop", (e) => upload(e.dataTransfer.files[0]));
}
