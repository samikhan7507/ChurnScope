import { api } from "../api.js";
import { tile } from "../ui.js";
import { esc, label, money, netBenefitCurve, num, pct, svgLine, thresholdMetrics } from "../helpers.js";

const ci = (c) => (c ? `95% CI ${num(c[0], 3)}–${num(c[1], 3)}` : "");

function comparison(r) {
  const rows = r.comparison.map((c) => `<tr><td>${esc(c.model.replaceAll("_", " "))}${c.model === r.selected_model ? ' <span class="badge tier-low">selected</span>' : ""}</td>
    <td class="num">${num(c.cv_roc_auc, 4)} ± ${num(c.cv_roc_auc_std, 3)}</td><td class="num">${num(c.val_roc_auc, 4)}</td></tr>`).join("");
  return `<table><thead><tr><th>Model</th><th class="num">Cross-validated AUC (train)</th><th class="num">Validation AUC</th></tr></thead><tbody>${rows}</tbody></table>
  <p class="hint">Chosen by cross-validation on the training split. The test set is only used once, for the numbers at the top of this page.</p>`;
}

function barlist(items, fmt) {
  const max = Math.max(...items.map((i) => i.value), 0.0001);
  return `<div class="barlist">${items.map((i) => `<div class="row"><span>${esc(i.label)}</span>
    <div class="track"><div class="fill" style="width:${(Math.max(i.value, 0) / max) * 100}%"></div></div><span class="small muted">${esc(fmt(i.value))}</span></div>`).join("")}</div>`;
}

function fairness(r) {
  const rows = r.fairness.map((f) => `<tr><td>${esc(label(f.group))}</td><td>${esc(f.group === "SeniorCitizen" ? (f.value === "1" ? "Yes" : "No") : f.value)}</td>
    <td class="num">${f.n}</td><td class="num">${pct(f.churn_rate)}</td><td class="num">${pct(f.flagged_rate)}</td><td class="num">${pct(f.precision)}</td><td class="num">${pct(f.recall)}</td></tr>`).join("");
  return `<div class="table-wrap"><table><thead><tr><th>Group</th><th>Value</th><th class="num">Customers</th><th class="num">Actual churn</th><th class="num">Flagged</th><th class="num">Precision</th><th class="num">Recall</th></tr></thead><tbody>${rows}</tbody></table></div>
  <p class="hint">Large gaps in "Flagged" or "Recall" between groups deserve a closer look before acting on the scores.</p>`;
}

let cache = { runId: null, report: null };  // the report is ~35 KB: fetch once per model, not on every visit

export async function renderModel(root, { config }) {
  const runId = config.model && config.model.run_id;
  const r = cache.report && cache.runId === runId ? cache.report : await api("/api/model/report");
  cache = { runId: r.run_id, report: r };
  const t = r.test, biz = r.business.assumptions, scores = r.test_scores;
  const calib = r.calibration.map((c) => ({ x: c.mean_pred, y: c.frac_pos }));
  const imp = r.feature_importance.slice(0, 10).map((f) => ({ label: label(f.feature), value: f.importance }));
  const lift10 = r.lift[0], lift20 = r.lift[1];

  root.innerHTML = `
  <div class="page-head"><h1>How good is the model?</h1>
    <p class="muted">Results on ${r.n.test.toLocaleString()} customers the model never saw during training. Model: <strong>${esc(r.selected_model.replaceAll("_", " "))}</strong> · run <code>${esc(r.run_id)}</code>.</p></div>
  <div class="grid cols-4">
    ${tile("ROC-AUC", num(t.roc_auc), ci(t.ci95.roc_auc))}
    ${tile("Catches churners (recall)", pct(t.recall), `${ci(t.ci95.recall)}`)}
    ${tile("Flagged who truly churn (precision)", pct(t.precision), `${ci(t.ci95.precision)}`)}
    ${tile("Probability error (Brier)", num(t.brier), "lower is better")}
  </div>
  <div class="card" style="margin-top:1rem"><h2>Decision threshold &amp; business value explorer</h2>
    <p class="muted">Customers scoring at or above the threshold get a retention offer. Move the sliders to see how the trade-off changes. The cost and success figures are <strong>illustrative assumptions</strong>, not measured values.</p>
    <div class="sliders">
      <div><label for="thr">Threshold: <strong id="thr-v"></strong></label><input id="thr" type="range" min="0.05" max="0.8" step="0.005"></div>
      <div><label for="succ">Offer success rate: <strong id="succ-v"></strong></label><input id="succ" type="range" min="0.05" max="0.8" step="0.05"></div>
      <div><label for="cost">Cost per contact: <strong id="cost-v"></strong></label><input id="cost" type="range" min="5" max="150" step="5"></div>
      <div><label for="life">Months of revenue kept if saved: <strong id="life-v"></strong></label><input id="life" type="range" min="3" max="36" step="1"></div>
    </div>
    <div class="grid cols-4" id="explore" style="margin-top:1rem"></div>
    <div class="grid cols-2" style="margin-top:1rem;align-items:center"><div id="nb-chart"></div><div id="nb-text" class="muted"></div></div>
  </div>
  <div class="grid cols-2">
    <div class="card"><h2>ROC curve</h2>${svgLine({ series: [{ color: "#2f8f6b", points: r.curves.roc.fpr.map((x, i) => ({ x, y: r.curves.roc.tpr[i] })) }], diagonal: true, xLabel: "False positive rate", yLabel: "True positive rate" })}
      <p class="hint">Dashed line = random guessing. Further up and left is better.</p></div>
    <div class="card"><h2>Are the probabilities honest?</h2>${svgLine({ series: [{ color: "#f0903f", points: calib }], diagonal: true, xLabel: "Predicted churn probability", yLabel: "Actual churn rate" })}
      <p class="hint">Points near the dashed line mean "30%" really means about 30% of such customers leave.</p></div>
  </div>
  <div class="grid cols-2">
    <div class="card"><h2>Finding churners efficiently</h2>
      <p>The top <strong>10%</strong> of customers by risk contain <strong>${pct(lift10.capture_rate)}</strong> of all churners (${num(lift10.lift, 1)}× better than random).
      The top <strong>20%</strong> contain <strong>${pct(lift20.capture_rate)}</strong> (${num(lift20.lift, 1)}×).</p>
      ${barlist(r.lift.map((l) => ({ label: `Top ${l.top_pct}%`, value: l.capture_rate })), (v) => pct(v))}</div>
    <div class="card"><h2>What matters most</h2>${barlist(imp, (v) => v.toFixed(3))}
      <p class="hint">Drop in AUC when that column is shuffled (permutation importance on the validation split).</p></div>
  </div>
  <div class="card"><h2>Model comparison</h2>${comparison(r)}</div>
  <div class="card"><h2>Fairness check</h2>${fairness(r)}</div>
  <div class="card"><h2>Limits to keep in mind</h2><ul class="actions-list">
    <li>Trained on one public telecom sample, so this demonstrates the method; it is not proof of results in your business.</li>
    <li>Business value depends entirely on the cost and success assumptions above.</li>
    <li>Driver explanations are what-if estimates for one customer. They show association, not cause.</li></ul></div>`;

  const $ = (id) => root.querySelector(id);
  const state = { thr: r.threshold.value, succ: biz.retention_success_rate, cost: biz.offer_cost, life: biz.expected_lifetime_months };
  $("#thr").value = state.thr; $("#succ").value = state.succ; $("#cost").value = state.cost; $("#life").value = state.life;

  function update() {
    const b = { retention_success_rate: state.succ, offer_cost: state.cost, expected_lifetime_months: state.life };
    const m = thresholdMetrics(scores, state.thr, b);
    $("#thr-v").textContent = pct(state.thr, 1); $("#succ-v").textContent = pct(state.succ);
    $("#cost-v").textContent = money(state.cost); $("#life-v").textContent = `${state.life} months`;
    $("#explore").innerHTML = tile("Customers contacted", pct(m.flaggedRate), `${m.flagged} of ${scores.y.length}`) +
      tile("Churners reached (recall)", pct(m.recall)) + tile("Precision", pct(m.precision)) +
      tile("Net benefit (model)", money(m.netBenefit), `contact everyone: ${money(m.contactAll)} · nobody: $0`);
    const curve = netBenefitCurve(scores, b);
    const ys = curve.map((p) => p.y);
    const nice = (v) => { if (v === 0) return 0; const m = 10 ** Math.floor(Math.log10(Math.abs(v))) / 2; return Math.sign(v) * Math.ceil(Math.abs(v) / m) * m; };
    const lo = Math.min(0, nice(Math.min(...ys))), hi = nice(Math.max(...ys, 1));
    $("#nb-chart").innerHTML = svgLine({ series: [{ color: "#2f8f6b", points: curve }], xDomain: [0, 1], yDomain: [lo, hi],
      marker: { x: state.thr, y: m.netBenefit }, xLabel: "Threshold", yLabel: "Net benefit ($)", yFormat: (v) => money(v), xFormat: (v) => pct(v) });
    const best = curve.reduce((a, c) => (c.y > a.y ? c : a));
    $("#nb-text").innerHTML = `With these assumptions the best threshold on this test set is about <strong>${pct(best.x, 0)}</strong> (${money(best.y)}).
      ${m.netBenefit > m.contactAll ? "The model beats contacting everyone." : "Contacting everyone would do at least as well here, so the offer is too cheap for scoring to matter."}`;
  }
  [["#thr", "thr"], ["#succ", "succ"], ["#cost", "cost"], ["#life", "life"]].forEach(([sel, k]) =>
    $(sel).addEventListener("input", (e) => { state[k] = Number(e.target.value); update(); }));
  update();
}
