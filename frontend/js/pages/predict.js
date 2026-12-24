import { api, ApiError } from "../api.js";
import { busy, icon, toast } from "../ui.js";
import { esc, HINTS, label, optionLabel, pct, SAMPLES, tierClass } from "../helpers.js";

const SECTIONS = [
  { title: "About the customer", sub: "A few basic details",
    fields: ["gender", "SeniorCitizen", "Partner", "Dependents"] },
  { title: "Their plan and bill", sub: "Contract, payment and charges",
    fields: ["Contract", "tenure", "MonthlyCharges", "TotalCharges", "PaperlessBilling", "PaymentMethod"] },
  { title: "Services they use", sub: "Phone and internet",
    fields: ["PhoneService", "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
      "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"] },
];
const NET_ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"];
const AUTO_ONLY = new Set(["No internet service", "No phone service"]);
const WIDE = new Set(["Contract", "PaymentMethod", "InternetService"]);
const TIER_COLOR = { Low: "#3aa56f", Medium: "#e0a526", High: "#e0762b", Critical: "#d4495a" };
const NUMBER_FIELDS = {
  tenure: { unit: "months", attrs: 'min="0" max="120" step="1" inputmode="numeric" placeholder="e.g. 12"' },
  MonthlyCharges: { unit: "$ / month", attrs: 'min="0" max="500" step="0.01" inputmode="decimal" placeholder="e.g. 70.50"' },
  TotalCharges: { unit: "$ total", attrs: 'min="0" max="50000" step="0.01" inputmode="decimal" placeholder="automatic"' },
};

function control(name, allowed) {
  if (NUMBER_FIELDS[name]) {
    const n = NUMBER_FIELDS[name];
    return `<div class="input-unit"><input id="f-${name}" name="${name}" type="number" ${n.attrs}><span>${n.unit}</span></div>`;
  }
  const opts = allowed[name] || [];
  if (name === "PaymentMethod") {
    return `<select id="f-${name}" name="${name}">${opts.map((v) => `<option value="${esc(v)}">${esc(v)}</option>`).join("")}</select>`;
  }
  return `<div class="seg" role="radiogroup" aria-labelledby="l-${name}">${opts.map((v) =>
    `<label class="seg-opt ${AUTO_ONLY.has(v) ? "auto-only" : ""}"><input type="radio" name="${name}" value="${esc(v)}"><span>${esc(optionLabel(name, v))}</span></label>`).join("")}</div>`;
}

function fieldHtml(name, allowed) {
  const isInput = NUMBER_FIELDS[name] || name === "PaymentMethod";
  const lab = isInput ? `<label id="l-${name}" for="f-${name}">${esc(label(name))}</label>` : `<span class="lbl" id="l-${name}">${esc(label(name))}</span>`;
  const hint = HINTS[name] ? `<div class="hint">${esc(HINTS[name])}</div>` : "";
  return `<div class="field ${WIDE.has(name) ? "wide" : ""}" data-f="${name}">${lab}${control(name, allowed)}${hint}<div class="msg"></div></div>`;
}

function gauge(p, tier) {
  const C = 2 * Math.PI * 70, color = TIER_COLOR[tier] || "#2f8f6b";
  return `<svg class="gauge" viewBox="0 0 170 170" role="img" aria-label="Churn risk ${pct(p)}">
    <circle cx="85" cy="85" r="70" fill="none" stroke="#eaf1e8" stroke-width="15"/>
    <circle cx="85" cy="85" r="70" fill="none" stroke="${color}" stroke-width="15" stroke-linecap="round"
      stroke-dasharray="${(p * C).toFixed(1)} ${C.toFixed(1)}" transform="rotate(-90 85 85)"/>
    <text x="85" y="90" text-anchor="middle" font-size="36" font-weight="800" fill="#1f2d26">${pct(p)}</text>
    <text x="85" y="112" text-anchor="middle" font-size="12" fill="#627267">chance of leaving</text></svg>`;
}

function fmtValue(feature, value) {
  if (feature === "SeniorCitizen") return value === "1" ? "Yes" : "No";
  if (feature === "Tenure & total billed") {
    const [t, total] = String(value).split(", ");
    return `${t} months · $${Number(total).toLocaleString("en-US")} billed so far`;
  }
  if (feature === "MonthlyCharges") return `$${value} per month`;
  return optionLabel(feature, value);
}

function drivers(list) {
  let shown = list.filter((d) => Math.round(Math.abs(d.effect) * 100) >= 1);
  if (shown.length < 3) shown = list.slice(0, 3);
  const top = shown.slice(0, 6), max = Math.max(...top.map((d) => Math.abs(d.effect)), 0.001);
  return top.map((d) => {
    const up = d.effect > 0, w = (Math.abs(d.effect) / max) * 50;
    return `<div class="driver"><div><div class="name">${esc(label(d.feature))}</div><div class="val">${esc(fmtValue(d.feature, d.value))}</div></div>
      <div class="diverge" title="${up ? "Raises" : "Lowers"} the risk"><div class="bar ${up ? "up" : "down"}" style="width:${w.toFixed(1)}%"></div></div>
      <div class="effect ${up ? "up" : "down"}">${up ? "+" : "−"}${Math.abs(d.effect * 100).toFixed(0)} pts</div></div>`;
  }).join("");
}

function resultHtml(res) {
  const flagged = res.predicted_churn;
  const per100 = Math.round(res.churn_probability * 100);
  const verdict = flagged ? `Worth a closer look: above the ${pct(res.threshold)} line we use to flag customers.`
    : `Not flagged: below the ${pct(res.threshold)} line we use to flag customers.`;
  const actions = res.suggested_actions.length
    ? `<h3 style="margin-top:1.2rem">What you could do</h3><ul class="actions-list">${res.suggested_actions.map((a) => `<li>${esc(a)}</li>`).join("")}</ul>
       <p class="hint">Simple suggestions based on this customer's details, not produced by the model.</p>` : "";
  const warn = (res.warnings || []).map((w) => `<div class="banner" role="alert">${esc(w)}</div>`).join("");
  return `${warn}${gauge(res.churn_probability, res.risk_tier)}
    <p class="plain">About <strong>${per100} in 100</strong> customers like this one leave.</p>
    <div class="center"><span class="badge ${tierClass(res.risk_tier)}">${esc(res.risk_tier)} risk</span></div>
    <p class="verdict">${esc(verdict)}</p>
    <h3>Why this score</h3>
    <p class="hint" style="margin-top:-.2rem">Compared with a typical customer, how many points each detail adds to or takes off the risk. <span style="color:#a8202f">Red</span> raises it, <span style="color:#1f7a47">green</span> lowers it.</p>
    ${drivers(res.drivers)}${actions}`;
}

const EMPTY = `<div class="empty"><svg class="big" viewBox="0 0 96 96" aria-hidden="true"><circle cx="48" cy="48" r="38" fill="none" stroke="#e2eae0" stroke-width="10"/><path d="M48 10a38 38 0 0134 20" fill="none" stroke="#f0903f" stroke-width="10" stroke-linecap="round"/><circle cx="48" cy="48" r="5" fill="#2f8f6b"/></svg>
  <p><strong>Your result will appear here</strong></p><p>The form already holds an example customer. Press <em>Predict churn risk</em>, or change the details first.</p></div>`;

export async function renderPredict(root, { config }) {
  const allowed = config.schema.allowed;
  root.innerHTML = `
  <div class="page-head"><h1>Predict churn risk</h1><p class="muted">Describe one customer and see how likely they are to leave, and why.</p></div>
  <div class="steps" aria-hidden="true"><span><b>1</b> Fill in the details</span><span><b>2</b> Press Predict</span><span><b>3</b> Read the result</span></div>
  <div class="split">
    <form id="form" novalidate>
      <div class="quick"><span class="lead">Try an example:</span>
        <button type="button" class="warm small" id="ex-leave">Likely to leave</button>
        <button type="button" class="small" id="ex-stay">Likely to stay</button>
        <button type="button" class="link small" id="reset">Clear</button></div>
      ${SECTIONS.map((s, i) => `<section class="card"><div class="card-head"><span class="num-badge">${i + 1}</span><div><h2>${esc(s.title)}</h2><p>${esc(s.sub)}</p></div></div>
        <div class="fields">${s.fields.map((n) => fieldHtml(n, allowed)).join("")}</div></section>`).join("")}
      <div class="submit-bar"><button class="primary" type="submit" id="go">${icon("predict")} Predict churn risk</button></div>
    </form>
    <aside class="card sticky" id="result" aria-live="polite">${EMPTY}</aside>
  </div>`;
  const form = root.querySelector("#form"), result = root.querySelector("#result");
  const ctl = (n) => form.elements[n];
  const each = (n, fn) => { const c = ctl(n); (c instanceof RadioNodeList ? [...c] : [c]).forEach(fn); };
  const getVal = (n) => ctl(n).value;

  // "Total billed" follows months x monthly charge until the user types their own figure
  let totalTouched = false;
  const syncTotal = () => {
    if (totalTouched || getVal("tenure") === "" || getVal("MonthlyCharges") === "") return;
    const t = Number(getVal("tenure")), m = Number(getVal("MonthlyCharges"));
    if (t >= 0 && m > 0) ctl("TotalCharges").value = String(Math.round(t * m * 100) / 100);
  };
  ctl("TotalCharges").addEventListener("input", () => { totalTouched = true; });
  ["tenure", "MonthlyCharges"].forEach((n) => ctl(n).addEventListener("input", syncTotal));

  function syncDependencies() {
    const noNet = getVal("InternetService") === "No", noPhone = getVal("PhoneService") === "No";
    for (const n of NET_ADDONS) {
      if (noNet) { ctl(n).value = "No internet service"; each(n, (e) => { e.disabled = true; }); }
      else { each(n, (e) => { e.disabled = false; }); if (getVal(n) === "No internet service" || !getVal(n)) ctl(n).value = "No"; }
    }
    if (noPhone) { ctl("MultipleLines").value = "No phone service"; each("MultipleLines", (e) => { e.disabled = true; }); }
    else { each("MultipleLines", (e) => { e.disabled = false; }); if (getVal("MultipleLines") === "No phone service" || !getVal("MultipleLines")) ctl("MultipleLines").value = "No"; }
  }
  function clearErrors() { form.querySelectorAll(".field").forEach((f) => { f.classList.remove("error"); f.querySelector(".msg").textContent = ""; }); }
  function fill(sample) {
    for (const [k, v] of Object.entries(sample)) if (ctl(k)) ctl(k).value = v;
    totalTouched = false;
    syncDependencies(); clearErrors();
  }
  function showErrors(fields) {
    clearErrors(); let first = null;
    for (const [k, msg] of Object.entries(fields)) {
      const f = form.querySelector(`[data-f="${k}"]`); if (!f) continue;
      f.classList.add("error"); f.querySelector(".msg").textContent = msg[0].toUpperCase() + msg.slice(1); first ||= f;
    }
    if (first) { first.scrollIntoView({ behavior: "smooth", block: "center" }); first.querySelector("input,select")?.focus({ preventScroll: true }); }
  }

  form.addEventListener("change", (e) => { if (["InternetService", "PhoneService"].includes(e.target.name)) syncDependencies(); });
  root.querySelector("#ex-leave").addEventListener("click", () => fill(SAMPLES.likelyLeave));
  root.querySelector("#ex-stay").addEventListener("click", () => fill(SAMPLES.likelyStay));
  root.querySelector("#reset").addEventListener("click", () => {
    form.reset(); form.querySelectorAll('input[type=radio]').forEach((r) => { r.checked = false; });
    for (const n of Object.keys(allowed)) { if (ctl(n) instanceof RadioNodeList) ctl(n).value = allowed[n][0]; }
    syncDependencies(); clearErrors(); result.innerHTML = EMPTY;
    form.querySelectorAll('input[type=number]').forEach((i) => { i.value = ""; });
    totalTouched = false;
  });
  fill(SAMPLES.likelyLeave);

  form.addEventListener("submit", async (ev) => {
    ev.preventDefault(); clearErrors();
    const payload = {};
    for (const el of form.elements) {
      if (!el.name || payload[el.name] !== undefined) continue;
      const v = getVal(el.name); if (v !== "") payload[el.name] = v;
    }
    const btn = root.querySelector("#go");
    busy(btn, true, "Predicting…");
    try {
      const res = await api("/api/predict", { method: "POST", json: payload });
      result.innerHTML = resultHtml(res);
      if (window.matchMedia("(max-width: 960px)").matches) result.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (e) {
      if (e instanceof ApiError && e.status === 422 && e.fields) { showErrors(e.fields); toast("Please check the highlighted fields.", "error"); }
      else toast(e.message, "error");
    } finally { busy(btn, false); }
  });
}
