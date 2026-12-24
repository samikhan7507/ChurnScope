// Pure helpers (no DOM access) so they can be unit-tested in Node.

export function esc(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}

export const pct = (x, digits = 0) =>
  x === null || x === undefined || Number.isNaN(x) ? "–" : `${(x * 100).toFixed(digits)}%`;

export function money(x) {
  if (x === null || x === undefined || Number.isNaN(x)) return "–";
  const s = Math.abs(Math.round(x)).toLocaleString("en-US");
  return `${x < 0 ? "-" : ""}$${s}`;
}

export const num = (x, d = 3) => (x === null || x === undefined ? "–" : Number(x).toFixed(d));

// ---- CSV -------------------------------------------------------------------------------------
// Cells that start with = + - @ can run as formulas when opened in Excel/Sheets: neutralise them.
export function csvCell(v) {
  let s = v === null || v === undefined ? "" : String(v);
  if (/^[=+\-@\t\r]/.test(s)) s = `'${s}`;
  return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

export function toCsv(rows, columns) {
  const head = columns.map(csvCell).join(",");
  return [head, ...rows.map((r) => columns.map((c) => csvCell(r[c])).join(","))].join("\n");
}

// ---- Threshold / business maths (mirrors churnscope/evaluate.py) ----------------------------
// scores = { y: [0|1], p: [prob], monthly: [charge] }
export function thresholdMetrics(scores, thr, biz) {
  const { y, p, monthly } = scores;
  let tp = 0, fp = 0, fn = 0, tn = 0, gain = 0, allGain = 0;
  for (let i = 0; i < y.length; i++) {
    const flag = p[i] >= thr;
    const saved = y[i] === 1 ? monthly[i] * biz.retention_success_rate * biz.expected_lifetime_months : 0;
    allGain += saved;
    if (flag && y[i] === 1) { tp++; gain += saved; }
    else if (flag) fp++;
    else if (y[i] === 1) fn++;
    else tn++;
  }
  const flagged = tp + fp;
  const precision = flagged ? tp / flagged : 0;
  const recall = tp + fn ? tp / (tp + fn) : 0;
  return {
    flagged, flaggedRate: flagged / y.length, tp, fp, fn, tn, precision, recall,
    f1: precision + recall ? (2 * precision * recall) / (precision + recall) : 0,
    netBenefit: gain - flagged * biz.offer_cost,
    contactAll: allGain - y.length * biz.offer_cost,
  };
}

export function netBenefitCurve(scores, biz, steps = 60) {
  const pts = [];
  for (let i = 0; i <= steps; i++) {
    const t = 0.02 + (0.9 * i) / steps;
    pts.push({ x: t, y: thresholdMetrics(scores, t, biz).netBenefit });
  }
  return pts;
}

// ---- SVG charts ------------------------------------------------------------------------------
const niceTicks = (lo, hi, n = 4) => Array.from({ length: n + 1 }, (_, i) => lo + ((hi - lo) * i) / n);

/** series: [{points:[{x,y}], color, label}]. Returns an SVG string (all text escaped). */
export function svgLine({ series, xDomain = [0, 1], yDomain = [0, 1], xLabel = "", yLabel = "",
  diagonal = false, marker = null, width = 420, height = 300, yFormat = (v) => v.toFixed(2),
  xFormat = (v) => v.toFixed(2) }) {
  const m = { l: 58, r: 14, t: 12, b: 44 };
  const w = width - m.l - m.r, h = height - m.t - m.b;
  const X = (v) => m.l + ((v - xDomain[0]) / (xDomain[1] - xDomain[0])) * w;
  const Y = (v) => m.t + h - ((v - yDomain[0]) / (yDomain[1] - yDomain[0])) * h;
  const grid = niceTicks(yDomain[0], yDomain[1]).map((v) =>
    `<line x1="${m.l}" x2="${m.l + w}" y1="${Y(v)}" y2="${Y(v)}" stroke="#e6ede4"/>` +
    `<text x="${m.l - 8}" y="${Y(v) + 4}" text-anchor="end" font-size="11" fill="#627267">${esc(yFormat(v))}</text>`).join("");
  const xt = niceTicks(xDomain[0], xDomain[1]).map((v) =>
    `<text x="${X(v)}" y="${m.t + h + 18}" text-anchor="middle" font-size="11" fill="#627267">${esc(xFormat(v))}</text>`).join("");
  const diag = diagonal
    ? `<line x1="${X(xDomain[0])}" y1="${Y(yDomain[0])}" x2="${X(xDomain[1])}" y2="${Y(yDomain[1])}" stroke="#b9c7bb" stroke-dasharray="5 4"/>` : "";
  const lines = series.map((s) =>
    `<polyline fill="none" stroke="${esc(s.color)}" stroke-width="2.5" stroke-linejoin="round" points="${
      s.points.map((p) => `${X(p.x).toFixed(1)},${Y(p.y).toFixed(1)}`).join(" ")}"/>`).join("");
  const mk = marker
    ? `<line x1="${X(marker.x)}" x2="${X(marker.x)}" y1="${m.t}" y2="${m.t + h}" stroke="#2f8f6b" stroke-dasharray="4 3"/>` +
      (marker.y !== undefined ? `<circle cx="${X(marker.x)}" cy="${Y(marker.y)}" r="5" fill="#2f8f6b"/>` : "") : "";
  return `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(yLabel)} versus ${esc(xLabel)}" class="chart">` +
    `${grid}${diag}${lines}${mk}${xt}` +
    `<text x="${m.l + w / 2}" y="${height - 6}" text-anchor="middle" font-size="12" fill="#46564c">${esc(xLabel)}</text>` +
    `<text transform="translate(14 ${m.t + h / 2}) rotate(-90)" text-anchor="middle" font-size="12" fill="#46564c">${esc(yLabel)}</text></svg>`;
}

// ---- Domain labels ---------------------------------------------------------------------------
export const LABELS = {
  gender: "Gender", SeniorCitizen: "Senior citizen", Partner: "Has partner", Dependents: "Has dependents",
  tenure: "Months with company", Contract: "Contract type", PaperlessBilling: "Paperless billing",
  PaymentMethod: "Payment method", PhoneService: "Phone service", MultipleLines: "Multiple phone lines",
  InternetService: "Internet service", OnlineSecurity: "Online security", OnlineBackup: "Online backup",
  DeviceProtection: "Device protection", TechSupport: "Tech support", StreamingTV: "Streaming TV",
  StreamingMovies: "Streaming movies", MonthlyCharges: "Monthly charge ($)", TotalCharges: "Total billed ($)",
  "Tenure & total billed": "Time as a customer (tenure & total billed)",
};
export const label = (k) => LABELS[k] || k;

export const TIER_CLASS = { Low: "tier-low", Medium: "tier-medium", High: "tier-high", Critical: "tier-critical" };
export const tierClass = (t) => TIER_CLASS[t] || "tier-low";

export const SAMPLES = {
  likelyLeave: {
    gender: "Female", SeniorCitizen: "0", Partner: "No", Dependents: "No", tenure: 2,
    Contract: "Month-to-month", PaperlessBilling: "Yes", PaymentMethod: "Electronic check",
    PhoneService: "Yes", MultipleLines: "No", InternetService: "Fiber optic", OnlineSecurity: "No",
    OnlineBackup: "No", DeviceProtection: "No", TechSupport: "No", StreamingTV: "No", StreamingMovies: "No",
    MonthlyCharges: 79.7, TotalCharges: 159.4,
  },
  likelyStay: {
    gender: "Male", SeniorCitizen: "0", Partner: "Yes", Dependents: "Yes", tenure: 60,
    Contract: "Two year", PaperlessBilling: "No", PaymentMethod: "Bank transfer (automatic)",
    PhoneService: "Yes", MultipleLines: "Yes", InternetService: "DSL", OnlineSecurity: "Yes",
    OnlineBackup: "Yes", DeviceProtection: "Yes", TechSupport: "Yes", StreamingTV: "No", StreamingMovies: "No",
    MonthlyCharges: 70.4, TotalCharges: 4224,
  },
};

export const CSV_COLUMNS = ["customerID", "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
  "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
  "TechSupport", "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
  "MonthlyCharges", "TotalCharges"];

export function templateCsv() {
  return toCsv([{ customerID: "EXAMPLE-001", ...SAMPLES.likelyLeave },
    { customerID: "EXAMPLE-002", ...SAMPLES.likelyStay }], CSV_COLUMNS);
}

export function initials(nameOrEmail) {
  const parts = String(nameOrEmail || "?").split(/[\s@._-]+/).filter(Boolean);
  return ((parts[0]?.[0] || "?") + (parts[1]?.[0] || "")).toUpperCase();
}

// ---- Friendly option text and plain-language hints (what the form shows) -----------------------
export const OPTION_LABELS = {
  Contract: { "Month-to-month": "Month-to-month", "One year": "1 year", "Two year": "2 years" },
  InternetService: { "DSL": "DSL", "Fiber optic": "Fiber", "No": "None" },
  PaymentMethod: { "Electronic check": "Electronic check", "Mailed check": "Mailed check",
    "Bank transfer (automatic)": "Bank transfer (auto)", "Credit card (automatic)": "Credit card (auto)" },
  SeniorCitizen: { "0": "No", "1": "Yes" },
};
export const optionLabel = (field, value) => (OPTION_LABELS[field] && OPTION_LABELS[field][value]) || value;

export const HINTS = {
  SeniorCitizen: "65 or older", tenure: "How long they have been a customer",
  Contract: "Customers on short contracts leave more often", MonthlyCharges: "What they pay each month",
  TotalCharges: "Fills in by itself (months x monthly charge). Change it only if you know the real total", PaymentMethod: "How the bill is paid",
  MultipleLines: "More than one phone line", InternetService: "Type of home internet",
};
