import test from "node:test";
import assert from "node:assert/strict";
import { esc, pct, money, csvCell, toCsv, thresholdMetrics, netBenefitCurve, svgLine,
  templateCsv, initials, tierClass } from "../js/helpers.js";

test("esc neutralises HTML and quotes", () => {
  assert.equal(esc(`<img src=x onerror="a('b')">&`), "&lt;img src=x onerror=&quot;a(&#39;b&#39;)&quot;&gt;&amp;");
  assert.equal(esc(null), "");
});

test("formatters", () => {
  assert.equal(pct(0.4567), "46%");
  assert.equal(pct(0.4567, 1), "45.7%");
  assert.equal(pct(undefined), "–");
  assert.equal(money(1234.5), "$1,235");
  assert.equal(money(-813), "-$813");
});

test("csvCell blocks spreadsheet formula injection and quotes properly", () => {
  assert.equal(csvCell("=HYPERLINK(\"http://evil\")"), "\"'=HYPERLINK(\"\"http://evil\"\")\"");
  assert.equal(csvCell("+1"), "'+1");
  assert.equal(csvCell("@SUM(A1)"), "'@SUM(A1)");
  assert.equal(csvCell("a,b"), "\"a,b\"");
  assert.equal(csvCell("plain"), "plain");
  assert.equal(csvCell(0.5), "0.5");
});

test("toCsv writes header and rows", () => {
  assert.equal(toCsv([{ a: 1, b: "x,y" }], ["a", "b"]), "a,b\n1,\"x,y\"");
});

const scores = { y: [1, 1, 0, 0], p: [0.9, 0.4, 0.6, 0.1], monthly: [100, 100, 50, 50] };
const biz = { retention_success_rate: 0.3, offer_cost: 20, expected_lifetime_months: 12 };

test("thresholdMetrics matches the hand-computed Python test case", () => {
  const m = thresholdMetrics(scores, 0.5, biz);
  assert.deepEqual([m.tp, m.fp, m.fn, m.tn], [1, 1, 1, 1]);
  // saved: 100*0.3*12 = 360 ; 2 contacts * 20 = 40  => 320
  assert.equal(m.netBenefit, 320);
  assert.equal(m.precision, 0.5);
  assert.equal(m.recall, 0.5);
  // contact everyone: (360+360) - 4*20 = 640
  assert.equal(m.contactAll, 640);
});

test("thresholdMetrics handles nobody flagged", () => {
  const m = thresholdMetrics(scores, 2, biz);
  assert.equal(m.flagged, 0);
  assert.equal(m.precision, 0);
  assert.equal(m.netBenefit, 0);
});

test("netBenefitCurve spans thresholds", () => {
  const c = netBenefitCurve(scores, biz, 10);
  assert.equal(c.length, 11);
  assert.ok(c[0].x < c[10].x);
});

test("svgLine escapes labels and renders paths", () => {
  const svg = svgLine({ series: [{ color: "#000", points: [{ x: 0, y: 0 }, { x: 1, y: 1 }] }],
    xLabel: "<script>", yLabel: "y" });
  assert.ok(!svg.includes("<script>"));
  assert.ok(svg.includes("polyline"));
});

test("templateCsv has header and two example rows", () => {
  const lines = templateCsv().split("\n");
  assert.equal(lines.length, 3);
  assert.ok(lines[0].startsWith("customerID,gender"));
});

test("small helpers", () => {
  assert.equal(initials("sami khan"), "SK");
  assert.equal(initials("someone@example.com"), "SE");
  assert.equal(tierClass("Critical"), "tier-critical");
  assert.equal(tierClass("???"), "tier-low");
});
