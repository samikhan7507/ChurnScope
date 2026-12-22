"""Generate docs/MODEL_CARD.md from the ACTIVE run's report, so documented numbers cannot drift.
    python -m churnscope.model_card [output_path]"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from churnscope import BACKEND_ROOT, load_config, resolve
from churnscope.registry import Registry


def render(r: dict) -> str:
    t, b, ci = r["test"], r["business"], r["test"]["ci95"]
    a = b["assumptions"]
    demo = r["data_source"] != "real"
    rng = lambda k: f"{ci[k][0]:.3f}–{ci[k][1]:.3f}"  # noqa: E731
    pc = lambda v: f"{v * 100:.1f}%"  # noqa: E731
    lines = [
        "# Model card: ChurnScope churn classifier", "",
        f"*Generated from run `{r['run_id']}` by `python -m churnscope.model_card`.*", "",
    ]
    if demo:
        lines += ["> **WARNING: this run used synthetic demo data. Do not quote these numbers.**", ""]
    lines += [
        "## Intended use",
        "Rank telecom customers by probability of leaving, so a retention team can decide whom to contact. "
        "It is a decision-support tool: a person reviews the list and chooses the action.", "",
        "**Not intended for:** automated account actions, pricing or credit decisions, or use on customers "
        "whose profile differs a lot from the training data (a single US-style telecom sample).", "",
        "## Data",
        f"Rows: train {r['n']['train']:,} · validation {r['n']['val']:,} · test {r['n']['test']:,} "
        f"(stratified). Base churn rate in the test set: {pc(t['base_rate'])}.", "",
        "## Method",
        "- Feature engineering and preprocessing are part of one sklearn pipeline (no train/serve skew).",
        "- Candidates are compared by 5-fold cross-validated ROC-AUC on the training split.",
        "- The decision threshold is chosen on the **validation** split; the test split is used once.",
        "- No class re-weighting, so probabilities stay interpretable (check the Brier score below).", "",
        "| Model | CV ROC-AUC (train) | Validation ROC-AUC |", "|---|---|---|",
    ]
    for c in r["comparison"]:
        star = " (selected)" if c["model"] == r["selected_model"] else ""
        lines.append(
            f"| {c['model']}{star} | {c['cv_roc_auc']:.4f} ± {c['cv_roc_auc_std']:.3f} | {c['val_roc_auc']:.4f} |")
    lines += [
        "", "## Performance on the held-out test set",
        f"Decision threshold **{r['threshold']['value']:.3f}** "
        f"({r['threshold']['strategy']}, fitted on validation).", "",
        "| Metric | Value | 95% bootstrap CI |", "|---|---|---|",
        f"| ROC-AUC | {t['roc_auc']:.3f} | {rng('roc_auc')} |",
        f"| PR-AUC | {t['pr_auc']:.3f} | {rng('pr_auc')} |",
        f"| Precision | {pc(t['precision'])} | {ci['precision'][0] * 100:.1f}–{ci['precision'][1] * 100:.1f}% |",
        f"| Recall | {pc(t['recall'])} | {ci['recall'][0] * 100:.1f}–{ci['recall'][1] * 100:.1f}% |",
        f"| F1 | {t['f1']:.3f} | {rng('f1')} |",
        f"| Brier score | {t['brier']:.3f} | |",
        f"| Customers flagged | {pc(t['flagged_rate'])} | |", "",
        f"Top 10% of customers by risk contain {pc(r['lift'][0]['capture_rate'])} of churners "
        f"({r['lift'][0]['lift']:.1f}× lift); top 20% contain {pc(r['lift'][1]['capture_rate'])}.", "",
        "## Business value (illustrative assumptions)",
        f"Success rate {a['retention_success_rate']:.0%}, cost per contact ${a['offer_cost']:.0f}, "
        f"{a['expected_lifetime_months']} months of the customer's own monthly charge kept when saved.", "",
        f"| Strategy | Net benefit on test set |", "|---|---|",
        f"| Use the model (threshold above) | ${b['net_benefit_model']:,.0f} |",
        f"| Contact everyone | ${b['net_benefit_contact_everyone']:,.0f} |",
        "| Contact nobody | $0 |", "",
        "These are assumptions, not measurements: with a very cheap offer, contacting everyone becomes "
        "competitive. The web app lets you vary all of them.", "",
        "## Fairness slices (test set)", "| Group | Value | n | Actual churn | Flagged | Precision | Recall |",
        "|---|---|---|---|---|---|---|",
    ]
    for f in r["fairness"]:
        lines.append(
            f"| {f['group']} | {f['value']} | {f['n']} | {pc(f['churn_rate'])} | {pc(f['flagged_rate'])} | "
            f"{pc(f['precision'])} | {pc(f['recall'])} |")
    lines += [
        "", "Differences in *flagged* rate partly reflect real differences in churn between groups. "
        "Review gaps before acting; gender and age are not used to decide who receives a retention offer.", "",
        "## Limitations",
        "- One public sample dataset; not validated on your customers or any other period.",
        "- Static snapshot: no drift monitoring or scheduled retraining yet.",
        "- Per-customer explanations are what-if estimates against a background sample: associative, not causal.",
        "- Business figures depend entirely on the assumptions above.", "",
    ]
    return "\n".join(lines)


def main() -> None:
    cfg = load_config()
    active = Registry(resolve(cfg["paths"]["registry"])).active()
    if not active:
        sys.exit("No active model. Train one first: python -m churnscope.train")
    report = json.loads((resolve(cfg["paths"]["model_dir"]) / active["run_id"] / "report.json").read_text())
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else BACKEND_ROOT.parent / "docs" / "MODEL_CARD.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(report))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
