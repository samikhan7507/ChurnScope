"""Training entry point.

Data flow (no leakage):
  train (60%)  -> fit models, cross-validate
  val   (20%)  -> compare models, choose the decision threshold, permutation importance
  test  (20%)  -> touched ONCE for the final report
Run:  python -m churnscope.train            (real data from config)
      python -m churnscope.train --demo-data (synthetic smoke run, clearly labelled)
"""
from __future__ import annotations

import argparse
import json
import secrets
from datetime import datetime, timezone

import sklearn
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from churnscope import __version__, get_logger, load_config, resolve
from churnscope import evaluate as ev
from churnscope.data import generate_demo_data, load_dataset
from churnscope.modeling import candidate_estimators, feature_names, make_pipeline
from churnscope.predict import ChurnModel, build_reference
from churnscope.registry import Registry
from churnscope.schema import RAW_FEATURES, TARGET

log = get_logger(__name__)


def split(df, cfg):
    seed, test, val = cfg["data"]["random_state"], cfg["data"]["test_size"], cfg["data"]["val_size"]
    train_val, test_df = train_test_split(df, test_size=test, stratify=df[TARGET], random_state=seed)
    train_df, val_df = train_test_split(
        train_val, test_size=val / (1 - test), stratify=train_val[TARGET], random_state=seed
    )
    return train_df, val_df, test_df


def run(cfg: dict, demo: bool = False, data_path: str | None = None, promote: bool | None = None) -> dict:
    seed = cfg["data"]["random_state"]
    if demo:
        log.warning("DEMO DATA: synthetic rows. Metrics from this run are NOT meaningful.")
        df = generate_demo_data(5000, seed)
    else:
        df = load_dataset(resolve(data_path or cfg["data"]["raw_path"]))

    train_df, val_df, test_df = split(df, cfg)
    Xtr, ytr = train_df[RAW_FEATURES], train_df[TARGET].to_numpy()
    Xva, yva = val_df[RAW_FEATURES], val_df[TARGET].to_numpy()
    Xte, yte = test_df[RAW_FEATURES], test_df[TARGET].to_numpy()
    log.info("Split sizes: train=%d val=%d test=%d", len(Xtr), len(Xva), len(Xte))

    # 1) compare candidates: cross-validation on train, then AUC on validation
    cv = StratifiedKFold(cfg["training"]["cv_folds"], shuffle=True, random_state=seed)
    comparison, fitted = [], {}
    for name, est in candidate_estimators(cfg["training"]["candidates"], seed).items():
        pipe = make_pipeline(est)
        scores = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="roc_auc")
        pipe.fit(Xtr, ytr)
        val_auc = float(roc_auc_score(yva, pipe.predict_proba(Xva)[:, 1]))
        comparison.append({
            "model": name, "cv_roc_auc": float(scores.mean()),
            "cv_roc_auc_std": float(scores.std()), "val_roc_auc": val_auc,
        })
        fitted[name] = pipe
        log.info("%-24s cv_auc=%.4f (+/-%.4f) val_auc=%.4f", name, scores.mean(), scores.std(), val_auc)
    best = max(comparison, key=lambda r: r["cv_roc_auc"])
    pipe = fitted[best["model"]]
    log.info("Selected: %s", best["model"])

    # 2) threshold from VALIDATION only
    biz = cfg["business"]
    p_val = pipe.predict_proba(Xva)[:, 1]
    thr = ev.choose_threshold(
        yva, p_val, val_df["MonthlyCharges"].to_numpy(), cfg["threshold"]["strategy"], biz
    )

    # 3) final, one-shot evaluation on TEST
    p_te = pipe.predict_proba(Xte)[:, 1]
    monthly_te = test_df["MonthlyCharges"].to_numpy()
    ci = ev.bootstrap_ci(yte, p_te, thr, cfg["evaluation"]["bootstrap_samples"], seed)
    imp = permutation_importance(
        pipe, Xva, yva, scoring="roc_auc", n_repeats=cfg["evaluation"]["permutation_repeats"],
        random_state=seed,
    )
    importance = sorted(
        ({"feature": c, "importance": float(m), "std": float(s)}
         for c, m, s in zip(RAW_FEATURES, imp.importances_mean, imp.importances_std)),
        key=lambda d: d["importance"], reverse=True,
    )

    run_id = f"{best['model']}-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"
    report = {
        "run_id": run_id,
        "version": __version__,
        "data_source": "demo_synthetic" if demo else "real",
        "warning": "Synthetic demo data: do not quote these metrics." if demo else None,
        "n": {"train": len(Xtr), "val": len(Xva), "test": len(Xte)},
        "selected_model": best["model"],
        "comparison": comparison,
        "threshold": {"value": thr, "strategy": cfg["threshold"]["strategy"], "fit_on": "validation"},
        "test": ev.headline(yte, p_te, thr, ci),
        "calibration": ev.calibration_table(yte, p_te),
        "lift": ev.lift_table(yte, p_te),
        "curves": ev.curves(yte, p_te),
        "business": ev.business_report(yte, p_te, monthly_te, thr, biz, biz["sensitivity"]),
        "fairness": ev.fairness_slices(
            Xte.reset_index(drop=True), yte, p_te, thr, cfg["evaluation"]["fairness_groups"]
        ),
        "feature_importance": importance,
        "model_features": feature_names(pipe),
        # Compact test-set scores let the web app recompute thresholds / business value live
        "test_scores": {
            "y": [int(v) for v in yte],
            "p": [round(float(v), 4) for v in p_te],
            "monthly": [round(float(v), 2) for v in monthly_te],
        },
    }

    # 4) persist model bundle + report, then register
    out_dir = resolve(cfg["paths"]["model_dir"]) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {k: report[k] for k in ("run_id", "version", "data_source", "selected_model", "threshold")}
    meta["sklearn_version"] = sklearn.__version__
    meta["trained_at"] = datetime.now(timezone.utc).isoformat()
    ChurnModel(pipe, thr, meta, build_reference(Xtr)).save(out_dir / "model.joblib")
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    Registry(resolve(cfg["paths"]["registry"])).register(
        {
            "run_id": run_id, "algorithm": best["model"], "data_source": report["data_source"],
            "cv_roc_auc": best["cv_roc_auc"], "val_roc_auc": best["val_roc_auc"],
            "test_roc_auc": report["test"]["roc_auc"], "path": f"{run_id}/model.joblib",
        },
        promote=promote,
    )
    return report


def summarize(r: dict) -> str:
    t, b = r["test"], r["business"]
    lines = [
        f"\nRun {r['run_id']}  [{r['data_source']}]",
        f"Model: {r['selected_model']}   threshold={r['threshold']['value']:.3f} "
        f"({r['threshold']['strategy']}, fit on validation)",
        f"TEST  ROC-AUC {t['roc_auc']:.3f} [{t['ci95']['roc_auc'][0]:.3f}-{t['ci95']['roc_auc'][1]:.3f}]  "
        f"PR-AUC {t['pr_auc']:.3f}  Brier {t['brier']:.3f}",
        f"      precision {t['precision']:.3f}  recall {t['recall']:.3f}  F1 {t['f1']:.3f}  "
        f"flagged {t['flagged_rate']:.1%}  (base churn rate {t['base_rate']:.1%})",
        f"Business (assumptions in config): model {b['net_benefit_model']:+,.0f}  vs contact-everyone "
        f"{b['net_benefit_contact_everyone']:+,.0f}  vs nobody 0",
    ]
    if r["warning"]:
        lines.append("!! " + r["warning"])
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train ChurnScope")
    ap.add_argument("--config")
    ap.add_argument("--data", help="CSV/parquet path (default: config data.raw_path)")
    ap.add_argument("--demo-data", action="store_true", help="synthetic smoke run")
    ap.add_argument("--promote", dest="promote", action="store_true", default=None)
    ap.add_argument("--no-promote", dest="promote", action="store_false")
    args = ap.parse_args()
    print(summarize(run(load_config(args.config), args.demo_data, args.data, args.promote)))


if __name__ == "__main__":
    main()
