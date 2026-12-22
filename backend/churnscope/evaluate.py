"""Evaluation: threshold selection (validation only), honest metrics, calibration, lift,
business value with configurable assumptions, fairness slices and bootstrap CIs."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, brier_score_loss, precision_recall_curve,
    roc_auc_score, roc_curve,
)


def metrics_at(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    flag = p >= thr
    tp = int((flag & (y == 1)).sum())
    fp = int((flag & (y == 0)).sum())
    fn = int((~flag & (y == 1)).sum())
    tn = int((~flag & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {
        "precision": prec, "recall": rec, "f1": f1, "flagged_rate": float(flag.mean()),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def net_benefit(y: np.ndarray, flag: np.ndarray, monthly: np.ndarray, biz: dict) -> float:
    """Value of contacting the flagged customers. Per flagged customer: -offer_cost, plus
    success_rate * that customer's own monthly charge * lifetime months if they were a real churner."""
    saved = flag & (y == 1)
    gain = (monthly[saved] * biz["retention_success_rate"] * biz["expected_lifetime_months"]).sum()
    return float(gain - flag.sum() * biz["offer_cost"])


def choose_threshold(y, p, monthly, strategy: str, biz: dict) -> float:
    """Pick the decision threshold. Callers must pass VALIDATION data, never the test set."""
    grid = np.unique(np.round(np.quantile(p, np.linspace(0.0, 0.99, 200)), 4))
    grid = grid[grid > 0]
    if strategy == "f1":
        scores = [metrics_at(y, p, t)["f1"] for t in grid]
    elif strategy == "net_benefit":
        scores = [net_benefit(y, p >= t, monthly, biz) for t in grid]
    else:
        raise ValueError(f"Unknown threshold strategy: {strategy}")
    return float(grid[int(np.argmax(scores))])


def business_report(y, p, monthly, thr: float, biz: dict, sens: dict) -> dict:
    flag = p >= thr
    model = net_benefit(y, flag, monthly, biz)
    contact_all = net_benefit(y, np.ones_like(flag, dtype=bool), monthly, biz)
    grid = []
    for rate in sens["retention_success_rate"]:
        row = {"retention_success_rate": rate}
        for cost in sens["offer_cost"]:
            b = {**biz, "retention_success_rate": rate, "offer_cost": cost}
            row[f"cost_{cost}"] = round(net_benefit(y, flag, monthly, b), 2)
        grid.append(row)
    return {
        "assumptions": biz,
        "net_benefit_model": round(model, 2),
        "net_benefit_contact_everyone": round(contact_all, 2),
        "net_benefit_contact_nobody": 0.0,
        "model_beats_contact_everyone": bool(model > contact_all),
        "model_beats_contact_nobody": bool(model > 0),
        "contacted": int(flag.sum()),
        "sensitivity": grid,
    }


def bootstrap_ci(y, p, thr: float, n: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    keys = ["roc_auc", "pr_auc", "precision", "recall", "f1"]
    draws: dict[str, list[float]] = {k: [] for k in keys}
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        m = metrics_at(y[idx], p[idx], thr)
        draws["roc_auc"].append(roc_auc_score(y[idx], p[idx]))
        draws["pr_auc"].append(average_precision_score(y[idx], p[idx]))
        for k in ("precision", "recall", "f1"):
            draws[k].append(m[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in draws.items()}


def calibration_table(y, p, bins: int = 10) -> list[dict]:
    df = pd.DataFrame({"y": y, "p": p})
    df["bin"] = pd.qcut(df["p"], bins, duplicates="drop")
    g = df.groupby("bin", observed=True).agg(mean_pred=("p", "mean"), frac_pos=("y", "mean"), n=("y", "size"))
    return [{k: float(v) for k, v in r.items()} for r in g.to_dict("records")]


def lift_table(y, p) -> list[dict]:
    order = np.argsort(-p)
    ys = y[order]
    n, total = len(ys), ys.sum()
    out = []
    for d in range(1, 11):
        k = int(round(n * d / 10))
        captured = ys[:k].sum()
        out.append({
            "top_pct": d * 10,
            "capture_rate": float(captured / total),
            "lift": float((captured / k) / (total / n)),
        })
    return out


def curves(y, p, points: int = 80) -> dict:
    fpr, tpr, _ = roc_curve(y, p)
    prec, rec, _ = precision_recall_curve(y, p)

    def thin(a, b):
        idx = np.linspace(0, len(a) - 1, min(points, len(a))).astype(int)
        return [float(a[i]) for i in idx], [float(b[i]) for i in idx]

    fx, fy = thin(fpr, tpr)
    px, py = thin(rec, prec)
    return {"roc": {"fpr": fx, "tpr": fy}, "pr": {"recall": px, "precision": py}}


def fairness_slices(X: pd.DataFrame, y, p, thr: float, groups: list[str]) -> list[dict]:
    rows = []
    for g in groups:
        for val, idx in X.groupby(g).groups.items():
            pos = X.index.get_indexer(idx)
            m = metrics_at(y[pos], p[pos], thr)
            rows.append({
                "group": g, "value": str(val), "n": int(len(pos)),
                "churn_rate": float(y[pos].mean()), "flagged_rate": m["flagged_rate"],
                "precision": m["precision"], "recall": m["recall"],
            })
    return rows


def headline(y, p, thr: float, ci: dict) -> dict:
    m = metrics_at(y, p, thr)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "base_rate": float(y.mean()),
        **m,
        "ci95": ci,
    }
