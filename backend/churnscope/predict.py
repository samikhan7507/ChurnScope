"""Serving wrapper: one object bundling pipeline + threshold + metadata + explanation references."""
from __future__ import annotations

import joblib
import pandas as pd

from churnscope.data import clean_features, validate
from churnscope.schema import ALLOWED, RAW_FEATURES

# Features that only make sense changed together when asking "what drives this score?"
EXPLAIN_GROUPS = {"Tenure & total billed": ["tenure", "TotalCharges"]}
TIERS = ["Low", "Medium", "High", "Critical"]


class ChurnModel:
    def __init__(self, pipeline, threshold: float, metadata: dict, reference: dict):
        self.pipeline = pipeline
        self.threshold = float(threshold)
        self.metadata = metadata
        self.reference = reference  # background sample of training customers (DataFrame)

    # ---- helpers -------------------------------------------------------------------------
    def risk_tier(self, p: float) -> str:
        """Tiers are anchored to the decision threshold, so a 'Low' tier is never flagged churn."""
        if p < self.threshold:
            return "Low"
        span = (1.0 - self.threshold) / 3.0
        return TIERS[1 + min(int((p - self.threshold) // span), 2)] if span > 0 else "Critical"

    def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        df = clean_features(df)
        validate(df, require_target=False)
        return df[RAW_FEATURES]

    # ---- public API ----------------------------------------------------------------------
    def predict_df(self, df: pd.DataFrame) -> pd.DataFrame:
        X = self._prepare(df)
        p = self.pipeline.predict_proba(X)[:, 1]
        return pd.DataFrame({
            "churn_probability": p.round(4),
            "predicted_churn": p >= self.threshold,
            "risk_tier": [self.risk_tier(v) for v in p],
        }, index=df.index)

    def predict_one(self, record: dict) -> dict:
        row = self.predict_df(pd.DataFrame([record])).iloc[0]
        return {
            "churn_probability": float(row["churn_probability"]),
            "predicted_churn": bool(row["predicted_churn"]),
            "risk_tier": row["risk_tier"],
            "threshold": self.threshold,
        }

    def explain_one(self, record: dict, top_k: int = 8) -> list[dict]:
        """Local what-if attribution against a background sample of real customers.

        For each feature (or tied group) we replace the customer's value with values from the
        background customers and average the resulting probabilities. effect = p(customer) minus
        that average, i.e. "how much does having THIS value move the risk versus a typical
        customer's value". Positive pushes risk up. Not additive and not causal.
        """
        X = self._prepare(pd.DataFrame([record]))
        base_row = X.iloc[0]
        bg = self.reference.reset_index(drop=True)
        groups = {c: [c] for c in RAW_FEATURES}
        for name, cols in EXPLAIN_GROUPS.items():
            for c in cols:
                groups.pop(c, None)
            groups[name] = cols
        frames = [pd.DataFrame([base_row.to_dict()])]
        for cols in groups.values():
            alt = pd.DataFrame([base_row.to_dict()] * len(bg))
            for c in cols:
                alt[c] = bg[c].to_numpy()
            frames.append(alt)
        probs = self.pipeline.predict_proba(pd.concat(frames, ignore_index=True)[RAW_FEATURES])[:, 1]
        p0, n = probs[0], len(bg)
        out = []
        for i, (name, cols) in enumerate(groups.items()):
            delta = float(p0 - probs[1 + i * n: 1 + (i + 1) * n].mean())
            out.append({
                "feature": name,
                "value": ", ".join(str(base_row[c]) for c in cols),
                "effect": round(delta, 4),
                "direction": "increases risk" if delta > 0 else "reduces risk",
            })
        out.sort(key=lambda d: abs(d["effect"]), reverse=True)
        return out[:top_k]

    # ---- persistence ---------------------------------------------------------------------
    def save(self, path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> "ChurnModel":
        return joblib.load(path)


def build_reference(X_train: pd.DataFrame, n: int = 150, seed: int = 42) -> pd.DataFrame:
    """Background sample of real training customers used by explain_one."""
    return X_train[RAW_FEATURES].sample(min(n, len(X_train)), random_state=seed).reset_index(drop=True)


__all__ = ["ChurnModel", "build_reference", "ALLOWED"]
