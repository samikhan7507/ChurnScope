"""Feature engineering as an sklearn transformer.

Anything data-dependent (the high-value cut-off) is learned in fit() and stored, so a single
customer scored by the API gets exactly the features it would get in a batch (no train/serve skew).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

PROTECTION = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport"]
STREAMING = ["StreamingTV", "StreamingMovies"]
ADDONS = PROTECTION + STREAMING + ["MultipleLines"]
_BINS = [-1, 6, 12, 24, 48, np.inf]
_LABELS = ["0-6m", "7-12m", "13-24m", "25-48m", "49m+"]


def _yes(df: pd.DataFrame, col: str) -> pd.Series:
    return (df[col] == "Yes").astype(int)


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds domain features. Input: raw feature frame. Output: raw columns + engineered columns."""

    def fit(self, X: pd.DataFrame, y=None):
        self.high_value_cutoff_ = float(pd.to_numeric(X["MonthlyCharges"]).median())
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        tenure = df["tenure"].astype(float)
        monthly = df["MonthlyCharges"].astype(float)
        total = df["TotalCharges"].astype(float)

        df["tenure_group"] = pd.cut(tenure, _BINS, labels=_LABELS).astype(object)
        df["is_new_customer"] = (tenure <= 6).astype(int)

        # Average paid per month vs current price: positive means the price went up
        avg_paid = np.where(tenure > 0, total / tenure.clip(lower=1), monthly)
        df["price_change"] = monthly - avg_paid

        services = (
            sum(_yes(df, c) for c in ADDONS)
            + _yes(df, "PhoneService")
            + (df["InternetService"] != "No").astype(int)
        )
        df["n_services"] = services
        df["n_protection"] = sum(_yes(df, c) for c in PROTECTION)
        df["has_streaming"] = (sum(_yes(df, c) for c in STREAMING) > 0).astype(int)
        df["charge_per_service"] = monthly / (services + 1)

        df["is_high_value"] = (monthly > self.high_value_cutoff_).astype(int)
        df["is_autopay"] = df["PaymentMethod"].astype(str).str.contains("automatic").astype(int)
        df["m2m_echeck"] = (
            (df["Contract"] == "Month-to-month") & (df["PaymentMethod"] == "Electronic check")
        ).astype(int)
        return df
