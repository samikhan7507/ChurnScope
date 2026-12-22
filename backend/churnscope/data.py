"""Data loading, cleaning, validation. Demo data is synthetic and is NEVER written to data/raw."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from churnscope import get_logger
from churnscope.schema import ALLOWED, ID_COL, NUMERIC_RANGES, RAW_FEATURES, TARGET

log = get_logger(__name__)

_SENIOR_MAP = {0: "0", 1: "1", "0": "0", "1": "1", "Yes": "1", "No": "0", True: "1", False: "0"}


def clean_features(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise feature columns. Used for training data and for API / batch input alike."""
    df = df.copy()
    for col in df.columns:
        if df[col].dtype == object or pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].astype("string").str.strip().astype(object)
    if "TotalCharges" in df:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        if "tenure" in df:
            # In the Telco data blank TotalCharges means tenure 0 (customer not billed yet)
            zero = df["TotalCharges"].isna() & (pd.to_numeric(df["tenure"], errors="coerce") == 0)
            df.loc[zero, "TotalCharges"] = 0.0
    for col in ("tenure", "MonthlyCharges"):
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "SeniorCitizen" in df:
        df["SeniorCitizen"] = df["SeniorCitizen"].map(_SENIOR_MAP).astype(object)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Clean a labelled training frame (features + target)."""
    df = clean_features(df)
    if TARGET in df and df[TARGET].dtype == object:
        df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0})
    if ID_COL in df:
        before = len(df)
        df = df.drop_duplicates(subset=ID_COL)
        if len(df) < before:
            log.warning("Dropped %d duplicate customerIDs", before - len(df))
    return df.reset_index(drop=True)


def validate(df: pd.DataFrame, require_target: bool = True) -> list[str]:
    """Raise on structural problems; return soft warnings (unknown categories, ranges, nulls)."""
    need = RAW_FEATURES + ([TARGET] if require_target else [])
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if require_target:
        if df[TARGET].isna().any():
            raise ValueError("Target contains missing / unmapped values (expected Yes/No)")
        if df[TARGET].nunique() < 2:
            raise ValueError("Target has a single class; cannot train")
    warnings: list[str] = []
    for col, allowed in ALLOWED.items():
        bad = sorted(set(df[col].dropna().astype(str)) - set(allowed))
        if bad:
            warnings.append(f"{col}: unexpected values {bad[:5]}")
    for col, (lo, hi) in NUMERIC_RANGES.items():
        n_bad = int(((df[col] < lo) | (df[col] > hi)).sum())
        if n_bad:
            warnings.append(f"{col}: {n_bad} values outside [{lo}, {hi}]")
    for col in RAW_FEATURES:
        share = float(df[col].isna().mean())
        if share > 0:
            warnings.append(f"{col}: {share:.1%} missing (will be imputed)")
    for w in warnings:
        log.warning("Data check: %s", w)
    return warnings


def load_dataset(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Place the Telco Customer Churn CSV there (see scripts/download_data.sh), "
            "or run with --demo-data for a synthetic demo run."
        )
    df = pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_parquet(path)
    df = clean(df)
    validate(df)
    log.info("Loaded %s: %d rows, churn rate %.1f%%", path.name, len(df), 100 * df[TARGET].mean())
    return df


def generate_demo_data(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Synthetic Telco-like data for smoke tests and demos. Metrics on it mean nothing."""
    rng = np.random.default_rng(seed)

    def pick(vals, p=None):
        return rng.choice(vals, n, p=p)

    tenure = np.clip(rng.exponential(30, n).round(), 0, 72).astype(int)
    internet = pick(["DSL", "Fiber optic", "No"], [0.34, 0.44, 0.22])
    no_net = internet == "No"

    def addon():
        return np.where(no_net, "No internet service", pick(["Yes", "No"], [0.4, 0.6]))

    phone = pick(["Yes", "No"], [0.9, 0.1])
    monthly = np.where(no_net, rng.uniform(18, 30, n), rng.uniform(40, 115, n)).round(2)
    df = pd.DataFrame(
        {
            ID_COL: [f"DEMO-{i:05d}" for i in range(n)],
            "gender": pick(["Male", "Female"]),
            "SeniorCitizen": pick(["0", "1"], [0.84, 0.16]),
            "Partner": pick(["Yes", "No"]),
            "Dependents": pick(["Yes", "No"], [0.3, 0.7]),
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": np.where(phone == "No", "No phone service", pick(["Yes", "No"])),
            "InternetService": internet,
            "OnlineSecurity": addon(),
            "OnlineBackup": addon(),
            "DeviceProtection": addon(),
            "TechSupport": addon(),
            "StreamingTV": addon(),
            "StreamingMovies": addon(),
            "Contract": pick(["Month-to-month", "One year", "Two year"], [0.55, 0.21, 0.24]),
            "PaperlessBilling": pick(["Yes", "No"], [0.6, 0.4]),
            "PaymentMethod": pick(ALLOWED["PaymentMethod"], [0.34, 0.23, 0.22, 0.21]),
            "MonthlyCharges": monthly,
        }
    )
    df["TotalCharges"] = (tenure * monthly * rng.uniform(0.95, 1.05, n)).round(2)
    logit = (
        -1.2
        + 1.3 * (df["Contract"] == "Month-to-month")
        - 0.9 * (df["Contract"] == "Two year")
        + 0.6 * (df["InternetService"] == "Fiber optic")
        - 0.04 * df["tenure"]
        + 0.012 * df["MonthlyCharges"]
        + 0.4 * (df["PaymentMethod"] == "Electronic check")
        - 0.5 * (df["TechSupport"] == "Yes")
        - 0.4 * (df["OnlineSecurity"] == "Yes")
        + rng.normal(0, 0.6, n)
    )
    df[TARGET] = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    return clean(df)
