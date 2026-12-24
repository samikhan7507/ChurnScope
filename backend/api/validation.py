"""Validation + normalisation of customer records (API form input and batch CSV rows)."""
from __future__ import annotations

from churnscope.schema import ALLOWED, CATEGORICAL, NUMERIC_RANGES

_INTERNET_ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
                    "StreamingTV", "StreamingMovies"]
_SENIOR = {"0": "0", "1": "1", "no": "0", "yes": "1", "false": "0", "true": "1"}


def _blank(v) -> bool:
    return v is None or (isinstance(v, str) and not v.strip())


def _number(v, lo: float, hi: float, integer: bool = False):
    x = float(str(v).strip())
    if x != x or x in (float("inf"), float("-inf")):
        raise ValueError("not a finite number")
    if not lo <= x <= hi:
        raise ValueError(f"must be between {lo:g} and {hi:g}")
    if integer and x != int(x):
        raise ValueError("must be a whole number")
    return int(x) if integer else round(x, 2)


def validate_customer(rec: dict) -> tuple[dict, dict]:
    """Return (clean_record, errors). errors is {} when the record is valid.

    TotalCharges is optional (estimated as tenure * MonthlyCharges). Add-on services that cannot
    exist without internet / phone service are normalised, matching how the training data is coded.
    """
    clean: dict = {}
    errors: dict[str, str] = {}

    for col, (lo, hi) in NUMERIC_RANGES.items():
        v = rec.get(col)
        if _blank(v):
            if col != "TotalCharges":
                errors[col] = "required"
            continue
        try:
            clean[col] = _number(v, lo, hi, integer=(col == "tenure"))
        except (ValueError, TypeError) as exc:
            errors[col] = str(exc) if "between" in str(exc) or "whole" in str(exc) else "must be a number"

    for col in CATEGORICAL:
        v = rec.get(col)
        if _blank(v):
            errors[col] = "required"
            continue
        key = str(v).strip().lower()
        if col == "SeniorCitizen":
            if key in _SENIOR:
                clean[col] = _SENIOR[key]
            else:
                errors[col] = "must be 0 or 1"
            continue
        lookup = {a.lower(): a for a in ALLOWED[col]}
        if key in lookup:
            clean[col] = lookup[key]
        else:
            errors[col] = f"must be one of: {', '.join(ALLOWED[col])}"

    if errors:
        return {}, errors

    if clean["InternetService"] == "No":
        for c in _INTERNET_ADDONS:
            clean[c] = "No internet service"
    else:
        for c in _INTERNET_ADDONS:
            if clean[c] == "No internet service":
                errors[c] = "customer has internet service; choose Yes or No"
    if clean["PhoneService"] == "No":
        clean["MultipleLines"] = "No phone service"
    elif clean["MultipleLines"] == "No phone service":
        errors["MultipleLines"] = "customer has phone service; choose Yes or No"
    if errors:
        return {}, errors

    if "TotalCharges" not in clean:
        clean["TotalCharges"] = round(clean["tenure"] * clean["MonthlyCharges"], 2)
    return clean, {}


def consistency_warnings(clean: dict, total_provided: bool) -> list[str]:
    """Soft checks that do not block a prediction but tell the user their numbers look off.

    A customer's total billed should be roughly months x monthly charge (prices change, so we only
    flag big gaps). A stale or mistyped total silently changes the score, so we say so.
    """
    out: list[str] = []
    tenure, monthly, total = clean["tenure"], clean["MonthlyCharges"], clean["TotalCharges"]
    if total_provided and tenure >= 3 and monthly > 0:
        expected = tenure * monthly
        if total < 0.4 * expected or total > 2.5 * expected:
            out.append(
                f"Total billed (${total:,.0f}) is far from months x monthly charge (about ${expected:,.0f}). "
                "Please check the numbers, because this changes the score.")
    return out
