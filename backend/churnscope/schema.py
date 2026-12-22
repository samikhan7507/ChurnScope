"""Single source of truth for the Telco churn schema (training, API and validation share it)."""
from __future__ import annotations

TARGET = "Churn"
ID_COL = "customerID"

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]

ALLOWED: dict[str, list[str]] = {
    "gender": ["Male", "Female"],
    "SeniorCitizen": ["0", "1"],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["Yes", "No", "No internet service"],
    "OnlineBackup": ["Yes", "No", "No internet service"],
    "DeviceProtection": ["Yes", "No", "No internet service"],
    "TechSupport": ["Yes", "No", "No internet service"],
    "StreamingTV": ["Yes", "No", "No internet service"],
    "StreamingMovies": ["Yes", "No", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}
CATEGORICAL = list(ALLOWED)
RAW_FEATURES = NUMERIC + CATEGORICAL

NUMERIC_RANGES = {"tenure": (0, 120), "MonthlyCharges": (0.0, 500.0), "TotalCharges": (0.0, 50000.0)}

# Produced by features.FeatureEngineer (listed here so preprocessor and tests agree)
ENGINEERED_NUMERIC = [
    "n_services",
    "n_protection",
    "has_streaming",
    "price_change",
    "charge_per_service",
    "is_high_value",
    "is_autopay",
    "m2m_echeck",
    "is_new_customer",
]
ENGINEERED_CATEGORICAL = ["tenure_group"]
