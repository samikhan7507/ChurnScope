"""Model pipeline: FeatureEngineer -> preprocessing -> estimator, as ONE fitted object."""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churnscope import get_logger
from churnscope.features import FeatureEngineer
from churnscope.schema import CATEGORICAL, ENGINEERED_CATEGORICAL, ENGINEERED_NUMERIC, NUMERIC

log = get_logger(__name__)

NUMERIC_COLS = NUMERIC + ENGINEERED_NUMERIC
CATEGORICAL_COLS = CATEGORICAL + ENGINEERED_CATEGORICAL


def build_preprocessor() -> ColumnTransformer:
    """Lists RAW *and* ENGINEERED columns explicitly, and fails loudly on anything unexpected."""
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [("num", num, NUMERIC_COLS), ("cat", cat, CATEGORICAL_COLS)],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_pipeline(estimator) -> Pipeline:
    return Pipeline(
        [("features", FeatureEngineer()), ("prep", build_preprocessor()), ("model", estimator)]
    )


def feature_names(pipe: Pipeline) -> list[str]:
    return list(pipe.named_steps["prep"].get_feature_names_out())


def candidate_estimators(names: list[str], seed: int) -> dict:
    """Build the requested estimators. Probabilities are NOT re-weighted (no class_weight), so
    they stay calibrated; class imbalance is handled by stratified splits + a cost-based threshold."""
    out: dict = {}
    for name in names:
        if name == "logistic_regression":
            out[name] = LogisticRegression(max_iter=2000, C=0.5, random_state=seed)
        elif name == "hist_gradient_boosting":
            out[name] = HistGradientBoostingClassifier(
                learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=40,
                l2_regularization=1.0, early_stopping=True, n_iter_no_change=20,
                validation_fraction=0.15, random_state=seed,
            )
        elif name == "lightgbm":
            try:
                from lightgbm import LGBMClassifier
            except Exception as exc:  # ImportError, or OSError when libgomp is missing
                log.info("lightgbm unavailable (%s); skipping", type(exc).__name__)
                continue
            out[name] = LGBMClassifier(
                n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=40,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                random_state=seed, verbose=-1,
            )
        elif name == "xgboost":
            try:
                from xgboost import XGBClassifier
            except Exception as exc:
                log.info("xgboost unavailable (%s); skipping", type(exc).__name__)
                continue
            out[name] = XGBClassifier(
                n_estimators=300, learning_rate=0.03, max_depth=4, min_child_weight=5,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                eval_metric="logloss", random_state=seed, n_jobs=-1,
            )
        else:
            raise ValueError(f"Unknown candidate model: {name}")
    if not out:
        raise RuntimeError("No candidate models available")
    return out
