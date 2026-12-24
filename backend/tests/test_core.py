"""Regression tests for the problems found in the original ChurnScope review.
unittest-style so they run under both `pytest` and `python -m unittest`."""
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from churnscope import load_config  # noqa: E402
from churnscope import evaluate as ev  # noqa: E402
from churnscope.data import clean, generate_demo_data, validate  # noqa: E402
from churnscope.features import FeatureEngineer  # noqa: E402
from churnscope.modeling import feature_names, make_pipeline  # noqa: E402
from churnscope.predict import ChurnModel, build_reference  # noqa: E402
from churnscope.registry import Registry  # noqa: E402
from churnscope.schema import ENGINEERED_CATEGORICAL, ENGINEERED_NUMERIC, RAW_FEATURES, TARGET  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

DF = generate_demo_data(1500, seed=1)
X, Y = DF[RAW_FEATURES], DF[TARGET].to_numpy()


class DataTests(unittest.TestCase):
    def test_blank_total_charges_for_new_customers_becomes_zero(self):
        raw = DF.head(3).copy()
        raw["TotalCharges"] = raw["TotalCharges"].astype(object)
        raw.loc[raw.index[0], ["tenure", "TotalCharges"]] = [0, " "]
        out = clean(raw)
        self.assertEqual(out.loc[0, "TotalCharges"], 0.0)
        self.assertFalse(out["TotalCharges"].isna().any())

    def test_missing_column_raises(self):
        with self.assertRaises(ValueError):
            validate(DF.drop(columns=["Contract"]))

    def test_unknown_category_is_a_warning_not_a_crash(self):
        bad = DF.copy()
        bad.loc[0, "Contract"] = "Weekly"
        self.assertTrue(any("Contract" in w for w in validate(bad)))


class FeatureTests(unittest.TestCase):
    def test_single_row_matches_batch(self):
        """Train/serve skew regression: is_high_value used a per-batch median before."""
        fe = FeatureEngineer().fit(X)
        batch = fe.transform(X)
        for i in (0, 7, 42):
            single = fe.transform(X.iloc[[i]])
            pd.testing.assert_series_equal(single.iloc[0], batch.iloc[i], check_names=False)

    def test_no_nans_introduced(self):
        out = FeatureEngineer().fit(X).transform(X)
        self.assertEqual(int(out[ENGINEERED_NUMERIC].isna().sum().sum()), 0)

    def test_tenure_zero_is_safe(self):
        row = X.iloc[[0]].copy()
        row[["tenure", "TotalCharges"]] = [0, 0.0]
        out = FeatureEngineer().fit(X).transform(row)
        self.assertTrue(np.isfinite(out["price_change"]).all())


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipe = make_pipeline(LogisticRegression(max_iter=1000)).fit(X, Y)

    def test_engineered_features_reach_the_model(self):
        """The original preprocessor silently dropped every engineered feature."""
        names = " ".join(feature_names(self.pipe))
        for col in ENGINEERED_NUMERIC + ENGINEERED_CATEGORICAL:
            self.assertIn(col, names)

    def test_model_input_width_matches_feature_names(self):
        self.assertEqual(self.pipe.named_steps["model"].coef_.shape[1], len(feature_names(self.pipe)))


class EvaluationTests(unittest.TestCase):
    biz = {"retention_success_rate": 0.3, "offer_cost": 20.0, "expected_lifetime_months": 12}

    def test_net_benefit_by_hand(self):
        y = np.array([1, 1, 0, 0])
        flag = np.array([True, False, True, False])
        monthly = np.array([100.0, 100.0, 50.0, 50.0])
        # saved: customer 0 -> 100*0.3*12 = 360 ; cost: 2 contacts * 20 = 40
        self.assertAlmostEqual(ev.net_benefit(y, flag, monthly, self.biz), 320.0)

    def test_threshold_maximises_chosen_objective(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 800)
        p = np.clip(0.5 * y + rng.normal(0.25, 0.2, 800), 0.01, 0.99)
        monthly = np.full(800, 70.0)
        thr = ev.choose_threshold(y, p, monthly, "net_benefit", self.biz)
        best = ev.net_benefit(y, p >= thr, monthly, self.biz)
        for t in np.linspace(0.05, 0.95, 19):
            self.assertLessEqual(ev.net_benefit(y, p >= t, monthly, self.biz), best + 1e-6)

    def test_lift_top_decile_beats_random_for_informative_scores(self):
        rng = np.random.default_rng(1)
        y = rng.integers(0, 2, 2000)
        p = y * 0.4 + rng.uniform(0, 0.6, 2000)
        self.assertGreater(ev.lift_table(y, p)[0]["lift"], 1.5)


class ServingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pipe = make_pipeline(LogisticRegression(max_iter=1000)).fit(X, Y)
        cls.model = ChurnModel(pipe, 0.30, {"run_id": "t"}, build_reference(X))
        cls.record = DF.iloc[3][RAW_FEATURES].to_dict()

    def test_tier_never_contradicts_prediction(self):
        for p in np.linspace(0, 1, 201):
            flagged = p >= self.model.threshold
            self.assertEqual(flagged, self.model.risk_tier(p) != "Low")

    def test_single_equals_batch_prediction(self):
        batch = self.model.predict_df(DF.iloc[[3, 4, 5]])
        single = self.model.predict_one(self.record)
        self.assertAlmostEqual(single["churn_probability"], float(batch.iloc[0]["churn_probability"]), places=4)

    def test_api_style_input_with_string_senior_citizen_and_blank_total(self):
        rec = {**self.record, "SeniorCitizen": 1, "tenure": 0, "TotalCharges": " "}
        out = self.model.predict_one(rec)
        self.assertTrue(0.0 <= out["churn_probability"] <= 1.0)

    def test_missing_field_is_rejected(self):
        rec = dict(self.record)
        rec.pop("Contract")
        with self.assertRaises(ValueError):
            self.model.predict_one(rec)

    def test_explanations_are_sorted_and_reference_real_features(self):
        exp = self.model.explain_one(self.record, top_k=5)
        effects = [abs(e["effect"]) for e in exp]
        self.assertEqual(effects, sorted(effects, reverse=True))
        self.assertTrue(all(e["direction"] in ("increases risk", "reduces risk") for e in exp))

    def test_modal_value_still_gets_an_effect(self):
        """Versus-the-mode attribution gave Contract=Month-to-month (the mode) an effect of exactly 0."""
        rec = {**self.record, "Contract": "Month-to-month"}
        drivers = {d["feature"]: d for d in self.model.explain_one(rec, top_k=30)}
        self.assertGreater(drivers["Contract"]["effect"], 0.01)
        rec2 = {**self.record, "Contract": "Two year"}
        drivers2 = {d["feature"]: d for d in self.model.explain_one(rec2, top_k=30)}
        self.assertLess(drivers2["Contract"]["effect"], -0.01)

    def test_save_and_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            self.model.save(Path(d) / "m.joblib")
            loaded = ChurnModel.load(Path(d) / "m.joblib")
            self.assertEqual(loaded.predict_one(self.record), self.model.predict_one(self.record))


class RegistryTests(unittest.TestCase):
    def test_promote_and_rollback(self):
        with tempfile.TemporaryDirectory() as d:
            reg = Registry(Path(d) / "r.json")
            mk = lambda i, auc: {"run_id": i, "algorithm": "a", "data_source": "real", "cv_roc_auc": auc}  # noqa: E731
            self.assertTrue(reg.register(mk("r1", 0.80)))
            self.assertTrue(reg.register(mk("r2", 0.83)))
            self.assertFalse(reg.register(mk("r3", 0.70)))  # worse: stays a candidate
            self.assertEqual(reg.active()["run_id"], "r2")
            self.assertEqual(reg.rollback(), "r1")
            reg.promote("r3")
            self.assertEqual(reg.active()["run_id"], "r3")
            with self.assertRaises(KeyError):
                reg.promote("nope")
            with self.assertRaises(ValueError):
                reg.register(mk("r1", 0.99))  # duplicate ids are refused, never silently overwritten


class RunIdTests(unittest.TestCase):
    def test_two_runs_in_the_same_second_get_different_ids(self):
        from churnscope import train
        cfg = load_config()
        cfg["training"]["candidates"] = ["logistic_regression"]
        cfg["evaluation"].update(bootstrap_samples=20, permutation_repeats=1)
        with tempfile.TemporaryDirectory() as d:
            cfg["paths"] = {"model_dir": d, "registry": str(Path(d) / "registry.json")}
            ids = {train.run(cfg, demo=True)["run_id"] for _ in range(3)}
        self.assertEqual(len(ids), 3)


class ConfigOverrideTests(unittest.TestCase):
    def test_model_dir_env_override(self):
        import os
        os.environ["MODEL_DIR"] = "/tmp/xyz-models"
        try:
            cfg = load_config()
        finally:
            del os.environ["MODEL_DIR"]
        self.assertEqual(cfg["paths"]["model_dir"], "/tmp/xyz-models")
        self.assertEqual(cfg["paths"]["registry"], "/tmp/xyz-models/registry.json")


class TrainRunTests(unittest.TestCase):
    def test_end_to_end_demo_run_is_labelled_and_never_touches_raw_data(self):
        from churnscope import train

        cfg = load_config()
        cfg["training"]["candidates"] = ["logistic_regression"]
        cfg["evaluation"]["bootstrap_samples"] = 50
        cfg["evaluation"]["permutation_repeats"] = 1
        with tempfile.TemporaryDirectory() as d:
            cfg["paths"] = {"model_dir": d, "registry": str(Path(d) / "registry.json")}
            raw = Path(cfg["data"]["raw_path"])
            existed_before = (train.resolve(raw)).exists()
            rep = train.run(cfg, demo=True)
            self.assertEqual(rep["data_source"], "demo_synthetic")
            self.assertIsNotNone(rep["warning"])
            self.assertEqual(rep["threshold"]["fit_on"], "validation")
            self.assertEqual((train.resolve(raw)).exists(), existed_before)
            self.assertTrue((Path(d) / rep["run_id"] / "model.joblib").exists())
            self.assertIn("sensitivity", rep["business"])


if __name__ == "__main__":
    unittest.main()
