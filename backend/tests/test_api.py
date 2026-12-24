"""API tests: auth (password + Google), authorisation, validation, batch, admin, security."""
import io
import tempfile
import time
import unittest
import warnings
from pathlib import Path

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa

warnings.filterwarnings("ignore")

from api import create_app  # noqa: E402
from api.settings import Settings  # noqa: E402
from api.validation import consistency_warnings, validate_customer  # noqa: E402
from api.actions import suggest_actions  # noqa: E402
from churnscope import load_config, train  # noqa: E402

SECRET = "test-secret-key-that-is-long-enough-123456"
ADMIN, ADMIN_PW = "boss@example.com", "correct-horse-9"
CLIENT_ID = "test-client-id.apps.googleusercontent.com"
ORIGIN = "http://localhost:5173"
KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)

RECORD = {
    "tenure": 5, "MonthlyCharges": 85.5, "TotalCharges": 420.0, "gender": "Male", "SeniorCitizen": "0",
    "Partner": "No", "Dependents": "No", "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes", "StreamingMovies": "No",
    "Contract": "Month-to-month", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
}
CSV_HEADER = ",".join(["customerID"] + list(RECORD))


def csv_row(cid, **over):
    rec = {**RECORD, **over}
    return ",".join([cid] + [str(rec[k]) for k in RECORD])


def google_token(email="gina@example.com", aud=CLIENT_ID, iss="https://accounts.google.com",
                 verified=True, exp_in=600, key=KEY):
    now = int(time.time())
    claims = {"iss": iss, "aud": aud, "sub": "123", "email": email, "email_verified": verified,
              "name": "Gina G", "picture": "http://x/y.png", "iat": now, "exp": now + exp_in}
    return jwt.encode(claims, key, algorithm="RS256")


def make_ml_config(tmp: Path) -> dict:
    cfg = load_config()
    cfg["training"]["candidates"] = ["logistic_regression"]
    cfg["evaluation"].update(bootstrap_samples=30, permutation_repeats=1)
    cfg["paths"] = {"model_dir": str(tmp / "models"), "registry": str(tmp / "models" / "registry.json")}
    return cfg


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmp.name)
        cls.ml_cfg = make_ml_config(tmp)
        train.run(cls.ml_cfg, demo=True)
        cls.settings = Settings.from_env(
            secret_key=SECRET, admin_email=ADMIN, admin_password=ADMIN_PW, google_client_id=CLIENT_ID,
            allowed_origins=(ORIGIN,), database_path=str(tmp / "t.db"), max_batch_rows=20,
        )
        cls.app = create_app(cls.settings, cls.ml_cfg, google_key_resolver=lambda t: KEY.public_key())
        cls.c = cls.app.test_client()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def login(self, email=ADMIN, pw=ADMIN_PW):
        r = self.c.post("/api/auth/login", json={"email": email, "password": pw})
        self.assertEqual(r.status_code, 200, r.json)
        return r.json["token"]

    def google(self, **kw):
        return self.c.post("/api/auth/google", json={"credential": google_token(**kw)})

    @staticmethod
    def h(token):
        return {"Authorization": f"Bearer {token}"}


class PublicAndPasswordAuth(Base):
    def test_health_ready_and_config_leak_nothing_secret(self):
        self.assertEqual(self.c.get("/api/health").json, {"status": "ok"})
        self.assertEqual(self.c.get("/api/ready").status_code, 200)
        text = self.c.get("/api/config").get_data(as_text=True)
        self.assertIn(CLIENT_ID, text)
        for secret in (SECRET, ADMIN_PW):
            self.assertNotIn(secret, text)

    def test_admin_password_is_stored_hashed(self):
        with self.app.app_context():
            from api import db
            row = db.user_by_email(ADMIN)
        self.assertEqual(row["role"], "admin")
        self.assertNotIn(ADMIN_PW, row["password_hash"])

    def test_login_success_and_me(self):
        tok = self.login()
        me = self.c.get("/api/auth/me", headers=self.h(tok)).json["user"]
        self.assertEqual((me["email"], me["role"]), (ADMIN, "admin"))

    def test_login_email_is_case_insensitive(self):
        self.assertTrue(self.login(ADMIN.upper()))

    def test_wrong_password_and_unknown_user_look_identical(self):
        a = self.c.post("/api/auth/login", json={"email": ADMIN, "password": "nope-nope"})
        b = self.c.post("/api/auth/login", json={"email": "ghost@example.com", "password": "nope-nope"})
        self.assertEqual((a.status_code, a.json), (b.status_code, b.json))
        self.assertEqual(a.status_code, 401)

    def test_missing_fields_and_bad_body(self):
        self.assertEqual(self.c.post("/api/auth/login", json={"email": ADMIN}).status_code, 400)
        self.assertEqual(self.c.post("/api/auth/login", data="notjson").status_code, 400)

    def test_lockout_after_repeated_failures(self):
        for _ in range(5):
            r = self.c.post("/api/auth/login", json={"email": "victim@example.com", "password": "x"})
            self.assertEqual(r.status_code, 401)
        r = self.c.post("/api/auth/login", json={"email": "victim@example.com", "password": "x"})
        self.assertEqual(r.status_code, 429)
        self.assertGreater(int(r.headers["Retry-After"]), 0)

    def test_protected_routes_reject_missing_garbage_expired_and_foreign_tokens(self):
        self.assertEqual(self.c.get("/api/auth/me").status_code, 401)
        self.assertEqual(self.c.get("/api/auth/me", headers=self.h("garbage")).status_code, 401)
        now = int(time.time())
        base = {"iss": "churnscope", "sub": "1", "iat": now - 100}
        expired = jwt.encode({**base, "exp": now - 10}, SECRET, algorithm="HS256")
        foreign = jwt.encode({**base, "exp": now + 600}, "another-secret-another-secret-12345", algorithm="HS256")
        none_alg = jwt.encode({**base, "exp": now + 600}, None, algorithm="none")
        for t in (expired, foreign, none_alg):
            self.assertEqual(self.c.get("/api/auth/me", headers=self.h(t)).status_code, 401)


class GoogleAuth(Base):
    def test_valid_google_login_creates_regular_user(self):
        r = self.google(email="gina@example.com")
        self.assertEqual(r.status_code, 200, r.json)
        self.assertEqual((r.json["user"]["role"], r.json["user"]["provider"]), ("user", "google"))

    def test_admin_email_via_google_is_admin(self):
        self.assertEqual(self.google(email=ADMIN).json["user"]["role"], "admin")

    def test_rejects_wrong_audience_issuer_unverified_expired_and_forged(self):
        self.assertEqual(self.google(aud="someone-elses-client").status_code, 401)
        self.assertEqual(self.google(iss="https://evil.example.com").status_code, 401)
        self.assertEqual(self.google(verified=False).status_code, 403)
        self.assertEqual(self.google(exp_in=-120).status_code, 401)
        other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self.assertEqual(self.google(key=other).status_code, 401)
        self.assertEqual(self.c.post("/api/auth/google", json={}).status_code, 400)

    def test_google_user_cannot_log_in_with_a_password(self):
        self.google(email="nopass@example.com")
        r = self.c.post("/api/auth/login", json={"email": "nopass@example.com", "password": ""})
        self.assertEqual(r.status_code, 400)
        r = self.c.post("/api/auth/login", json={"email": "nopass@example.com", "password": "anything"})
        self.assertEqual(r.status_code, 401)

    def test_domain_allow_list(self):
        s = Settings.from_env(**{**self.settings.__dict__, "google_allowed_domains": ("corp.com",)})
        app = create_app(s, self.ml_cfg, google_key_resolver=lambda t: KEY.public_key())
        r = app.test_client().post("/api/auth/google", json={"credential": google_token(email="x@gmail.com")})
        self.assertEqual(r.status_code, 403)
        r = app.test_client().post("/api/auth/google", json={"credential": google_token(email="x@corp.com")})
        self.assertEqual(r.status_code, 200)

    def test_not_configured_returns_503(self):
        s = Settings.from_env(**{**self.settings.__dict__, "google_client_id": ""})
        app = create_app(s, self.ml_cfg)
        r = app.test_client().post("/api/auth/google", json={"credential": "abc"})
        self.assertEqual(r.status_code, 503)


class Prediction(Base):
    def test_predict_returns_everything_the_ui_needs_and_is_logged(self):
        tok = self.login()
        r = self.c.post("/api/predict", json=RECORD, headers=self.h(tok))
        self.assertEqual(r.status_code, 200, r.json)
        j = r.json
        self.assertTrue(0 <= j["churn_probability"] <= 1)
        self.assertIn(j["risk_tier"], ("Low", "Medium", "High", "Critical"))
        self.assertEqual(j["predicted_churn"], j["risk_tier"] != "Low")
        self.assertTrue(j["drivers"] and "effect" in j["drivers"][0])
        self.assertEqual(j["model"]["data_source"], "demo_synthetic")
        hist = self.c.get("/api/history", headers=self.h(tok)).json
        self.assertGreaterEqual(len(hist["predictions"]), 1)

    def test_requires_auth_and_validates(self):
        self.assertEqual(self.c.post("/api/predict", json=RECORD).status_code, 401)
        tok = self.login()
        bad = {**RECORD, "tenure": -3, "Contract": "Weekly"}
        r = self.c.post("/api/predict", json=bad, headers=self.h(tok))
        self.assertEqual(r.status_code, 422)
        self.assertEqual(set(r.json["error"]["fields"]), {"tenure", "Contract"})

    def test_total_charges_optional_and_senior_citizen_forms(self):
        tok = self.login()
        rec = {k: v for k, v in RECORD.items() if k != "TotalCharges"}
        rec["SeniorCitizen"] = 1
        r = self.c.post("/api/predict", json=rec, headers=self.h(tok))
        self.assertEqual(r.status_code, 200, r.json)
        self.assertEqual(r.json["normalized_input"]["TotalCharges"], round(5 * 85.5, 2))

    def test_warns_when_total_billed_does_not_match_tenure_and_charge(self):
        tok = self.login()
        stale = {**RECORD, "tenure": 12, "MonthlyCharges": 78.04, "TotalCharges": 159.4}
        r = self.c.post("/api/predict", json=stale, headers=self.h(tok))
        self.assertEqual(r.status_code, 200)  # a warning, never a block
        self.assertEqual(len(r.json["warnings"]), 1)
        ok = {**RECORD, "tenure": 12, "MonthlyCharges": 78.04, "TotalCharges": 936.48}
        self.assertEqual(self.c.post("/api/predict", json=ok, headers=self.h(tok)).json["warnings"], [])
        blank = {k: v for k, v in ok.items() if k != "TotalCharges"}
        self.assertEqual(self.c.post("/api/predict", json=blank, headers=self.h(tok)).json["warnings"], [])

    def test_explain_endpoint(self):
        tok = self.login()
        r = self.c.post("/api/explain", json=RECORD, headers=self.h(tok))
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json["drivers"])

    def test_internal_errors_do_not_leak_details(self):
        tok = self.login()
        store = self.app.extensions["model_store"]
        original = store.model.predict_one
        store.model.predict_one = lambda rec: (_ for _ in ()).throw(RuntimeError("secret internals /etc/passwd"))
        try:
            r = self.c.post("/api/predict", json=RECORD, headers=self.h(tok))
        finally:
            store.model.predict_one = original
        self.assertEqual(r.status_code, 500)
        self.assertNotIn("passwd", r.get_data(as_text=True))
        self.assertIn("Reference", r.json["error"]["message"])


class Batch(Base):
    def post_csv(self, text, tok=None, name="c.csv"):
        tok = tok or self.login()
        return self.c.post("/api/predict/batch", headers=self.h(tok),
                           data={"file": (io.BytesIO(text.encode()), name)}, content_type="multipart/form-data")

    def test_scores_good_rows_and_reports_bad_ones(self):
        text = "\n".join([CSV_HEADER, csv_row("A-1"), csv_row("A-2", tenure=70, Contract="Two year"),
                          csv_row("A-3", tenure="abc"), csv_row("A-4", InternetService="No")])
        r = self.post_csv(text)
        self.assertEqual(r.status_code, 200, r.json)
        s = r.json["summary"]
        self.assertEqual((s["n_rows"], s["n_scored"], s["n_invalid"]), (4, 3, 1))
        self.assertEqual(r.json["errors"][0]["row"], 4)
        self.assertEqual([x["customerID"] for x in r.json["rows"]], ["A-1", "A-2", "A-4"])

    def test_bom_and_extra_columns_are_tolerated(self):
        text = "\ufeff" + CSV_HEADER + ",Churn\n" + csv_row("B-1") + ",Yes\n"
        self.assertEqual(self.post_csv(text).json["summary"]["n_scored"], 1)

    def test_rejects_missing_file_empty_csv_and_too_many_rows(self):
        tok = self.login()
        self.assertEqual(self.c.post("/api/predict/batch", headers=self.h(tok)).status_code, 400)
        self.assertEqual(self.post_csv(CSV_HEADER + "\n").status_code, 400)
        big = "\n".join([CSV_HEADER] + [csv_row(f"X{i}") for i in range(25)])
        self.assertEqual(self.post_csv(big).status_code, 413)

    def test_requires_auth(self):
        r = self.c.post("/api/predict/batch", data={"file": (io.BytesIO(b"a"), "a.csv")},
                        content_type="multipart/form-data")
        self.assertEqual(r.status_code, 401)


class HistoryAndAdmin(Base):
    def test_users_only_see_their_own_history_admin_can_see_all(self):
        u1 = self.google(email="h1@example.com").json["token"]
        u2 = self.google(email="h2@example.com").json["token"]
        self.c.post("/api/predict", json=RECORD, headers=self.h(u1))
        self.c.post("/api/predict", json=RECORD, headers=self.h(u2))
        mine = self.c.get("/api/history", headers=self.h(u1)).json["predictions"]
        self.assertEqual({p["user"] for p in mine}, {"h1@example.com"})
        # a regular user asking for all=1 still only gets their own
        sneaky = self.c.get("/api/history?all=1", headers=self.h(u1)).json["predictions"]
        self.assertEqual({p["user"] for p in sneaky}, {"h1@example.com"})
        everyone = self.c.get("/api/history?all=1", headers=self.h(self.login())).json["predictions"]
        self.assertTrue({"h1@example.com", "h2@example.com"} <= {p["user"] for p in everyone})

    def test_admin_routes_forbidden_for_regular_users(self):
        u = self.google(email="plain@example.com").json["token"]
        for method, path in [("get", "/api/admin/users"), ("get", "/api/admin/stats"),
                             ("get", "/api/admin/models"), ("post", "/api/admin/models/rollback")]:
            self.assertEqual(getattr(self.c, method)(path, headers=self.h(u)).status_code, 403, path)

    def test_admin_can_list_and_disable_users(self):
        adm = self.login()
        g = self.google(email="victim2@example.com").json
        users = self.c.get("/api/admin/users", headers=self.h(adm)).json["users"]
        victim = next(u for u in users if u["email"] == "victim2@example.com")
        self.assertNotIn("password_hash", victim)
        r = self.c.patch(f"/api/admin/users/{victim['id']}", json={"is_active": False}, headers=self.h(adm))
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.c.get("/api/auth/me", headers=self.h(g["token"])).status_code, 401)
        self.assertEqual(self.google(email="victim2@example.com").status_code, 401)
        admin_id = next(u["id"] for u in users if u["email"] == ADMIN)
        r = self.c.patch(f"/api/admin/users/{admin_id}", json={"is_active": False}, headers=self.h(adm))
        self.assertEqual(r.status_code, 400)

    def test_model_promote_and_rollback_swap_the_serving_model(self):
        adm = self.login()
        first = self.c.get("/api/admin/models", headers=self.h(adm)).json["active"]
        rep = train.run(self.ml_cfg, demo=True, promote=False)
        self.assertEqual(self.c.get("/api/admin/models", headers=self.h(adm)).json["active"], first)
        r = self.c.post("/api/admin/models/promote", json={"run_id": rep["run_id"]}, headers=self.h(adm))
        self.assertEqual(r.status_code, 200, r.json)
        self.assertEqual(self.c.get("/api/config").json["model"]["run_id"], rep["run_id"])
        r = self.c.post("/api/admin/models/rollback", headers=self.h(adm))
        self.assertEqual(r.json["active"], first)
        self.assertEqual(self.c.get("/api/config").json["model"]["run_id"], first)
        self.assertEqual(self.c.post("/api/admin/models/promote", json={"run_id": "nope"},
                                     headers=self.h(adm)).status_code, 404)


class ProxyAwareRateLimit(Base):
    def test_lockout_is_per_client_ip_behind_a_proxy(self):
        s = Settings.from_env(**{**self.settings.__dict__, "trust_proxy": True})
        c = create_app(s, self.ml_cfg).test_client()
        bad = {"email": "shared@example.com", "password": "nope"}
        for _ in range(5):
            c.post("/api/auth/login", json=bad, headers={"X-Forwarded-For": "203.0.113.7"})
        locked = c.post("/api/auth/login", json=bad, headers={"X-Forwarded-For": "203.0.113.7"})
        other = c.post("/api/auth/login", json=bad, headers={"X-Forwarded-For": "198.51.100.9"})
        self.assertEqual(locked.status_code, 429)
        self.assertEqual(other.status_code, 401)  # a different client is not locked out


class MultiWorkerReload(Base):
    def test_store_follows_registry_changes_made_elsewhere(self):
        """Another gunicorn worker (or the CLI) promotes a model: this process must pick it up."""
        store = self.app.extensions["model_store"]
        first = store.run["run_id"]
        rep = train.run(self.ml_cfg, demo=True, promote=False)
        self.assertEqual(self.c.get("/api/config").json["model"]["run_id"], first)
        store.registry.promote(rep["run_id"])  # bypasses this worker's API entirely
        self.assertEqual(self.c.get("/api/config").json["model"]["run_id"], rep["run_id"])
        store.registry.promote(first)
        self.assertEqual(self.c.get("/api/config").json["model"]["run_id"], first)


class PlatformBehaviour(Base):
    def test_cors_allows_only_configured_origins(self):
        ok = self.c.get("/api/health", headers={"Origin": ORIGIN})
        self.assertEqual(ok.headers["Access-Control-Allow-Origin"], ORIGIN)
        bad = self.c.get("/api/health", headers={"Origin": "https://evil.example.com"})
        self.assertNotIn("Access-Control-Allow-Origin", bad.headers)
        pre = self.c.options("/api/predict", headers={"Origin": ORIGIN, "Access-Control-Request-Method": "POST"})
        self.assertEqual(pre.status_code, 204)

    def test_security_headers_and_json_errors(self):
        r = self.c.get("/api/does-not-exist")
        self.assertEqual(r.status_code, 404)
        self.assertEqual(r.json["error"]["code"], "not_found")
        self.assertEqual(r.headers["X-Content-Type-Options"], "nosniff")
        self.assertEqual(r.headers["Cache-Control"], "no-store")
        self.assertTrue(r.headers["X-Request-ID"])

    def test_metrics_exposition(self):
        self.c.get("/api/health")
        text = self.c.get("/metrics").get_data(as_text=True)
        self.assertIn("churnscope_http_requests_total", text)
        self.assertIn("churnscope_model_loaded 1", text)

    def test_metrics_token_protection(self):
        s = Settings.from_env(**{**self.settings.__dict__, "metrics_token": "scrape-me"})
        app = create_app(s, self.ml_cfg)
        self.assertEqual(app.test_client().get("/metrics").status_code, 401)
        ok = app.test_client().get("/metrics", headers={"Authorization": "Bearer scrape-me"})
        self.assertEqual(ok.status_code, 200)


class NoModel(unittest.TestCase):
    def test_api_degrades_cleanly_without_a_model(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = make_ml_config(Path(d))
            s = Settings.from_env(secret_key=SECRET, admin_email=ADMIN, admin_password=ADMIN_PW,
                                  database_path=str(Path(d) / "t.db"))
            c = create_app(s, cfg).test_client()
            self.assertEqual(c.get("/api/ready").status_code, 503)
            tok = c.post("/api/auth/login", json={"email": ADMIN, "password": ADMIN_PW}).json["token"]
            r = c.post("/api/predict", json=RECORD, headers={"Authorization": f"Bearer {tok}"})
            self.assertEqual(r.status_code, 503)
            self.assertEqual(r.json["error"]["code"], "model_unavailable")


class SettingsTests(unittest.TestCase):
    def test_production_refuses_weak_or_missing_config(self):
        with self.assertRaises(RuntimeError):
            Settings.from_env(env="production", secret_key="")
        with self.assertRaises(RuntimeError):
            Settings.from_env(env="production", secret_key="short")
        no_admin = dict(admin_email="", admin_password="", admin_password_hash="")  # ignore any local .env
        with self.assertRaises(RuntimeError):
            Settings.from_env(env="production", secret_key=SECRET, **no_admin)
        with self.assertRaises(RuntimeError):
            Settings.from_env(env="production", secret_key=SECRET, admin_email=ADMIN,
                              admin_password=ADMIN_PW, allowed_origins=("*",))
        Settings.from_env(env="production", secret_key=SECRET, admin_email=ADMIN, admin_password=ADMIN_PW)


class ValidationTests(unittest.TestCase):
    def test_case_insensitive_categories_and_senior_forms(self):
        clean, err = validate_customer({**RECORD, "Contract": "month-to-month", "SeniorCitizen": "Yes"})
        self.assertEqual(err, {})
        self.assertEqual((clean["Contract"], clean["SeniorCitizen"]), ("Month-to-month", "1"))

    def test_rejects_bad_numbers(self):
        for bad in ("abc", "nan", "inf", -1, 999):
            _, err = validate_customer({**RECORD, "MonthlyCharges": bad})
            self.assertIn("MonthlyCharges", err, bad)
        _, err = validate_customer({**RECORD, "tenure": 3.5})
        self.assertIn("tenure", err)

    def test_no_internet_normalises_addons(self):
        clean, err = validate_customer({**RECORD, "InternetService": "No", "OnlineSecurity": "Yes"})
        self.assertEqual(err, {})
        self.assertEqual(clean["OnlineSecurity"], "No internet service")

    def test_internet_customer_cannot_have_no_internet_service_addon(self):
        _, err = validate_customer({**RECORD, "TechSupport": "No internet service"})
        self.assertIn("TechSupport", err)

    def test_missing_fields_reported(self):
        _, err = validate_customer({})
        self.assertIn("tenure", err)
        self.assertNotIn("TotalCharges", err)


class ConsistencyTests(unittest.TestCase):
    def test_thresholds(self):
        base = {"tenure": 10, "MonthlyCharges": 50.0}
        self.assertEqual(consistency_warnings({**base, "TotalCharges": 480.0}, True), [])
        self.assertTrue(consistency_warnings({**base, "TotalCharges": 100.0}, True))
        self.assertTrue(consistency_warnings({**base, "TotalCharges": 2000.0}, True))
        self.assertEqual(consistency_warnings({"tenure": 1, "MonthlyCharges": 50.0, "TotalCharges": 5.0}, True), [])
        self.assertEqual(consistency_warnings({**base, "TotalCharges": 100.0}, False), [])


class ActionTests(unittest.TestCase):
    def test_no_actions_for_low_risk_and_capped_otherwise(self):
        self.assertEqual(suggest_actions(RECORD, "Low"), [])
        acts = suggest_actions(RECORD, "Critical")
        self.assertLessEqual(len(acts), 3)
        self.assertIn("Prioritise", acts[0])


if __name__ == "__main__":
    unittest.main()
