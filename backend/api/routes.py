"""HTTP routes. Business logic stays in churnscope/; this layer validates, authorises, logs."""
from __future__ import annotations

import csv
import io
import logging
from hmac import compare_digest

from flask import Blueprint, current_app, g, jsonify, request

from api import db
from api.actions import suggest_actions
from api.auth import AuthError, client_key, issue_token, require_auth, verify_password
from api.validation import consistency_warnings, validate_customer
from churnscope.schema import ALLOWED, CATEGORICAL, NUMERIC

log = logging.getLogger(__name__)
bp = Blueprint("api", __name__, url_prefix="/api")


# ---- helpers -------------------------------------------------------------------------------
def _err(message: str, status: int = 400, code: str = "bad_request", **extra):
    return jsonify({"error": {"code": code, "message": message, **extra}}), status


def _json_body() -> dict:
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise AuthError("Request body must be a JSON object.", 400, "bad_request")
    return body


def _store():
    return current_app.extensions["model_store"]


def _need_model():
    if not _store().ready:
        raise AuthError(_store().error or "Model not loaded.", 503, "model_unavailable")
    return _store().model


def _public_user(u) -> dict:
    return {"id": u["id"], "email": u["email"], "name": u["name"], "role": u["role"],
            "picture": u["picture"], "provider": u["provider"]}


def _session(user) -> dict:
    settings = current_app.extensions["settings"]
    db.touch_login(user["id"])
    return {"token": issue_token(settings, user), "user": _public_user(user),
            "expires_in": settings.token_ttl_minutes * 60}


# ---- public --------------------------------------------------------------------------------
@bp.get("/health")
def health():
    return jsonify({"status": "ok"})


@bp.get("/ready")
def ready():
    ok = _store().ready
    return jsonify({"ready": ok, "error": None if ok else _store().error}), (200 if ok else 503)


@bp.get("/config")
def public_config():
    s = current_app.extensions["settings"]
    return jsonify({
        "app": "ChurnScope",
        "google_client_id": s.google_client_id or None,
        "model": _store().info(),
        "schema": {"numeric": NUMERIC, "categorical": CATEGORICAL, "allowed": ALLOWED},
    })


# ---- auth ----------------------------------------------------------------------------------
@bp.post("/auth/login")
def login():
    body = _json_body()
    email = str(body.get("email", "")).strip().lower()
    password = str(body.get("password", ""))
    if not email or not password:
        return _err("Email and password are required.", 400, "bad_request")
    limiter, metrics = current_app.extensions["limiter"], current_app.extensions["metrics"]
    key = client_key(email)
    wait = limiter.retry_after(key)
    if wait:
        raise AuthError("Too many failed attempts. Try again later.", 429, "rate_limited",
                        {"Retry-After": str(wait)})
    user = db.user_by_email(email)
    if not verify_password(user, password) or not user["is_active"]:
        limiter.fail(key)
        metrics.inc("churnscope_login_failures_total")
        raise AuthError("Invalid email or password.")
    limiter.reset(key)
    return jsonify(_session(user))


@bp.post("/auth/google")
def google_login():
    body = _json_body()
    credential = str(body.get("credential", ""))
    if not credential:
        return _err("Missing Google credential.", 400, "bad_request")
    settings = current_app.extensions["settings"]
    claims = current_app.extensions["google_verifier"].verify(credential)
    email = claims["email"].strip().lower()
    domains = settings.google_allowed_domains
    if domains and email.rsplit("@", 1)[-1] not in domains:
        raise AuthError("Your Google account's domain is not allowed.", 403, "domain_not_allowed")
    existing = db.user_by_email(email)
    if existing is not None and not existing["is_active"]:
        raise AuthError("Account not found or disabled.")
    # The configured admin email is admin through Google too (email is verified by Google)
    role = "admin" if email == settings.admin_email else (existing["role"] if existing else "user")
    user = db.upsert_user(email, claims.get("name", ""), role, None, "google", claims.get("picture"))
    return jsonify(_session(user))


@bp.get("/auth/me")
@require_auth()
def me():
    return jsonify({"user": _public_user(g.user)})


# ---- prediction ----------------------------------------------------------------------------
@bp.post("/predict")
@require_auth()
def predict():
    body = _json_body()
    model = _need_model()
    clean, errors = validate_customer(body)
    if errors:
        return _err("Some fields need attention.", 422, "validation_error", fields=errors)
    result = model.predict_one(clean)
    run_id = _store().run["run_id"]
    out = {**result, "model": {"run_id": run_id, "data_source": _store().report["data_source"]},
           "drivers": model.explain_one(clean),
           "suggested_actions": suggest_actions(clean, result["risk_tier"]),
           "warnings": consistency_warnings(clean, total_provided=str(body.get("TotalCharges", "")).strip() != ""),
           "normalized_input": clean}
    db.add_prediction(g.user["id"], run_id, result, clean)
    current_app.extensions["metrics"].inc("churnscope_predictions_total", tier=result["risk_tier"])
    return jsonify(out)


@bp.post("/explain")
@require_auth()
def explain():
    body = _json_body()
    model = _need_model()
    clean, errors = validate_customer(body)
    if errors:
        return _err("Some fields need attention.", 422, "validation_error", fields=errors)
    return jsonify({"drivers": model.explain_one(clean, top_k=int(request.args.get("top_k", 8))),
                    "method": "what-if attribution versus a background sample of customers (not additive, not causal)"})


@bp.post("/predict/batch")
@require_auth()
def predict_batch():
    import pandas as pd

    model = _need_model()
    settings = current_app.extensions["settings"]
    upload = request.files.get("file")
    if upload is None or not upload.filename:
        return _err("Upload a CSV file in the 'file' field.", 400, "bad_request")
    try:
        text = upload.read().decode("utf-8-sig")
        rows = list(csv.DictReader(io.StringIO(text)))
    except (UnicodeDecodeError, csv.Error):
        return _err("Could not read the file. Save it as a UTF-8 CSV.", 400, "bad_file")
    if not rows:
        return _err("The CSV has no data rows.", 400, "bad_file")
    if len(rows) > settings.max_batch_rows:
        return _err(f"Too many rows ({len(rows)}). The limit is {settings.max_batch_rows}.", 413, "too_large")

    valid: list[tuple[int, str, dict]] = []
    problems: list[dict] = []
    for i, raw in enumerate(rows, start=2):  # row 1 is the header
        clean, errors = validate_customer(raw)
        if errors:
            problems.append({"row": i, "errors": errors})
        else:
            valid.append((i, (raw.get("customerID") or "").strip()[:64], clean))

    scored: list[dict] = []
    if valid:
        res = model.predict_df(pd.DataFrame([c for _, _, c in valid]))
        for (row, cid, _), (_, r) in zip(valid, res.iterrows()):
            scored.append({"row": row, "customerID": cid,
                           "churn_probability": float(r["churn_probability"]),
                           "predicted_churn": bool(r["predicted_churn"]), "risk_tier": r["risk_tier"]})
    flagged = sum(s["predicted_churn"] for s in scored)
    tiers = {t: sum(1 for s in scored if s["risk_tier"] == t) for t in ("Low", "Medium", "High", "Critical")}
    summary = {
        "n_rows": len(rows), "n_scored": len(scored), "n_invalid": len(problems), "n_flagged": flagged,
        "mean_probability": round(sum(s["churn_probability"] for s in scored) / len(scored), 4) if scored else None,
        "tiers": tiers, "threshold": model.threshold,
    }
    db.add_batch(g.user["id"], _store().run["run_id"], upload.filename, len(rows), len(scored), flagged)
    current_app.extensions["metrics"].inc("churnscope_batch_rows_total", float(len(scored)))
    return jsonify({"summary": summary, "rows": scored, "errors": problems[:50],
                    "errors_truncated": len(problems) > 50,
                    "model": {"run_id": _store().run["run_id"], "data_source": _store().report["data_source"]}})


# ---- model information ---------------------------------------------------------------------
@bp.get("/model/report")
@require_auth()
def model_report():
    _need_model()
    return jsonify(_store().report)


@bp.get("/history")
@require_auth()
def history():
    import json

    limit = max(1, min(int(request.args.get("limit", 50)), 200))
    scope_all = g.user["role"] == "admin" and request.args.get("all") == "1"
    uid = None if scope_all else g.user["id"]
    preds = [{
        "id": r["id"], "created_at": r["created_at"], "risk_tier": r["risk_tier"],
        "probability": r["probability"], "predicted_churn": bool(r["predicted_churn"]),
        "run_id": r["run_id"], "user": r["email"],
        "input": {k: json.loads(r["input_json"]).get(k) for k in
                  ("tenure", "Contract", "InternetService", "MonthlyCharges")},
    } for r in db.recent_predictions(uid, limit)]
    batches = [dict(r) for r in db.recent_batches(uid, limit)]
    return jsonify({"predictions": preds, "batches": batches})


# ---- admin ---------------------------------------------------------------------------------
@bp.get("/admin/users")
@require_auth("admin")
def admin_users():
    return jsonify({"users": [dict(u) for u in db.list_users()]})


@bp.patch("/admin/users/<int:uid>")
@require_auth("admin")
def admin_user_update(uid: int):
    body = _json_body()
    target = db.user_by_id(uid)
    if target is None:
        return _err("User not found.", 404, "not_found")
    if target["role"] == "admin" or target["id"] == g.user["id"]:
        return _err("Admin accounts cannot be disabled here.", 400, "bad_request")
    if not isinstance(body.get("is_active"), bool):
        return _err("'is_active' (true/false) is required.", 400, "bad_request")
    db.set_active(uid, body["is_active"])
    return jsonify({"ok": True})


@bp.get("/admin/stats")
@require_auth("admin")
def admin_stats():
    return jsonify(db.stats())


@bp.get("/admin/models")
@require_auth("admin")
def admin_models():
    store = _store()
    active = (store.registry.active() or {}).get("run_id")
    return jsonify({"active": active, "runs": store.registry.runs()[::-1]})


@bp.post("/admin/models/promote")
@require_auth("admin")
def admin_promote():
    run_id = str(_json_body().get("run_id", ""))
    try:
        _store().registry.promote(run_id)
    except KeyError:
        return _err("Unknown model run.", 404, "not_found")
    ok = _store().load()
    return jsonify({"ok": ok, "model": _store().info()}), (200 if ok else 500)


@bp.post("/admin/models/rollback")
@require_auth("admin")
def admin_rollback():
    try:
        new_active = _store().registry.rollback()
    except RuntimeError as exc:
        return _err(str(exc), 400, "bad_request")
    ok = _store().load()
    return jsonify({"ok": ok, "active": new_active, "model": _store().info()}), (200 if ok else 500)


# ---- metrics (outside /api, registered by the app factory) ----------------------------------
def metrics_view():
    s = current_app.extensions["settings"]
    if s.metrics_token:
        given = request.headers.get("Authorization", "").removeprefix("Bearer ")
        if not compare_digest(given, s.metrics_token):
            return _err("Unauthorized.", 401, "unauthorized")
    m = current_app.extensions["metrics"]
    m.set_gauge("churnscope_model_loaded", 1.0 if _store().ready else 0.0)
    return current_app.response_class(m.render(), mimetype="text/plain; version=0.0.4")
