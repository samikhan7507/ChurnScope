"""ChurnScope HTTP API (Flask application factory)."""
from __future__ import annotations

import logging
import time
import uuid

from flask import Flask, g, jsonify, request
from werkzeug.middleware.proxy_fix import ProxyFix

from api import db
from api.auth import AuthError, GoogleVerifier, RateLimiter, hash_password
from api.metrics import Metrics
from api.model_store import ModelStore
from api.routes import bp, metrics_view
from api.settings import Settings
from churnscope import get_logger, load_config, resolve

log = get_logger("api")


def create_app(settings: Settings | None = None, ml_config: dict | None = None,
               google_key_resolver=None) -> Flask:
    settings = settings or Settings.from_env()
    ml_config = ml_config or load_config()

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = settings.max_content_mb * 1024 * 1024
    app.config["DATABASE_PATH"] = str(resolve(settings.database_path))
    app.json.sort_keys = False
    if settings.trust_proxy:  # trust exactly one proxy hop (nginx sets X-Forwarded-For itself)
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1)

    store = ModelStore(ml_config)
    store.load()
    metrics = Metrics()
    app.extensions.update(
        settings=settings, model_store=store, metrics=metrics, limiter=RateLimiter(),
        google_verifier=GoogleVerifier(settings.google_client_id, google_key_resolver),
    )

    db.init_db(app.config["DATABASE_PATH"])
    _seed_admin(app, settings)
    app.teardown_appcontext(db.close_db)
    app.register_blueprint(bp)
    app.add_url_rule("/metrics", "metrics", metrics_view)
    _install_hooks(app, settings, metrics)
    _install_error_handlers(app)
    return app


def _seed_admin(app: Flask, settings: Settings) -> None:
    """The admin account comes from env vars; only a salted hash is stored in the database."""
    if not settings.admin_email:
        log.warning("ADMIN_EMAIL not set: no admin account was created")
        return
    pw_hash = settings.admin_password_hash or (
        hash_password(settings.admin_password) if settings.admin_password else None)
    with app.app_context():
        db.upsert_user(settings.admin_email, "Admin", "admin", pw_hash, "password")
    if pw_hash is None:
        log.warning("Admin %s exists but has no password (Google sign-in only)", settings.admin_email)


def _install_hooks(app: Flask, settings: Settings, metrics: Metrics) -> None:
    @app.before_request
    def _start():
        g.start = time.perf_counter()
        store = app.extensions["model_store"]
        if request.path != "/api/health":
            store.refresh_if_changed()
        g.request_id = request.headers.get("X-Request-ID", uuid.uuid4().hex[:16])
        if request.method == "OPTIONS":  # CORS preflight
            return app.response_class(status=204)
        return None

    @app.after_request
    def _finish(resp):
        origin = request.headers.get("Origin")
        if origin and origin in settings.allowed_origins:
            resp.headers["Access-Control-Allow-Origin"] = origin
            resp.headers["Access-Control-Allow-Headers"] = "Authorization, Content-Type"
            resp.headers["Access-Control-Allow-Methods"] = "GET, POST, PATCH, OPTIONS"
            resp.headers["Access-Control-Max-Age"] = "600"
            resp.headers["Access-Control-Expose-Headers"] = "Retry-After, X-Request-ID"
            resp.headers.add("Vary", "Origin")
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Referrer-Policy"] = "no-referrer"
        resp.headers["Cache-Control"] = "no-store"
        resp.headers["X-Request-ID"] = getattr(g, "request_id", "-")
        route = request.url_rule.rule if request.url_rule else "unmatched"
        elapsed = time.perf_counter() - getattr(g, "start", time.perf_counter())
        metrics.inc("churnscope_http_requests_total", method=request.method, route=route, status=resp.status_code)
        metrics.inc("churnscope_http_request_seconds_sum", elapsed, route=route)
        metrics.inc("churnscope_http_request_seconds_count", route=route)
        return resp


def _install_error_handlers(app: Flask) -> None:
    def body(code: str, message: str):
        return jsonify({"error": {"code": code, "message": message}})

    @app.errorhandler(AuthError)
    def _auth(e: AuthError):
        resp = body(e.code, e.message)
        resp.status_code = e.status
        for k, v in e.headers.items():
            resp.headers[k] = v
        return resp

    for status, code, msg in [(400, "bad_request", "Bad request."), (404, "not_found", "Not found."),
                              (405, "method_not_allowed", "Method not allowed."),
                              (413, "too_large", "The upload is too large.")]:
        app.register_error_handler(status, lambda e, s=status, c=code, m=msg: (body(c, m), s))

    @app.errorhandler(Exception)
    def _unhandled(e):
        rid = getattr(g, "request_id", "-")
        logging.getLogger("api").exception("Unhandled error (request %s)", rid)
        resp = body("internal_error", f"Something went wrong. Reference: {rid}")
        resp.status_code = 500
        return resp
