"""Authentication: password (admin), Google ID-token verification, JWT sessions, rate limiting."""
from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from functools import wraps

import jwt
from flask import current_app, g, request
from werkzeug.security import check_password_hash, generate_password_hash

from api import db

ISSUER = "churnscope"
GOOGLE_ISSUERS = ("https://accounts.google.com", "accounts.google.com")
GOOGLE_JWKS = "https://www.googleapis.com/oauth2/v3/certs"
# Used to burn the same time for unknown emails as for real ones (no user enumeration by timing)
_DUMMY_HASH = generate_password_hash("not-a-real-password")


class AuthError(Exception):
    def __init__(self, message: str, status: int = 401, code: str = "unauthorized", headers: dict | None = None):
        super().__init__(message)
        self.message, self.status, self.code, self.headers = message, status, code, headers or {}


# ---- passwords -----------------------------------------------------------------------------
def hash_password(password: str) -> str:
    return generate_password_hash(password)


def verify_password(user, password: str) -> bool:
    stored = user["password_hash"] if user is not None and user["password_hash"] else _DUMMY_HASH
    ok = check_password_hash(stored, password)
    return bool(ok and user is not None and user["password_hash"])


# ---- JWT sessions --------------------------------------------------------------------------
def issue_token(settings, user) -> str:
    now = int(time.time())
    claims = {
        "iss": ISSUER, "sub": str(user["id"]), "role": user["role"], "email": user["email"],
        "iat": now, "exp": now + settings.token_ttl_minutes * 60,
    }
    return jwt.encode(claims, settings.secret_key, algorithm="HS256")


def decode_token(settings, token: str) -> dict:
    try:
        return jwt.decode(token, settings.secret_key, algorithms=["HS256"], issuer=ISSUER,
                          options={"require": ["exp", "iat", "sub", "iss"]})
    except jwt.PyJWTError as exc:
        raise AuthError("Session expired or invalid. Please sign in again.") from exc


def require_auth(role: str | None = None):
    """Route decorator: valid bearer token + active account (+ optional role)."""
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            header = request.headers.get("Authorization", "")
            if not header.startswith("Bearer "):
                raise AuthError("Authentication required.")
            claims = decode_token(current_app.extensions["settings"], header[7:].strip())
            user = db.user_by_id(int(claims["sub"]))
            if user is None or not user["is_active"]:
                raise AuthError("Account not found or disabled.")
            if role and user["role"] != role:
                raise AuthError("You do not have permission to do that.", 403, "forbidden")
            g.user = user
            return fn(*args, **kwargs)
        return wrapper
    return decorator


# ---- rate limiting -------------------------------------------------------------------------
class RateLimiter:
    """Sliding-window failure counter (in-process; use Redis when running several workers)."""

    def __init__(self, max_failures: int = 5, window_s: int = 900):
        self.max_failures, self.window_s = max_failures, window_s
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def _prune(self, key: str, now: float) -> deque:
        q = self._hits[key]
        while q and now - q[0] > self.window_s:
            q.popleft()
        return q

    def retry_after(self, key: str) -> int:
        with self._lock:
            now = time.time()
            q = self._prune(key, now)
            if len(q) >= self.max_failures:
                return max(1, int(self.window_s - (now - q[0])))
            return 0

    def fail(self, key: str) -> None:
        with self._lock:
            self._prune(key, time.time()).append(time.time())

    def reset(self, key: str) -> None:
        with self._lock:
            self._hits.pop(key, None)


# ---- Google sign-in ------------------------------------------------------------------------
class GoogleVerifier:
    """Verifies a Google Identity Services ID token locally against Google's public keys."""

    def __init__(self, client_id: str, key_resolver=None):
        self.client_id = client_id
        self._resolver = key_resolver
        self._jwk_client = None

    def _key(self, token: str):
        if self._resolver:
            return self._resolver(token)
        if self._jwk_client is None:
            self._jwk_client = jwt.PyJWKClient(GOOGLE_JWKS, cache_keys=True)
        return self._jwk_client.get_signing_key_from_jwt(token).key

    def verify(self, credential: str) -> dict:
        if not self.client_id:
            raise AuthError("Google sign-in is not configured on this server.", 503, "google_disabled")
        try:
            claims = jwt.decode(
                credential, self._key(credential), algorithms=["RS256"], audience=self.client_id,
                options={"require": ["exp", "iat", "aud", "iss", "sub"]}, leeway=10,
            )
        except (jwt.PyJWTError, jwt.PyJWKClientError) as exc:
            raise AuthError("Google sign-in failed. Please try again.") from exc
        if claims.get("iss") not in GOOGLE_ISSUERS:
            raise AuthError("Google sign-in failed. Please try again.")
        if not claims.get("email") or claims.get("email_verified") is not True:
            raise AuthError("Your Google email address is not verified.", 403, "email_unverified")
        return claims


def client_key(email: str) -> str:
    return f"{request.remote_addr}|{email.lower()}"
