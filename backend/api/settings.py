"""Runtime settings from environment variables (and an optional backend/.env file)."""
from __future__ import annotations

import logging
import os
import secrets
from dataclasses import dataclass, replace
from pathlib import Path

from churnscope import BACKEND_ROOT

log = logging.getLogger(__name__)


def _load_dotenv(path: Path) -> None:
    """Tiny .env reader (real environment variables always win)."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _csv(value: str) -> tuple[str, ...]:
    return tuple(v.strip() for v in value.split(",") if v.strip())


@dataclass(frozen=True)
class Settings:
    env: str = "development"
    secret_key: str = ""
    admin_email: str = ""
    admin_password: str = ""
    admin_password_hash: str = ""
    google_client_id: str = ""
    google_allowed_domains: tuple[str, ...] = ()
    allowed_origins: tuple[str, ...] = (
        "http://localhost:8080", "http://127.0.0.1:8080", "http://localhost:5173", "http://127.0.0.1:5173")
    database_path: str = "data/churnscope.db"
    token_ttl_minutes: int = 480
    max_batch_rows: int = 5000
    max_content_mb: int = 5
    metrics_token: str = ""
    trust_proxy: bool = False   # set when running behind nginx so rate limits see real client IPs

    @property
    def is_production(self) -> bool:
        return self.env == "production"

    @classmethod
    def from_env(cls, **overrides) -> "Settings":
        _load_dotenv(BACKEND_ROOT / ".env")
        e = os.environ.get
        s = cls(
            env=e("APP_ENV", "development").lower(),
            secret_key=e("SECRET_KEY", ""),
            admin_email=e("ADMIN_EMAIL", "").strip().lower(),
            admin_password=e("ADMIN_PASSWORD", ""),
            admin_password_hash=e("ADMIN_PASSWORD_HASH", ""),
            google_client_id=e("GOOGLE_CLIENT_ID", "").strip(),
            google_allowed_domains=_csv(e("GOOGLE_ALLOWED_DOMAINS", "")),
            allowed_origins=_csv(e("ALLOWED_ORIGINS", ",".join(cls.allowed_origins))),
            database_path=e("DATABASE_PATH", cls.database_path),
            token_ttl_minutes=int(e("TOKEN_TTL_MINUTES", cls.token_ttl_minutes)),
            max_batch_rows=int(e("MAX_BATCH_ROWS", cls.max_batch_rows)),
            metrics_token=e("METRICS_TOKEN", ""),
            trust_proxy=e("TRUST_PROXY", "").lower() in ("1", "true", "yes"),
        )
        if overrides:
            s = replace(s, **overrides)
        if not s.secret_key:
            if s.is_production:
                raise RuntimeError("SECRET_KEY is required when APP_ENV=production")
            s = replace(s, secret_key=secrets.token_hex(32))
            log.warning("SECRET_KEY not set: using a random key (tokens reset on every restart)")
        if s.is_production:
            if len(s.secret_key) < 32:
                raise RuntimeError("SECRET_KEY must be at least 32 characters in production")
            if not (s.admin_email and (s.admin_password or s.admin_password_hash)):
                raise RuntimeError("ADMIN_EMAIL and ADMIN_PASSWORD(_HASH) are required in production")
            if "*" in s.allowed_origins:
                raise RuntimeError("ALLOWED_ORIGINS must not contain '*'")
        return s
