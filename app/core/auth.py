"""Framework-free session, CSRF and cookie primitives.

Consumed by the auth service, API routes and gate middleware. Keeping the
token/CSRF/cookie rules here lets persistence and HTTP layers share one
definition without importing FastAPI or SQLAlchemy.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from typing import Any

SESSION_COOKIE = "dossier_session"
CSRF_HEADER = "X-CSRF-Token"
# Fleet session lifetime: idle 12h, absolute max 7d, touch at most once/60s.
SESSION_IDLE_SECONDS = 43_200
SESSION_MAX_SECONDS = 604_800
SESSION_TOUCH_SECONDS = 60


def new_session_token() -> str:
    """A fresh opaque session cookie token (never stored raw at rest)."""

    return secrets.token_urlsafe(32)


def hash_session_token(raw_token: str) -> str:
    """The sha256 hex digest persisted in place of the raw session token."""

    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def new_csrf_token() -> str:
    """A fresh random CSRF token bound to a session at creation."""

    return secrets.token_urlsafe(32)


def constant_time_equals(left: object, right: object) -> bool:
    """Constant-time equality for token/CSRF text, unicode-safe.

    Both operands are encoded to UTF-8 bytes before ``compare_digest``,
    because comparing ``str`` values raises TypeError on non-ASCII input.
    Non-string or missing operands never compare equal.
    """

    if not isinstance(left, str) or not isinstance(right, str):
        return False
    return hmac.compare_digest(left.encode("utf-8"), right.encode("utf-8"))


def cookie_secure_for(cookie_secure: bool, scheme: str) -> bool:
    """Secure cookie flag: always when configured, else https requests only."""

    return bool(cookie_secure) or scheme.strip().lower() == "https"


def cookie_args(*, max_age: int, secure: bool = False) -> dict[str, Any]:
    """Keyword arguments for setting an auth cookie (``Response.set_cookie``).

    Auth cookies are always HttpOnly, Path=/, SameSite=Lax; Secure follows
    the caller's resolved flag.
    """

    return {
        "path": "/",
        "max_age": max_age,
        "httponly": True,
        "secure": bool(secure),
        "samesite": "lax",
    }


def clear_cookie_args(*, secure: bool = False) -> dict[str, Any]:
    """Keyword arguments for clearing an auth cookie (max_age=0)."""

    return cookie_args(max_age=0, secure=secure)
