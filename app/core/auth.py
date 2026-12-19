"""Dossier auth policy over the shared quoin_auth primitives.

Consumed by the auth service, API routes and gate middleware. Dossier owns
the policy named here (cookie name, CSRF header, session lifetimes); the
framework-free primitives themselves -- constant-time text compare,
session-token mint/hash and cookie attribute dictionaries -- are the exact
pinned `quoin_auth` implementations, re-exported so persistence and HTTP
layers keep one import surface without a second local copy.
"""

from __future__ import annotations

import secrets
from typing import Any

from quoin_auth import constant_time_equals, hash_session_token, new_session_token
from quoin_auth import cookies as _cookies

SESSION_COOKIE = "dossier_session"
CSRF_HEADER = "X-CSRF-Token"
# Fleet session lifetime: idle 12h, absolute max 7d, touch at most once/60s.
SESSION_IDLE_SECONDS = 43_200
SESSION_MAX_SECONDS = 604_800
SESSION_TOUCH_SECONDS = 60


def new_csrf_token() -> str:
    """A fresh random CSRF token bound to a session at creation."""

    return secrets.token_urlsafe(32)


def cookie_secure_for(cookie_secure: bool, scheme: str) -> bool:
    """Secure cookie flag: always when configured, else https requests only."""

    return _cookies.cookie_secure_for(configured=cookie_secure, scheme=scheme)


def cookie_args(*, max_age: int, secure: bool = False) -> dict[str, Any]:
    """Keyword arguments for setting an auth cookie (``Response.set_cookie``).

    Dossier policy: auth cookies are always HttpOnly, Path=/, SameSite=Lax;
    Secure follows the caller's resolved flag.
    """

    return _cookies.cookie_args(
        max_age=max_age,
        httponly=True,
        secure=secure,
        samesite="lax",
        path="/",
    )


def clear_cookie_args(*, secure: bool = False) -> dict[str, Any]:
    """Keyword arguments for clearing an auth cookie (max_age=0)."""

    return _cookies.clear_cookie_args(
        httponly=True,
        secure=secure,
        samesite="lax",
        path="/",
    )


__all__ = [
    "CSRF_HEADER",
    "SESSION_COOKIE",
    "SESSION_IDLE_SECONDS",
    "SESSION_MAX_SECONDS",
    "SESSION_TOUCH_SECONDS",
    "clear_cookie_args",
    "constant_time_equals",
    "cookie_args",
    "cookie_secure_for",
    "hash_session_token",
    "new_csrf_token",
    "new_session_token",
]
