"""API-token policy: ``dos_`` format, hashing, scopes, expiry and Bearer rules.

Pure stdlib (no ``app`` imports) so the same policy is unit-testable without a
database and reusable by the middleware, the service and the API layer.

Plaintext tokens are ``dos_`` plus 32 urlsafe bytes (256 bits of entropy) and
are shown exactly once at creation; only their SHA-256 hex digest is stored
(see :class:`app.models.auth.AuthToken`). Scopes are ``read``/``write``
(write implies read) for v1. Every token expires: 90 days by default, 365 at
most.
"""

from __future__ import annotations

import hashlib
import re
import secrets
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

#: Recognizable prefix; never a security check (the hash lookup is).
API_TOKEN_PREFIX = "dos_"
#: ``secrets.token_urlsafe(32)`` carries 256 bits of entropy.
API_TOKEN_ENTROPY_BYTES = 32
#: SHA-256 hex digest length stored in ``auth_tokens.token_hash``.
API_TOKEN_HASH_LENGTH = 64

SCOPE_READ = "read"
SCOPE_WRITE = "write"
API_TOKEN_SCOPES: tuple[str, ...] = (SCOPE_READ, SCOPE_WRITE)

#: Default and maximum lifetime for tokens created through the API.
DEFAULT_TTL = timedelta(days=90)
MAX_TTL = timedelta(days=365)
#: ``last_used_at`` writes are throttled to one per window per token.
LAST_USED_THROTTLE = timedelta(minutes=1)
#: Reminder thresholds (advisory only; they never affect validity).
ROTATION_AGE = timedelta(days=90)
EXPIRY_WARNING = timedelta(days=30)

SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})

#: A validated Bearer token may never call these path families: instance
#: settings (OIDC enable/disable and issuer live there), first-run setup,
#: token management itself, and the OIDC/login/logout lifecycle. Both the
#: legacy ``/api`` paths and the public ``/api/v1`` namespace are covered.
TOKEN_FORBIDDEN_PREFIXES: tuple[str, ...] = (
    "/api/settings",
    "/api/setup",
    "/setup",
    "/api/auth/tokens",
    "/api/auth/oidc",
    "/api/auth/logout",
    "/api/v1/settings",
    "/api/v1/setup",
    "/api/v1/auth",
)

#: Editor capability routes mint or consume a per-session editor token that
#: bypasses normal scopes, so API tokens may never reach them. The family is
#: anchored on the ``edit`` segment after one episode id - never a broad
#: ``/api/episodes`` prefix, which would also forbid ordinary episode reads.
_EDITOR_CAPABILITY_PATH = re.compile(r"^/api(?:/v1)?/episodes/[^/]+/edit(?:/|$)")

#: The only legacy auth path a Bearer token may call: the public session probe.
#: Everything else under ``/api/auth`` is fail-closed forbidden, so a future
#: legacy auth route is unreachable by tokens by default.
_LEGACY_AUTH_PREFIX = "/api/auth"
_TOKEN_ALLOWED_AUTH_PATHS = frozenset({"/api/auth/session"})

#: CSRF is never waived for these even when a Bearer token validated:
#: login/logout, OIDC, bootstrap/setup.
CSRF_NEVER_EXEMPT_PREFIXES: tuple[str, ...] = (
    "/api/auth/oidc",
    "/api/auth/logout",
    "/api/setup",
    "/setup",
    "/api/v1/auth/oidc",
    "/api/v1/auth/logout",
    "/api/v1/setup",
)


def generate_api_token() -> str:
    """A fresh plaintext token; callers show it once and store only its hash."""

    return API_TOKEN_PREFIX + secrets.token_urlsafe(API_TOKEN_ENTROPY_BYTES)


def hash_api_token(plaintext: str) -> str:
    """The SHA-256 hex digest persisted for *plaintext* (never the token)."""

    return hashlib.sha256(plaintext.encode("utf-8")).hexdigest()


def is_bearer_scheme(header: str | None) -> bool:
    """Whether an Authorization header names the Bearer scheme (even empty)."""

    if not isinstance(header, str):
        return False
    scheme, _, _credential = header.partition(" ")
    return scheme.strip().lower() == "bearer"


def bearer_token(header: str | None) -> str | None:
    """The Bearer credential, or None when absent/blank/another scheme."""

    if not is_bearer_scheme(header):
        return None
    _scheme, _, credential = str(header).partition(" ")
    return credential.strip() or None


def is_editor_capability_path(path: str) -> bool:
    """Whether *path* is an editor capability route for one episode."""

    return _EDITOR_CAPABILITY_PATH.match(path) is not None


def is_token_forbidden_path(path: str) -> bool:
    """Whether a validated API token may never call *path*."""

    if path.startswith(TOKEN_FORBIDDEN_PREFIXES):
        return True
    if is_editor_capability_path(path):
        return True
    # Fail closed for the legacy auth tree: only the exact session probe is
    # token-callable, so a future ``/api/auth/*`` route is forbidden by default.
    if path == _LEGACY_AUTH_PREFIX or path.startswith(_LEGACY_AUTH_PREFIX + "/"):
        return path not in _TOKEN_ALLOWED_AUTH_PATHS
    return False


def is_csrf_never_exempt_path(path: str) -> bool:
    """Whether CSRF stays mandatory even for a validated Bearer token."""

    return path.startswith(CSRF_NEVER_EXEMPT_PREFIXES)


def normalize_scopes(raw: Iterable[str] | None) -> list[str]:
    """Validate and normalise requested scopes; raises ``ValueError``.

    Accepted: None/empty (defaults to ``["read"]``) or a list drawn from
    ``{"read", "write"}``. Duplicates collapse, order is read-then-write.
    """

    if raw is None:
        return [SCOPE_READ]
    if isinstance(raw, str):
        raise ValueError("scopes must be a list of strings")
    items = list(raw)
    if any(not isinstance(item, str) for item in items):
        raise ValueError("scopes must be a list of strings")
    unknown = sorted({item for item in items if item not in API_TOKEN_SCOPES})
    if unknown:
        raise ValueError(f"unknown scope(s): {', '.join(unknown)}")
    if not items:
        return [SCOPE_READ]
    return [scope for scope in API_TOKEN_SCOPES if scope in items]


def scope_allows(scopes: Iterable[str], method: str) -> bool:
    """Safe methods need read or write; unsafe methods need write."""

    held = set(scopes)
    if method.upper() in SAFE_METHODS:
        return bool(held & set(API_TOKEN_SCOPES))
    return SCOPE_WRITE in held


def resolve_expiry(expires_at: datetime | None, *, now: datetime) -> datetime:
    """Validate a requested expiry, applying the 90-day default.

    Raises ``ValueError`` for a naive datetime, a past/now instant or a
    lifetime beyond :data:`MAX_TTL`.
    """

    if expires_at is None:
        return now + DEFAULT_TTL
    if expires_at.tzinfo is None or expires_at.utcoffset() is None:
        raise ValueError("expires_at must include a timezone offset")
    if expires_at <= now:
        raise ValueError("expires_at must be in the future")
    if expires_at > now + MAX_TTL:
        raise ValueError("expires_at must be at most 365 days in the future")
    return expires_at


@dataclass(frozen=True, slots=True)
class RotationReminder:
    """Advisory rotation metadata computed on reads; never affects validity."""

    age_days: int
    days_until_expiry: int | None
    rotation_due: bool
    reasons: tuple[str, ...]


def rotation_reminder(
    created_at: datetime, expires_at: datetime | None, *, now: datetime
) -> RotationReminder:
    """Age/expiry warnings for one token (90-day age, 30-day expiry window)."""

    age = now - created_at
    age_days = max(age.days, 0)
    days_until_expiry = max((expires_at - now).days, 0) if expires_at is not None else None
    reasons: list[str] = []
    if age >= ROTATION_AGE:
        reasons.append("age")
    if days_until_expiry is not None and days_until_expiry <= EXPIRY_WARNING.days:
        reasons.append("expiry")
    return RotationReminder(
        age_days=age_days,
        days_until_expiry=days_until_expiry,
        rotation_due=bool(reasons),
        reasons=tuple(reasons),
    )


def utcnow() -> datetime:
    """Timezone-aware UTC now (the one clock the policy defaults from)."""

    return datetime.now(UTC)


__all__ = [
    "API_TOKEN_ENTROPY_BYTES",
    "API_TOKEN_HASH_LENGTH",
    "API_TOKEN_PREFIX",
    "API_TOKEN_SCOPES",
    "CSRF_NEVER_EXEMPT_PREFIXES",
    "DEFAULT_TTL",
    "EXPIRY_WARNING",
    "LAST_USED_THROTTLE",
    "MAX_TTL",
    "ROTATION_AGE",
    "SAFE_METHODS",
    "SCOPE_READ",
    "SCOPE_WRITE",
    "TOKEN_FORBIDDEN_PREFIXES",
    "RotationReminder",
    "bearer_token",
    "generate_api_token",
    "hash_api_token",
    "is_bearer_scheme",
    "is_csrf_never_exempt_path",
    "is_editor_capability_path",
    "is_token_forbidden_path",
    "normalize_scopes",
    "resolve_expiry",
    "rotation_reminder",
    "scope_allows",
    "utcnow",
]
