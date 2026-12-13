"""Short-lived HMAC capability tokens for the browser editor.

One token names exactly one episode and one expiry instant::

    token   = base64url( payload || HMAC-SHA256(secret, payload) )
    payload = "<episode_id>|<expiry epoch seconds>|<nonce>"

The nonce is the editor session id, so two sessions for one episode never share
a token. Verification decodes the value, recomputes the MAC and compares it with
:func:`hmac.compare_digest` *before* the payload is parsed: a tampered token is
rejected without ever interpreting attacker-controlled fields, and there is no
early string comparison on a prefix.

This is a capability, not authentication: the localhost binding and the narrow
media routes remain the boundary. The secret and the token are never logged,
and the token carries no path or other host information.

``editor_token_secret`` is optional. When it is unset a random process-local
secret is generated once per process: sessions then die on restart, which is
acceptable for the localhost-only v1.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import re
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import UUID

from app.config import settings
from app.core.exceptions import UnauthorizedError

# A real token is ~120 characters. A hostile value is rejected by length before
# any base64 work, so verification stays cheap.
MAX_TOKEN_CHARS = 1024
_MAC_BYTES = hashlib.sha256().digest_size
_NONCE_BYTES = 8
_EXPIRY = re.compile(r"[0-9]{1,12}")
_NONCE = re.compile(r"[0-9a-f]{1,64}")

# Generated once per process when no secret is configured. Kept module-level so
# every request of this process verifies the tokens it minted.
_FALLBACK_SECRET: bytes | None = None


@dataclass(frozen=True, slots=True)
class EditToken:
    """A minted or verified capability: the raw value plus its claims."""

    value: str
    episode_id: UUID
    expires_at: datetime
    nonce: str


def mint(
    episode_id: UUID,
    *,
    ttl_s: int | None = None,
    now: datetime | None = None,
) -> EditToken:
    """A fresh token for one episode, valid for ``ttl_s`` (default setting)."""

    instant = now or datetime.now(UTC)
    ttl = settings.editor_token_ttl_s if ttl_s is None else ttl_s
    # Whole seconds: the payload stores an epoch second, so mint and verify must
    # agree on the exact instant.
    expires_at = (instant + timedelta(seconds=ttl)).replace(microsecond=0)
    nonce = secrets.token_hex(_NONCE_BYTES)
    payload = f"{episode_id}|{int(expires_at.timestamp())}|{nonce}".encode("ascii")
    mac = hmac.new(_secret(), payload, hashlib.sha256).digest()
    return EditToken(
        value=_encode(payload + mac),
        episode_id=episode_id,
        expires_at=expires_at,
        nonce=nonce,
    )


def verify(
    token: str,
    *,
    episode_id: UUID,
    now: datetime | None = None,
) -> EditToken:
    """Validate a token for one episode and return its claims.

    Every failure (malformed, tampered, expired, another episode) raises the
    same :class:`~app.core.exceptions.UnauthorizedError`, so a caller cannot
    tell which check failed.
    """

    payload, mac = _split(token)
    expected = hmac.new(_secret(), payload, hashlib.sha256).digest()
    # Constant-time over the full MAC, whatever bytes the client sent.
    if not hmac.compare_digest(expected, mac):
        raise _invalid()
    parsed = _parse(payload)
    if parsed.episode_id != episode_id:
        raise _invalid()
    if parsed.expires_at <= (now or datetime.now(UTC)):
        raise _invalid()
    return EditToken(
        value=token,
        episode_id=parsed.episode_id,
        expires_at=parsed.expires_at,
        nonce=parsed.nonce,
    )


def _secret() -> bytes:
    """The configured secret, or the process-local fallback generated once."""

    configured = settings.editor_token_secret
    if configured:
        return configured.encode("utf-8")
    global _FALLBACK_SECRET
    if _FALLBACK_SECRET is None:
        _FALLBACK_SECRET = secrets.token_bytes(32)
    return _FALLBACK_SECRET


def _split(token: str) -> tuple[bytes, bytes]:
    """Split a token into its MAC-covered payload and the supplied MAC."""

    if not token or len(token) > MAX_TOKEN_CHARS:
        raise _invalid()
    try:
        raw = _decode(token)
    except (ValueError, binascii.Error):
        raise _invalid() from None
    if len(raw) <= _MAC_BYTES:
        raise _invalid()
    return raw[:-_MAC_BYTES], raw[-_MAC_BYTES:]


def _parse(payload: bytes) -> EditToken:
    """Parse an already MAC-verified payload; anything unexpected is invalid."""

    try:
        text = payload.decode("ascii")
    except UnicodeDecodeError:
        raise _invalid() from None
    parts = text.split("|")
    if len(parts) != 3:
        raise _invalid()
    episode_text, expiry_text, nonce = parts
    try:
        parsed_id = UUID(episode_text)
    except ValueError:
        raise _invalid() from None
    # Require the canonical lowercase spelling, not just any text UUID accepts.
    if str(parsed_id) != episode_text:
        raise _invalid()
    if _EXPIRY.fullmatch(expiry_text) is None or _NONCE.fullmatch(nonce) is None:
        raise _invalid()
    try:
        expires_at = datetime.fromtimestamp(int(expiry_text), UTC)
    except (OverflowError, OSError, ValueError):
        raise _invalid() from None
    return EditToken(
        value="", episode_id=parsed_id, expires_at=expires_at, nonce=nonce
    )


def _encode(raw: bytes) -> str:
    """Unpadded base64url: URL-safe, no ``=`` to escape in a query string."""

    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _decode(token: str) -> bytes:
    """Strictly decode an unpadded base64url token.

    ``validate=True`` rejects characters outside the alphabet instead of
    silently dropping them, and a padded value is refused because minting never
    produces one.
    """

    if "=" in token:
        raise ValueError("a token is not padded")
    padded = token + "=" * (-len(token) % 4)
    return base64.b64decode(padded, altchars=b"-_", validate=True)


UNAUTHORIZED_DETAIL = (
    "the edit token is missing, invalid or expired; reopen the episode to "
    "start a new editor session"
)
"""The one uniform failure message: it never says which check failed.

Sessions are process-local and short-lived (12 h by default), so a token from
a previous boot or a stale page is the common cause; the message names the
operator action (reopen) instead of leaving a bare 401.
"""


def _invalid() -> UnauthorizedError:
    """The one uniform failure: never says which check failed."""

    return UnauthorizedError(UNAUTHORIZED_DETAIL)


__all__ = [
    "MAX_TOKEN_CHARS",
    "UNAUTHORIZED_DETAIL",
    "EditToken",
    "mint",
    "verify",
]
