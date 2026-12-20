"""Path policy: the token-forbidden families and raw-path validation.

This is the client-side copy of Dossier's server policy (ADR 0022 forbids a
shared runtime package across apps, so each client duplicates the families it
must refuse). It is defence in depth: the server remains the authorization
boundary. The public contract never contains these paths; this module keeps the
raw-download escape hatch and MCP-exposure metadata honest.

The server sees an already-percent-decoded ASGI path, so the client decodes
before its policy checks and refuses encoded separators or dot segments
outright: a path that would change shape after decoding is never accepted.
"""

from __future__ import annotations

import re
from urllib.parse import unquote, urlsplit

from .errors import ConfigurationError

__all__ = [
    "TOKEN_ALLOWED_AUTH_PATHS",
    "TOKEN_FORBIDDEN_PREFIXES",
    "is_editor_capability_path",
    "is_token_forbidden_path",
    "validate_relative_api_path",
]

#: Never reachable with a Bearer token (settings can disable auth or move the
#: issuer, setup mints the bootstrap token, and token/OIDC/logout are lifecycle).
#: Mirrors app/core/auth_tokens.py exactly: both the legacy ``/api`` paths and
#: the public ``/api/v1`` namespace.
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

#: Editor capability routes mint a per-session token that bypasses scopes.
_EDITOR_CAPABILITY_PATH = re.compile(r"^/api(?:/v1)?/episodes/[^/]+/edit(?:/|$)")

#: The only legacy auth path a Bearer token may call: the public session probe.
_LEGACY_AUTH_PREFIX = "/api/auth"
TOKEN_ALLOWED_AUTH_PATHS = frozenset({"/api/auth/session"})

#: Percent-encoded path separators or NUL: rejected at every layer. Encoded
#: dots are handled as dot segments after decoding, so a filename like
#: `foo%2Ebar` stays usable while `%2e%2e` is still refused.
_ENCODED_SEPARATOR_RE = re.compile(r"%(?:2f|5c|00)", re.IGNORECASE)
_INVALID_PERCENT_RE = re.compile(r"%(?![0-9A-Fa-f]{2})")
_MAX_DECODE_ROUNDS = 5


def is_editor_capability_path(path: str) -> bool:
    """Whether ``path`` is an editor capability route for one episode."""
    return _EDITOR_CAPABILITY_PATH.match(path) is not None


def is_token_forbidden_path(path: str) -> bool:
    """Whether a Bearer token may never call ``path`` (raw or encoded form)."""
    if _is_forbidden(path):
        return True
    decoded = _decode_lenient(path)
    return decoded is not None and decoded != path and _is_forbidden(decoded)


def _is_forbidden(path: str) -> bool:
    if path.startswith(TOKEN_FORBIDDEN_PREFIXES):
        return True
    if is_editor_capability_path(path):
        return True
    # Fail closed for the legacy auth tree: only the exact session probe is
    # token-callable, so a future /api/auth/* route is forbidden by default.
    if path == _LEGACY_AUTH_PREFIX or path.startswith(_LEGACY_AUTH_PREFIX + "/"):
        return path not in TOKEN_ALLOWED_AUTH_PATHS
    return False


def _decode_lenient(path: str) -> str | None:
    """Decode percent escapes repeatedly; ``None`` when the bytes are not UTF-8."""
    decoded = path
    for _ in range(_MAX_DECODE_ROUNDS):
        try:
            next_value = unquote(decoded, errors="strict")
        except UnicodeDecodeError:
            return None
        if next_value == decoded:
            return decoded
        decoded = next_value
    return decoded


def _decode_strict(path: str) -> str:
    """Decode ``path`` for policy checks, refusing shape-changing escapes."""
    decoded = path
    for _ in range(_MAX_DECODE_ROUNDS):
        if _INVALID_PERCENT_RE.search(decoded):
            raise ConfigurationError("raw request path contains an invalid percent escape")
        if _ENCODED_SEPARATOR_RE.search(decoded):
            raise ConfigurationError("raw request path must not encode separators or dot segments")
        try:
            next_value = unquote(decoded, errors="strict")
        except UnicodeDecodeError:
            raise ConfigurationError(
                "raw request path must be valid percent-encoded UTF-8"
            ) from None
        if next_value == decoded:
            return decoded
        decoded = next_value
    raise ConfigurationError("raw request path is encoded too many times")


def validate_relative_api_path(path: str) -> str:
    """Validate a raw relative API path and return it unchanged.

    The path must start with ``/api/``, be path-only (no scheme, host, query,
    fragment or backslashes), contain no ``.``/``..`` segments or control
    characters, and must not be a token-forbidden family - checked on both the
    raw and the decoded form. Error messages never echo the path, which may
    carry a token.
    """
    if not isinstance(path, str) or not path:
        raise ConfigurationError("raw request path must be a non-empty string")
    if not path.startswith("/api/"):
        raise ConfigurationError("raw request path must start with /api/")
    if "//" in path or "\\" in path:
        raise ConfigurationError("raw request path must be a single relative path")
    parts = urlsplit(path)
    if parts.scheme or parts.netloc:
        raise ConfigurationError("raw request path must not be an absolute URL")
    if parts.query or parts.fragment:
        raise ConfigurationError("raw request path must not contain a query or fragment")
    if any(ord(character) < 0x20 for character in path):
        raise ConfigurationError("raw request path must not contain control characters")
    decoded = _decode_strict(path)
    for candidate in (parts.path, decoded):
        if any(segment in (".", "..") for segment in candidate.split("/")):
            raise ConfigurationError("raw request path must not contain dot segments")
        if any(ord(character) < 0x20 for character in candidate):
            raise ConfigurationError("raw request path must not contain control characters")
    if is_token_forbidden_path(decoded):
        raise ConfigurationError("raw request path is token-forbidden")
    return path
