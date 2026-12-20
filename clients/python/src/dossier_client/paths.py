"""Path policy: the token-forbidden families and raw-path validation.

This is the client-side copy of Dossier's server policy (ADR 0022 forbids a
shared runtime package across apps, so each client duplicates the families it
must refuse). It is defence in depth: the server remains the authorization
boundary. The public contract never contains these paths; this module keeps the
raw-download escape hatch and MCP-exposure metadata honest.
"""

from __future__ import annotations

import re
from urllib.parse import urlsplit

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
TOKEN_FORBIDDEN_PREFIXES: tuple[str, ...] = (
    "/api/settings",
    "/api/setup",
    "/setup",
    "/api/auth/tokens",
    "/api/auth/oidc",
    "/api/auth/logout",
)

#: Editor capability routes mint a per-session token that bypasses scopes.
_EDITOR_CAPABILITY_PATH = re.compile(r"^/api(?:/v1)?/episodes/[^/]+/edit(?:/|$)")

#: The only legacy auth path a Bearer token may call: the public session probe.
_LEGACY_AUTH_PREFIX = "/api/auth"
TOKEN_ALLOWED_AUTH_PATHS = frozenset({"/api/auth/session"})


def is_editor_capability_path(path: str) -> bool:
    """Whether ``path`` is an editor capability route for one episode."""
    return _EDITOR_CAPABILITY_PATH.match(path) is not None


def is_token_forbidden_path(path: str) -> bool:
    """Whether a Bearer token may never call ``path``."""
    if path.startswith(TOKEN_FORBIDDEN_PREFIXES):
        return True
    if is_editor_capability_path(path):
        return True
    # Fail closed for the legacy auth tree: only the exact session probe is
    # token-callable, so a future /api/auth/* route is forbidden by default.
    if path == _LEGACY_AUTH_PREFIX or path.startswith(_LEGACY_AUTH_PREFIX + "/"):
        return path not in TOKEN_ALLOWED_AUTH_PATHS
    return False


def validate_relative_api_path(path: str) -> str:
    """Validate a raw relative API path and return it unchanged.

    The path must start with ``/api/``, be path-only (no scheme, host, query,
    fragment or backslashes), contain no ``.``/``..`` segments or control
    characters, and must not be a token-forbidden family.
    """
    if not isinstance(path, str) or not path:
        raise ConfigurationError("raw request path must be a non-empty string")
    if not path.startswith("/api/"):
        raise ConfigurationError(f"raw request path must start with /api/, got {path!r}")
    if "//" in path or "\\" in path:
        raise ConfigurationError(f"raw request path must be a single relative path, got {path!r}")
    parts = urlsplit(path)
    if parts.scheme or parts.netloc:
        raise ConfigurationError(f"raw request path must not be an absolute URL, got {path!r}")
    if parts.query or parts.fragment:
        raise ConfigurationError("raw request path must not contain a query or fragment")
    segments = parts.path.split("/")
    if any(segment in (".", "..") for segment in segments):
        raise ConfigurationError(f"raw request path must not contain dot segments, got {path!r}")
    if any(ord(character) < 0x20 for character in path):
        raise ConfigurationError("raw request path must not contain control characters")
    if is_token_forbidden_path(parts.path):
        raise ConfigurationError(f"raw request path is token-forbidden: {parts.path!r}")
    return path
