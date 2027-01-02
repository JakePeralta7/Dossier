"""Environment-only configuration for dossier-mcp.

Never the database, never ``import app``: an MCP server is a standalone stdio
adapter over the Dossier HTTP API. Read-only is the default; writes need both
an explicit ``DOSSIER_READ_ONLY=false`` and a configured token (the server
still enforces the token's write scope - the MCP is defence in depth).
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from dossier_client.errors import ConfigurationError
from dossier_client.transport import MAX_TIMEOUT_SECONDS, normalize_base_url
from pydantic import SecretStr

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}

DEFAULT_TIMEOUT = 30.0
DEFAULT_MAX_ROWS = 100


@dataclass(frozen=True)
class Settings:
    """Validated process configuration."""

    url: str
    api_token: SecretStr = field(default_factory=lambda: SecretStr(""), repr=False)
    timeout: float = DEFAULT_TIMEOUT
    read_only: bool = True
    max_rows: int = DEFAULT_MAX_ROWS
    allow_insecure_http: bool = False
    allow_private_network: bool = False

    @property
    def token_configured(self) -> bool:
        """Whether a non-empty token is configured (never the token itself)."""
        return bool(self.api_token.get_secret_value())


def env_bool(name: str, env: Mapping[str, str], default: bool) -> bool:
    """Parse a boolean environment variable, failing closed on bad input."""
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    value = raw.strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    raise RuntimeError(f"Invalid boolean for {name}: {raw!r} (use true/false/1/0/yes/no/off)")


def _positive_int(name: str, raw: str, *, minimum: int) -> int:
    try:
        value = int(raw)
    except ValueError:
        raise RuntimeError(f"Invalid {name}: {raw!r}") from None
    if value < minimum:
        raise RuntimeError(f"{name} must be >= {minimum}: {value!r}")
    return value


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Load and validate settings from a mapping (defaults to os.environ)."""
    env = os.environ if env is None else env

    url = env.get("DOSSIER_URL", "").strip()
    if not url:
        raise RuntimeError("DOSSIER_URL is required")
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise RuntimeError(f"DOSSIER_URL must be an absolute http(s) URL: {url!r}")
    if parts.username is not None or parts.password is not None:
        raise RuntimeError("DOSSIER_URL must not contain userinfo")
    if parts.query or parts.fragment:
        raise RuntimeError("DOSSIER_URL must not contain a query or fragment")
    try:
        # urlsplit defers port parsing; reading it rejects a non-numeric or
        # out-of-range port here instead of inside the HTTP client.
        _ = parts.port
    except ValueError:
        raise RuntimeError(f"DOSSIER_URL has an invalid port: {url!r}") from None

    allow_insecure_http = env_bool("DOSSIER_ALLOW_INSECURE_HTTP", env, False)
    allow_private_network = env_bool("DOSSIER_ALLOW_PRIVATE_NETWORK", env, False)
    if parts.scheme == "http" and not allow_insecure_http:
        raise RuntimeError(
            "DOSSIER_URL uses plain http; set DOSSIER_ALLOW_INSECURE_HTTP=true "
            "to allow an insecure (non-TLS) connection"
        )
    try:
        normalize_base_url(url, allow_insecure_http=allow_insecure_http)
    except ConfigurationError as exc:
        raise RuntimeError(f"DOSSIER_URL is invalid: {exc}") from None

    api_token = env.get("DOSSIER_API_TOKEN", "").strip()

    timeout_raw = env.get("DOSSIER_TIMEOUT", "").strip()
    try:
        timeout = float(timeout_raw) if timeout_raw else DEFAULT_TIMEOUT
    except ValueError:
        raise RuntimeError(f"Invalid DOSSIER_TIMEOUT: {timeout_raw!r}") from None
    if not math.isfinite(timeout) or timeout <= 0:
        raise RuntimeError(f"DOSSIER_TIMEOUT must be a finite positive number: {timeout!r}")
    if timeout > MAX_TIMEOUT_SECONDS:
        raise RuntimeError(f"DOSSIER_TIMEOUT must be <= {MAX_TIMEOUT_SECONDS}: {timeout!r}")

    max_rows_raw = env.get("DOSSIER_MAX_ROWS", "").strip()
    max_rows = (
        _positive_int("DOSSIER_MAX_ROWS", max_rows_raw, minimum=1)
        if max_rows_raw
        else DEFAULT_MAX_ROWS
    )

    # Secure by default: unset DOSSIER_READ_ONLY means read-only; writes require
    # an explicit false AND a credential (the scope cannot be inspected here).
    read_only = env_bool("DOSSIER_READ_ONLY", env, True)
    if not read_only and not api_token:
        raise RuntimeError("DOSSIER_API_TOKEN is required when DOSSIER_READ_ONLY=false")

    return Settings(
        url=url.rstrip("/"),
        api_token=SecretStr(api_token),
        timeout=timeout,
        read_only=read_only,
        max_rows=max_rows,
        allow_insecure_http=allow_insecure_http,
        allow_private_network=allow_private_network,
    )


__all__ = ["DEFAULT_MAX_ROWS", "DEFAULT_TIMEOUT", "Settings", "env_bool", "load_settings"]
