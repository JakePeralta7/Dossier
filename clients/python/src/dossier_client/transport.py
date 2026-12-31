"""Transport protocols, httpx implementations and base-URL handling.

The generic transport primitives come from ``quoin-client`` (redirects off,
TLS verification on, ``trust_env`` off, cookies never replayed, bounded reads).
Dossier keeps its own base-URL normalization and public API surface.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from urllib.parse import urlsplit, urlunsplit

import httpx
from quoin_client.errors import ConfigurationError as _QuoinConfigurationError
from quoin_client.transport import (
    DEFAULT_MAX_RESPONSE_BYTES,
    MAX_TIMEOUT_SECONDS,
    AsyncTransport,
    SyncTransport,
)
from quoin_client.transport import HttpxAsyncTransport as _QuoinHttpxAsyncTransport
from quoin_client.transport import HttpxSyncTransport as _QuoinHttpxSyncTransport
from quoin_client.transport import PreparedRequest as _QuoinPreparedRequest
from quoin_client.transport import RawResponse as _QuoinRawResponse
from quoin_client.transport import Timeout as _QuoinTimeout

from .errors import ConfigurationError

__all__ = [
    "DEFAULT_TIMEOUT",
    "MAX_TIMEOUT_SECONDS",
    "AsyncTransport",
    "HttpxAsyncTransport",
    "HttpxSyncTransport",
    "PreparedRequest",
    "RawResponse",
    "SyncTransport",
    "Timeout",
    "normalize_base_url",
]

_API_PATH_RE = re.compile(r"/api/(?P<version>[^/]+)")


@dataclass(frozen=True, slots=True)
class Timeout(_QuoinTimeout):
    """Finite connect/read/write/pool timeouts, each bounded by ``MAX_TIMEOUT_SECONDS``.

    There is no "no timeout" option: every value must be a finite positive
    number no greater than :data:`MAX_TIMEOUT_SECONDS`.
    """

    connect: float = 5.0
    read: float = 30.0
    write: float = 10.0
    pool: float = 5.0

    def __post_init__(self) -> None:
        for name in ("connect", "read", "write", "pool"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ConfigurationError(f"timeout.{name} must be a number, got {value!r}")
            if not math.isfinite(value) or value <= 0:
                raise ConfigurationError(
                    f"timeout.{name} must be a finite positive number, got {value!r}"
                )
            if value > MAX_TIMEOUT_SECONDS:
                raise ConfigurationError(
                    f"timeout.{name} must be <= {MAX_TIMEOUT_SECONDS}, got {value!r}"
                )
            object.__setattr__(self, name, float(value))

    def as_httpx(self) -> httpx.Timeout:
        """Convert to the equivalent ``httpx.Timeout``."""
        return httpx.Timeout(
            connect=self.connect,
            read=self.read,
            write=self.write,
            pool=self.pool,
        )


#: Default timeout used when a caller does not supply one.
DEFAULT_TIMEOUT = Timeout()


@dataclass(frozen=True, slots=True)
class PreparedRequest(_QuoinPreparedRequest):
    """A fully rendered request, ready for a transport to send."""

    def __repr__(self) -> str:
        """A debug-safe view: header names only, no credential values."""
        parts = urlsplit(self.url)
        # Drop any userinfo (user:password@) before showing the URL.
        netloc = parts.netloc.rsplit("@", 1)[-1]
        display = f"{parts.scheme}://{netloc}{parts.path}"
        if parts.query:
            display += "?<query omitted>"
        header_names = tuple(sorted(self.headers))
        content = "None" if self.content is None else f"<{len(self.content)} bytes>"
        return (
            f"{type(self).__name__}(method={self.method!r}, url={display!r},"
            f" headers={header_names!r}, content={content}, timeout={self.timeout!r})"
        )


# RawResponse is quoin-client's type: same shape, safe redacted repr.
RawResponse = _QuoinRawResponse


def _map_quoin_config_error(exc: _QuoinConfigurationError) -> ConfigurationError:
    return ConfigurationError(str(exc))


class HttpxSyncTransport(_QuoinHttpxSyncTransport):
    """Synchronous transport backed by ``httpx.Client``.

    Delegates to quoin-client's transport for security defaults (redirects off,
    TLS verification on, trust_env off, no cookies, bounded response reads).
    """

    def __init__(
        self,
        *,
        max_connections: int = 10,
        max_keepalive_connections: int = 5,
        keepalive_expiry: float = 30.0,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        httpx_transport: httpx.BaseTransport | None = None,
    ) -> None:
        try:
            super().__init__(
                max_connections=max_connections,
                max_keepalive_connections=max_keepalive_connections,
                keepalive_expiry=keepalive_expiry,
                max_response_bytes=max_response_bytes,
                httpx_transport=httpx_transport,
            )
        except _QuoinConfigurationError as exc:
            raise _map_quoin_config_error(exc) from exc


class HttpxAsyncTransport(_QuoinHttpxAsyncTransport):
    """Asynchronous transport backed by ``httpx.AsyncClient``.

    Delegates to quoin-client's transport for security defaults (redirects off,
    TLS verification on, trust_env off, no cookies, bounded response reads).
    """

    def __init__(
        self,
        *,
        max_connections: int = 10,
        max_keepalive_connections: int = 5,
        keepalive_expiry: float = 30.0,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        httpx_async_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        try:
            super().__init__(
                max_connections=max_connections,
                max_keepalive_connections=max_keepalive_connections,
                keepalive_expiry=keepalive_expiry,
                max_response_bytes=max_response_bytes,
                httpx_async_transport=httpx_async_transport,
            )
        except _QuoinConfigurationError as exc:
            raise _map_quoin_config_error(exc) from exc


def normalize_base_url(url: str, *, allow_insecure_http: bool = False) -> str:
    """Validate and normalize a Dossier base URL to end in ``/api/v1``.

    Only absolute ``https`` URLs are accepted; ``http`` requires the explicit
    ``allow_insecure_http=True`` opt-in. Userinfo, queries, fragments and any
    ``/api/<major>`` other than ``/api/v1`` are rejected. A URL without an API
    path gets ``/api/v1`` appended.
    """
    if not isinstance(url, str) or not url.strip():
        raise ConfigurationError("base URL must be a non-empty absolute URL")
    if url != url.strip():
        raise ConfigurationError("base URL must not have surrounding whitespace")
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https"):
        raise ConfigurationError(f"base URL must be absolute http(s), got {url!r}")
    if parts.scheme == "http" and not allow_insecure_http:
        raise ConfigurationError("plain http base URLs require allow_insecure_http=True; use https")
    if not parts.hostname:
        raise ConfigurationError(f"base URL has no host: {url!r}")
    if parts.username is not None or parts.password is not None:
        raise ConfigurationError("base URL must not contain userinfo")
    if parts.query or parts.fragment:
        raise ConfigurationError("base URL must not contain a query or fragment")

    path = parts.path.rstrip("/")
    match = _API_PATH_RE.search(path)
    if match is not None:
        version = match.group("version")
        if version != "v1":
            raise ConfigurationError(
                f"base URL targets /api/{version}; dossier-client only speaks /api/v1"
            )
        if path != path[: match.end()]:
            raise ConfigurationError("base URL must end at /api/v1, not at an API resource path")
        # Preserve any deployment prefix before /api/v1 (for example
        # ``/dossier/api/v1`` -> ``/dossier/api/v1``).
        normalized_path = f"{path[: match.start()]}/api/v1"
    elif path.endswith("/api"):
        normalized_path = f"{path}/v1"
    elif path:
        normalized_path = f"{path}/api/v1"
    else:
        normalized_path = "/api/v1"

    return urlunsplit((parts.scheme, parts.netloc, normalized_path, "", ""))
