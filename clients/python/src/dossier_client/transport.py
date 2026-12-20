"""Transport protocols, httpx implementations and base-URL handling.

The transport layer knows nothing about operations, retries or plugins: it
sends a prepared request and returns a raw response. TLS verification is
permanently on and redirects are permanently off in the httpx implementations;
there is deliberately no constructor argument that can change either.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlsplit, urlunsplit

import httpx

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

#: Hard ceiling for any single timeout value, including per-operation overrides.
MAX_TIMEOUT_SECONDS = 120.0

DEFAULT_MAX_CONNECTIONS = 10
DEFAULT_MAX_KEEPALIVE_CONNECTIONS = 5
DEFAULT_KEEPALIVE_EXPIRY = 30.0

_API_PATH_RE = re.compile(r"/api/(?P<version>[^/]+)")


@dataclass(frozen=True, slots=True)
class Timeout:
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
class PreparedRequest:
    """A fully rendered request, ready for a transport to send."""

    method: str
    url: str
    headers: Mapping[str, str]
    content: bytes | None
    timeout: Timeout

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


@dataclass(frozen=True, slots=True)
class RawResponse:
    """An HTTP response before any Dossier-specific interpretation."""

    status_code: int
    headers: Mapping[str, str]
    content: bytes
    request_id: str | None


class SyncTransport(Protocol):
    """Blocking transport used by the synchronous client."""

    def send(self, request: PreparedRequest) -> RawResponse: ...

    def close(self) -> None: ...


class AsyncTransport(Protocol):
    """Awaitable transport used by the asynchronous client."""

    async def send(self, request: PreparedRequest) -> RawResponse: ...

    async def aclose(self) -> None: ...


class HttpxSyncTransport:
    """Synchronous transport backed by ``httpx.Client``.

    Connection pooling is enabled; redirects are never followed and TLS
    verification is always on.
    """

    def __init__(
        self,
        *,
        max_connections: int = DEFAULT_MAX_CONNECTIONS,
        max_keepalive_connections: int = DEFAULT_MAX_KEEPALIVE_CONNECTIONS,
        keepalive_expiry: float = DEFAULT_KEEPALIVE_EXPIRY,
    ) -> None:
        self._client = httpx.Client(
            follow_redirects=False,
            verify=True,
            limits=httpx.Limits(
                max_connections=max_connections,
                max_keepalive_connections=max_keepalive_connections,
                keepalive_expiry=keepalive_expiry,
            ),
        )

    def send(self, request: PreparedRequest) -> RawResponse:
        http_request = httpx.Request(
            method=request.method,
            url=request.url,
            headers=dict(request.headers),
            content=request.content,
        )
        http_request.extensions["timeout"] = request.timeout.as_httpx().as_dict()
        response = self._client.send(http_request, follow_redirects=False)
        return _raw_response(response)

    def close(self) -> None:
        self._client.close()


class HttpxAsyncTransport:
    """Asynchronous transport backed by ``httpx.AsyncClient``.

    Connection pooling is enabled; redirects are never followed and TLS
    verification is always on.
    """

    def __init__(
        self,
        *,
        max_connections: int = DEFAULT_MAX_CONNECTIONS,
        max_keepalive_connections: int = DEFAULT_MAX_KEEPALIVE_CONNECTIONS,
        keepalive_expiry: float = DEFAULT_KEEPALIVE_EXPIRY,
    ) -> None:
        self._client = httpx.AsyncClient(
            follow_redirects=False,
            verify=True,
            limits=httpx.Limits(
                max_connections=max_connections,
                max_keepalive_connections=max_keepalive_connections,
                keepalive_expiry=keepalive_expiry,
            ),
        )

    async def send(self, request: PreparedRequest) -> RawResponse:
        http_request = httpx.Request(
            method=request.method,
            url=request.url,
            headers=dict(request.headers),
            content=request.content,
        )
        http_request.extensions["timeout"] = request.timeout.as_httpx().as_dict()
        response = await self._client.send(http_request, follow_redirects=False)
        return _raw_response(response)

    async def aclose(self) -> None:
        await self._client.aclose()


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


def _raw_response(response: httpx.Response) -> RawResponse:
    return RawResponse(
        status_code=response.status_code,
        headers=dict(response.headers),
        content=response.content,
        request_id=response.headers.get("x-request-id"),
    )
