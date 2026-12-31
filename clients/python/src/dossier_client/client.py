"""Public client facades: synchronous and asynchronous.

Both facades share the same core: the registry, the plugin chain, the retry
policy and the result/error mapping. Only the transport call and the executor
(``send`` vs ``await send``) differ, which the parity test keeps honest.

The token is held as a :class:`~pydantic.SecretStr`; the only public token state
is :attr:`DossierClient.token_configured`. Dossier can run with authentication
disabled, so a token is optional: without one, no ``Authorization`` header is
sent and the server's pass-through posture applies.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from types import TracebackType
from urllib.parse import urlsplit

from pydantic import SecretStr
from quoin_client.errors import ConfigurationError as _QuoinConfigurationError
from quoin_client.errors import ResponseTooLargeError as _QuoinResponseTooLargeError

from .errors import ConfigurationError, PermissionDeniedError, ProtocolError, TransportError
from .executor import AsyncExecutor, OperationResult, SyncExecutor
from .operations import default_registry
from .paths import validate_relative_api_path
from .plugins.base import BodyValue, Plugin, PluginChain, QueryValue
from .plugins.builtin import (
    AuthPlugin,
    CorrelationPlugin,
    ReadOnlyGuardPlugin,
    RedactionPlugin,
    UrlGuardPlugin,
)
from .registry import SAFE_METHODS, OperationRegistry
from .resources import (
    EpisodesResource,
    ExportsResource,
    IdentityResource,
    JobsResource,
    PeopleResource,
    Resources,
    ResourcesResource,
    SeasonsResource,
    ShowsResource,
    StatsResource,
    TracksResource,
    TrainingResource,
    TranscriptResource,
    TurnsResource,
)
from .retry import RetryPolicy
from .transport import (
    DEFAULT_TIMEOUT,
    AsyncTransport,
    HttpxAsyncTransport,
    HttpxSyncTransport,
    PreparedRequest,
    RawResponse,
    SyncTransport,
    Timeout,
    normalize_base_url,
)

__all__ = ["AsyncDossierClient", "DossierClient"]

_RAW_METHODS = frozenset({"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE"})
_RESERVED_HEADERS = frozenset({"authorization", "host", "content-length"})


def _require_token(token: SecretStr | None) -> SecretStr | None:
    if token is not None and not isinstance(token, SecretStr):
        raise ConfigurationError("the bearer token must be a pydantic SecretStr")
    return token


def _build_chain(
    base_url: str,
    token: SecretStr | None,
    plugins: Sequence[Plugin],
    *,
    allow_private_network: bool,
    resolver: Callable[[str], Iterable[str]] | None,
    read_only: bool,
) -> tuple[PluginChain, UrlGuardPlugin, RedactionPlugin]:
    """Merge caller plugins with the built-in defaults and validate the chain.

    Protected defaults (URL guard, bearer auth, read-only guard) can never be
    replaced: passing a plugin with the same id is a configuration error.
    Non-protected defaults (correlation, redaction) are replaced by a caller
    plugin with the same id.
    """
    guard = UrlGuardPlugin(
        base_url,
        allow_private_network=allow_private_network,
        resolver=resolver,
    )
    redaction = RedactionPlugin(secrets=[token] if token is not None else ())
    defaults: list[Plugin] = [
        guard,
        CorrelationPlugin(),
        redaction,
        ReadOnlyGuardPlugin(read_only),
    ]
    if token is not None:
        defaults.insert(1, AuthPlugin(token))
    provided = tuple(plugins)
    provided_ids = {plugin.id for plugin in provided}
    merged = (
        *(plugin for plugin in defaults if plugin.protected or plugin.id not in provided_ids),
        *provided,
    )
    return PluginChain.build(merged, required=frozenset({"url_guard"})), guard, redaction


class _RawRequestSupport:
    """Raw-request preparation shared by the sync and async facades.

    Both facades must apply exactly the same method/header/content checks, path
    policy, origin guard, bearer rule, timeout and error redaction. Keeping the
    code here means a future security fix cannot land in only one of them.
    """

    _base_url: str
    _default_timeout: Timeout
    _guard: UrlGuardPlugin
    _read_only: bool
    _redactor: RedactionPlugin
    _token: SecretStr | None

    def _prepare_raw(
        self,
        method: str,
        path: str,
        *,
        query: Mapping[str, QueryValue] | None,
        content: bytes | None,
        headers: Mapping[str, str] | None,
        timeout: Timeout | None,
    ) -> PreparedRequest:
        normalized = method.upper().strip()
        if normalized not in _RAW_METHODS:
            raise ConfigurationError(f"unsupported raw HTTP method: {method!r}")
        if self._read_only and normalized not in SAFE_METHODS:
            raise PermissionDeniedError(
                f"read-only mode blocks raw {normalized} requests",
                code="read_only_violation",
            )
        try:
            validated_path = validate_relative_api_path(path)
        except ConfigurationError as exc:
            # The path may carry a token: never let it reach the caller raw.
            raise ConfigurationError(self._redactor.redact(str(exc))) from None
        for name in headers or {}:
            if name.lower() in _RESERVED_HEADERS:
                raise ConfigurationError(f"raw request header {name!r} is reserved")
        if content is not None and not isinstance(content, bytes):
            raise ConfigurationError("raw request content must be bytes or None")
        origin = self._base_url.split("/api/", 1)[0]
        url = origin + validated_path
        query_string = _encode_query(query)
        if query_string:
            url = f"{url}?{query_string}"
        try:
            self._guard.validate_url(url)
        except ConfigurationError as exc:
            raise ConfigurationError(self._redactor.redact(str(exc))) from None
        # Raw requests are the binary/download escape hatch: do not negotiate
        # JSON by default (a JSON-only Accept can turn a download into a 406).
        final_headers = {"Accept": "*/*"}
        final_headers.update(headers or {})
        if self._token is not None:
            final_headers["Authorization"] = f"Bearer {self._token.get_secret_value()}"
        return PreparedRequest(
            method=normalized,
            url=url,
            headers=final_headers,
            content=content,
            timeout=timeout if timeout is not None else self._default_timeout,
        )

    def _raw_transport_error(
        self, prepared: PreparedRequest, exc: Exception
    ) -> TransportError | ProtocolError | ConfigurationError:
        """A secret-free error for a raw request that got no usable response."""
        if isinstance(exc, _QuoinResponseTooLargeError):
            request_id = prepared.headers.get("X-Request-ID")
            return ProtocolError(
                "raw request returned a response that exceeded the size limit",
                status=None,
                request_id=self._redactor.redact(request_id) if request_id else None,
            )
        if isinstance(exc, _QuoinConfigurationError):
            return ConfigurationError(self._redactor.redact(str(exc)))
        parts = urlsplit(prepared.url)
        # The query string can carry signed values; keep it out of the message
        # entirely. The URL guard already rejected userinfo.
        display = f"{parts.scheme}://{parts.netloc}{parts.path}"
        message = self._redactor.redact(
            f"{prepared.method} {display} failed before a response: {type(exc).__name__}: {exc}"
        )
        request_id = prepared.headers.get("X-Request-ID")
        return TransportError(
            message,
            request_id=self._redactor.redact(request_id) if request_id else None,
            retryable=True,
        )


class DossierClient(_RawRequestSupport):
    """Synchronous Dossier public API client.

    ``allow_insecure_http`` is only for an explicit operator opt-in (plain http
    base URL); ``allow_private_network`` is only for local or intranet Dossier
    instances. ``read_only`` installs the read-only guard at the client seam.
    """

    def __init__(
        self,
        base_url: str,
        token: SecretStr | None = None,
        *,
        timeout: Timeout | None = None,
        retry: RetryPolicy | None = None,
        plugins: Sequence[Plugin] = (),
        registry: OperationRegistry | None = None,
        transport: SyncTransport | None = None,
        allow_private_network: bool = False,
        allow_insecure_http: bool = False,
        resolver: Callable[[str], Iterable[str]] | None = None,
        read_only: bool = False,
    ) -> None:
        self._token = _require_token(token)
        self._base_url = normalize_base_url(base_url, allow_insecure_http=allow_insecure_http)
        self._registry = registry if registry is not None else default_registry()
        self._registry.validate()
        self._transport = transport if transport is not None else HttpxSyncTransport()
        self._default_timeout = timeout if timeout is not None else DEFAULT_TIMEOUT
        self._read_only = read_only
        chain, self._guard, self._redactor = _build_chain(
            self._base_url,
            self._token,
            plugins,
            allow_private_network=allow_private_network,
            resolver=resolver,
            read_only=read_only,
        )
        self._executor = SyncExecutor(
            self._transport,
            registry=self._registry,
            base_url=self._base_url,
            chain=chain,
            retry=retry,
            timeout=timeout,
        )
        self._resources = Resources(self._executor.execute)

    @property
    def token_configured(self) -> bool:
        """Whether a non-empty bearer token is configured (never the token)."""
        return self._token is not None and bool(self._token.get_secret_value())

    @property
    def base_url(self) -> str:
        """The normalized base URL (always ends in ``/api/v1``)."""
        return self._base_url

    @property
    def shows(self) -> ShowsResource:
        return self._resources.shows

    @property
    def seasons(self) -> SeasonsResource:
        return self._resources.seasons

    @property
    def episodes(self) -> EpisodesResource:
        return self._resources.episodes

    @property
    def stats(self) -> StatsResource:
        return self._resources.stats

    @property
    def resources(self) -> ResourcesResource:
        return self._resources.resources

    @property
    def people(self) -> PeopleResource:
        return self._resources.people

    @property
    def identity(self) -> IdentityResource:
        return self._resources.identity

    @property
    def exports(self) -> ExportsResource:
        return self._resources.exports

    @property
    def jobs(self) -> JobsResource:
        return self._resources.jobs

    @property
    def tracks(self) -> TracksResource:
        return self._resources.tracks

    @property
    def turns(self) -> TurnsResource:
        return self._resources.turns

    @property
    def transcript(self) -> TranscriptResource:
        return self._resources.transcript

    @property
    def training(self) -> TrainingResource:
        return self._resources.training

    def execute(
        self,
        operation_id: str,
        *,
        path_params: Mapping[str, object] | None = None,
        query: Mapping[str, QueryValue] | None = None,
        body: BodyValue = None,
    ) -> OperationResult:
        """Run one registered operation."""
        return self._executor.execute(
            operation_id,
            path_params=path_params,
            query=query,
            body=body,
        )

    def request_raw(
        self,
        method: str,
        path: str,
        *,
        query: Mapping[str, QueryValue] | None = None,
        content: bytes | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: Timeout | None = None,
    ) -> RawResponse:
        """Send one raw request outside the operation registry.

        This is the escape hatch for binary media and downloads that are not
        part of the public JSON contract. ``path`` must be a relative
        ``/api/...`` path on the configured origin; token-forbidden families
        (settings, setup, auth lifecycle, token management, editor capability)
        are refused. TLS, redirect, timeout and bearer rules are the same as
        for registered operations. The response is returned untouched (no
        error mapping); there are no retries.
        """
        prepared = self._prepare_raw(
            method, path, query=query, content=content, headers=headers, timeout=timeout
        )
        try:
            return self._transport.send(prepared)
        except Exception as exc:
            raise self._raw_transport_error(prepared, exc) from None

    def close(self) -> None:
        """Close the underlying transport."""
        self._transport.close()

    def __enter__(self) -> DossierClient:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


class AsyncDossierClient(_RawRequestSupport):
    """Asynchronous Dossier public API client mirroring :class:`DossierClient`.

    Typed resources are synchronous by nature; async consumers call
    :meth:`execute` with an operation id. Raw requests are available through
    :meth:`request_raw`.
    """

    def __init__(
        self,
        base_url: str,
        token: SecretStr | None = None,
        *,
        timeout: Timeout | None = None,
        retry: RetryPolicy | None = None,
        plugins: Sequence[Plugin] = (),
        registry: OperationRegistry | None = None,
        transport: AsyncTransport | None = None,
        allow_private_network: bool = False,
        allow_insecure_http: bool = False,
        resolver: Callable[[str], Iterable[str]] | None = None,
        read_only: bool = False,
    ) -> None:
        self._token = _require_token(token)
        self._base_url = normalize_base_url(base_url, allow_insecure_http=allow_insecure_http)
        self._registry = registry if registry is not None else default_registry()
        self._registry.validate()
        self._transport = transport if transport is not None else HttpxAsyncTransport()
        self._default_timeout = timeout if timeout is not None else DEFAULT_TIMEOUT
        self._read_only = read_only
        chain, self._guard, self._redactor = _build_chain(
            self._base_url,
            self._token,
            plugins,
            allow_private_network=allow_private_network,
            resolver=resolver,
            read_only=read_only,
        )
        self._executor = AsyncExecutor(
            self._transport,
            registry=self._registry,
            base_url=self._base_url,
            chain=chain,
            retry=retry,
            timeout=timeout,
        )

    @property
    def token_configured(self) -> bool:
        """Whether a non-empty bearer token is configured (never the token)."""
        return self._token is not None and bool(self._token.get_secret_value())

    @property
    def base_url(self) -> str:
        """The normalized base URL (always ends in ``/api/v1``)."""
        return self._base_url

    async def execute(
        self,
        operation_id: str,
        *,
        path_params: Mapping[str, object] | None = None,
        query: Mapping[str, QueryValue] | None = None,
        body: BodyValue = None,
    ) -> OperationResult:
        """Run one registered operation."""
        return await self._executor.execute(
            operation_id,
            path_params=path_params,
            query=query,
            body=body,
        )

    async def request_raw(
        self,
        method: str,
        path: str,
        *,
        query: Mapping[str, QueryValue] | None = None,
        content: bytes | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: Timeout | None = None,
    ) -> RawResponse:
        """Async variant of :meth:`DossierClient.request_raw`."""
        prepared = self._prepare_raw(
            method, path, query=query, content=content, headers=headers, timeout=timeout
        )
        try:
            return await self._transport.send(prepared)
        except Exception as exc:
            raise self._raw_transport_error(prepared, exc) from None

    async def aclose(self) -> None:
        """Close the underlying async transport."""
        await self._transport.aclose()

    async def __aenter__(self) -> AsyncDossierClient:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.aclose()


def _encode_query(query: Mapping[str, QueryValue] | None) -> str:
    from urllib.parse import urlencode

    pairs: list[tuple[str, object]] = []
    for name, value in (query or {}).items():
        if value is None:
            continue
        if isinstance(value, (list, tuple)):
            pairs.extend((name, item) for item in value)
        else:
            pairs.append((name, "true" if value is True else "false" if value is False else value))
    return urlencode(pairs, doseq=True) if pairs else ""
