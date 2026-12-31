"""Operation execution: preparation, plugin pipeline, retries and result mapping.

The executor is the single owner of retries and the only place that turns a raw
response into a typed result or a :class:`DossierClientError`. It never branches
on an operation id: method, path, models, retry safety, timeout and pagination
all come from the registry metadata.

Two thin executors share :class:`_ExecutorCore`: :class:`SyncExecutor` sends
through a ``SyncTransport`` and :class:`AsyncExecutor` awaits an
``AsyncTransport``. Everything else - path rendering, query/body validation,
plugin contexts, retry decisions and error mapping - is identical and covered by
the sync/async parity test.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any, NoReturn

from pydantic import BaseModel, ValidationError
from quoin_client.errors import ConfigurationError as _QuoinConfigurationError
from quoin_client.errors import ResponseTooLargeError as _QuoinResponseTooLargeError

from .errors import (
    ConfigurationError,
    DossierClientError,
    PluginError,
    ProtocolError,
    RateLimitedError,
    TransportError,
    error_from_response,
)
from .plugins.base import (
    BodyValue,
    ErrorContext,
    OperationView,
    PluginChain,
    PluginIssue,
    QueryValue,
    RequestContext,
    ResponseContext,
)
from .registry import Operation, OperationRegistry, ResponseKind, path_placeholders
from .retry import RetryDecision, RetryPolicy
from .transport import (
    DEFAULT_TIMEOUT,
    AsyncTransport,
    PreparedRequest,
    RawResponse,
    SyncTransport,
    Timeout,
)

__all__ = [
    "AsyncExecutor",
    "OperationResult",
    "SyncExecutor",
]

Clock = Callable[[], float]
Sleep = Callable[[float], None]
AsyncSleep = Callable[[float], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class OperationResult:
    """The typed outcome of one successful logical call."""

    operation_id: str
    status: int
    data: BaseModel | Mapping[str, Any] | tuple[BaseModel, ...] | None
    headers: Mapping[str, str]
    request_id: str | None
    attempts: int
    plugin_issues: tuple[PluginIssue, ...] = ()


class _ExecutorCore:
    """Transport-independent half of both executors."""

    def __init__(
        self,
        *,
        registry: OperationRegistry,
        base_url: str,
        chain: PluginChain,
        retry: RetryPolicy | None = None,
        timeout: Timeout | None = None,
        clock: Clock = time.monotonic,
    ) -> None:
        self._registry = registry
        self._base_url = base_url
        self._chain = chain
        self._retry = retry if retry is not None else RetryPolicy()
        self._timeout = timeout if timeout is not None else DEFAULT_TIMEOUT
        self._clock = clock

    def _resolve(self, operation_id: str) -> Operation:
        try:
            return self._registry.get(operation_id)
        except KeyError:
            raise ConfigurationError(f"unknown operation id: {operation_id!r}") from None

    def _context(
        self,
        operation: Operation,
        *,
        path_params: Mapping[str, object] | None,
        query: Mapping[str, QueryValue] | None,
        body: BodyValue,
    ) -> RequestContext:
        path = self._render_path(operation, path_params)
        headers = {"Accept": "application/json"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        return RequestContext(
            operation=OperationView(operation),
            base_url=self._base_url,
            path=path,
            headers=headers,
            query=self._validate_query(operation, query),
            body=body,
        )

    @staticmethod
    def _render_path(operation: Operation, path_params: Mapping[str, object] | None) -> str:
        params = dict(path_params or {})
        placeholders = path_placeholders(operation.path)
        unknown = sorted(set(params) - set(placeholders))
        if unknown:
            raise ConfigurationError(
                f"{operation.id}: unexpected path parameter(s): {', '.join(unknown)}"
            )
        missing = [name for name in placeholders if name not in params]
        if missing:
            raise ConfigurationError(
                f"{operation.id}: missing path parameter(s): {', '.join(missing)}"
            )
        path = operation.path
        for name in placeholders:
            path = path.replace("{" + name + "}", _quote(str(params[name])))
        return path

    @staticmethod
    def _validate_query(
        operation: Operation, query: Mapping[str, QueryValue] | None
    ) -> dict[str, QueryValue]:
        params: dict[str, QueryValue] = {
            name: value for name, value in (query or {}).items() if value is not None
        }
        allowed = set(operation.query_params)
        unknown = sorted(set(params) - allowed)
        if unknown:
            allowed_text = ", ".join(sorted(allowed)) or "none"
            raise ConfigurationError(
                f"{operation.id}: unknown query parameter(s) {', '.join(unknown)};"
                f" allowed: {allowed_text}"
            )
        return params

    @staticmethod
    def _normalize_body(operation: Operation, body: BodyValue) -> BodyValue:
        model = operation.request_model
        if model is None:
            if body is not None:
                raise ConfigurationError(f"{operation.id} takes no request body")
            return None
        if body is None:
            if operation.request_optional:
                return None
            raise ConfigurationError(f"{operation.id} requires a {model.__name__} request body")
        if isinstance(body, model):
            return body
        if isinstance(body, Mapping):
            try:
                return model.model_validate(body)
            except ValidationError as exc:
                raise ConfigurationError(
                    f"{operation.id} body does not match {model.__name__}"
                    f" ({exc.error_count()} error(s))"
                ) from exc
        raise ConfigurationError(
            f"{operation.id} body must be {model.__name__} or a mapping, got {type(body).__name__}"
        )

    def _prepare(self, ctx: RequestContext, operation: Operation) -> PreparedRequest:
        timeout = self._timeout
        if operation.timeout_seconds is not None:
            timeout = replace(timeout, read=operation.timeout_seconds)
        content = _content(ctx.body.get())
        headers = ctx.headers.as_dict()
        if content is not None and not any(name.lower() == "content-type" for name in headers):
            # A plugin may have replaced the body after the context was built.
            headers["Content-Type"] = "application/json"
        return PreparedRequest(
            method=operation.method,
            url=ctx.url,
            headers=headers,
            content=content,
            timeout=timeout,
        )

    def _setup_request(self, ctx: RequestContext, operation: Operation) -> PreparedRequest:
        """Run request hooks and preparation, routing failures through _fail."""
        try:
            self._chain.before_request(ctx)
            return self._prepare(ctx, operation)
        except DossierClientError as setup_error:
            self._fail(ctx, setup_error, attempts=0, duration_ms=0.0)
        except _QuoinConfigurationError as exc:
            self._fail(ctx, ConfigurationError(str(exc)), attempts=0, duration_ms=0.0)
        except Exception as exc:
            self._fail(
                ctx,
                PluginError(f"request setup failed: {type(exc).__name__}: {exc}"),
                attempts=0,
                duration_ms=0.0,
            )

    def _transport_failure(
        self, operation: Operation, prepared: PreparedRequest, exc: Exception
    ) -> DossierClientError:
        if isinstance(exc, DossierClientError):
            return exc
        if isinstance(exc, _QuoinResponseTooLargeError):
            return ProtocolError(
                f"{operation.method} {operation.path} returned a response that exceeded"
                f" the size limit: {exc}",
                status=None,
                request_id=prepared.headers.get("X-Request-ID"),
            )
        if isinstance(exc, _QuoinConfigurationError):
            return ConfigurationError(str(exc))
        return TransportError(
            f"{operation.method} {operation.path} failed before a response:"
            f" {type(exc).__name__}: {exc}",
            request_id=prepared.headers.get("X-Request-ID"),
            retryable=True,
        )

    @staticmethod
    def _map_success(
        operation: Operation, response: RawResponse
    ) -> BaseModel | Mapping[str, Any] | tuple[BaseModel, ...] | None:
        status = response.status_code
        if status in (204, 205):
            if response.content:
                raise ProtocolError(
                    f"{operation.id} returned {status} with a body.",
                    status=status,
                    request_id=response.request_id,
                )
            return None
        if operation.response_kind is ResponseKind.NO_CONTENT:
            if response.content:
                raise ProtocolError(
                    f"{operation.id} declares no content but returned a body.",
                    status=status,
                    request_id=response.request_id,
                )
            return None
        if not response.content:
            raise ProtocolError(
                f"{operation.id} returned an empty body; expected"
                f" {operation.response_model.__name__ if operation.response_model else 'JSON'}.",
                status=status,
                request_id=response.request_id,
            )
        try:
            payload = json.loads(response.content)
        except (UnicodeDecodeError, ValueError) as exc:
            raise ProtocolError(
                f"{operation.id} returned a body that is not valid JSON.",
                status=status,
                request_id=response.request_id,
            ) from exc
        model = operation.response_model
        if model is None:  # pragma: no cover - registry validation forbids this
            return payload if isinstance(payload, dict) else None
        if operation.response_kind is ResponseKind.ARRAY:
            if not isinstance(payload, list):
                raise ProtocolError(
                    f"{operation.id} expected a JSON array.",
                    status=status,
                    request_id=response.request_id,
                )
            try:
                return tuple(model.model_validate(item) for item in payload)
            except ValidationError as exc:
                raise ProtocolError(
                    f"{operation.id} array items did not match {model.__name__}"
                    f" ({exc.error_count()} error(s)).",
                    status=status,
                    request_id=response.request_id,
                ) from exc
        try:
            return model.model_validate(payload)
        except ValidationError as exc:
            raise ProtocolError(
                f"{operation.id} response did not match {model.__name__}"
                f" ({exc.error_count()} error(s)).",
                status=status,
                request_id=response.request_id,
            ) from exc

    def _retry_decision(
        self,
        operation: Operation,
        *,
        attempts: int,
        elapsed: float,
        status: int | None = None,
        transport_error: bool = False,
        retry_after: float | None = None,
    ) -> RetryDecision:
        return self._retry.decide(
            method=operation.method,
            retry_safe=operation.retry_safe,
            attempts=attempts,
            elapsed=elapsed,
            status=status,
            transport_error=transport_error,
            retry_after=retry_after,
        )

    def _fail(
        self,
        ctx: RequestContext,
        error: DossierClientError,
        *,
        attempts: int,
        duration_ms: float,
    ) -> NoReturn:
        error_ctx = ErrorContext(
            operation=ctx.operation,
            error=error,
            request_id=error.request_id,
            attempts=attempts,
            duration_ms=duration_ms,
            issues=list(ctx.plugin_issues),
        )
        self._chain.on_error(error_ctx)
        if error_ctx.redacted_message is not None:
            # A redacting plugin prepared a secret-free copy: apply it to the
            # error that actually leaves the process.
            error.message = error_ctx.redacted_message
            error.args = (error_ctx.redacted_message,)
        for name, value in error_ctx.details.items():
            if name == "error_message":
                continue
            error.add_note(f"{name}: {value}")
        for issue in error_ctx.plugin_issues:
            error.add_note(f"plugin {issue.plugin_id}: {issue.message}")
        raise error

    def _succeed(
        self,
        ctx: RequestContext,
        operation: Operation,
        response: RawResponse,
        data: BaseModel | Mapping[str, Any] | tuple[BaseModel, ...] | None,
        attempts: int,
        elapsed: float,
    ) -> OperationResult:
        request_id = response.request_id
        response_ctx = ResponseContext(
            operation=ctx.operation,
            status=response.status_code,
            headers=response.headers,
            request_id=request_id,
            attempts=attempts,
            duration_ms=elapsed * 1000,
            data=data,
            issues=list(ctx.plugin_issues),
        )
        try:
            self._chain.after_response(response_ctx)
            self._chain.after_success(response_ctx)
        except DossierClientError as response_error:
            self._fail(ctx, response_error, attempts=attempts, duration_ms=elapsed * 1000)
        return OperationResult(
            operation_id=operation.id,
            status=response.status_code,
            data=data,
            headers=dict(response.headers),
            request_id=request_id,
            attempts=attempts,
            plugin_issues=response_ctx.plugin_issues,
        )

    def _execute_setup(
        self,
        operation_id: str,
        *,
        path_params: Mapping[str, object] | None,
        query: Mapping[str, QueryValue] | None,
        body: BodyValue,
    ) -> tuple[Operation, RequestContext, PreparedRequest]:
        operation = self._resolve(operation_id)
        normalized = self._normalize_body(operation, body)
        ctx = self._context(operation, path_params=path_params, query=query, body=normalized)
        prepared = self._setup_request(ctx, operation)
        return operation, ctx, prepared


class SyncExecutor(_ExecutorCore):
    """Blocking executor over a :class:`SyncTransport`."""

    def __init__(
        self,
        transport: SyncTransport,
        *,
        registry: OperationRegistry,
        base_url: str,
        chain: PluginChain,
        retry: RetryPolicy | None = None,
        timeout: Timeout | None = None,
        clock: Clock = time.monotonic,
        sleep: Sleep = time.sleep,
    ) -> None:
        super().__init__(
            registry=registry,
            base_url=base_url,
            chain=chain,
            retry=retry,
            timeout=timeout,
            clock=clock,
        )
        self._transport = transport
        self._sleep = sleep

    def execute(
        self,
        operation_id: str,
        *,
        path_params: Mapping[str, object] | None = None,
        query: Mapping[str, QueryValue] | None = None,
        body: BodyValue = None,
    ) -> OperationResult:
        operation, ctx, prepared = self._execute_setup(
            operation_id, path_params=path_params, query=query, body=body
        )
        started = self._clock()
        attempts = 0
        while True:
            attempts += 1
            try:
                response = self._transport.send(prepared)
            except Exception as exc:
                elapsed = self._clock() - started
                mapped = self._transport_failure(operation, prepared, exc)
                if not isinstance(mapped, TransportError):
                    self._fail(ctx, mapped, attempts=attempts, duration_ms=elapsed * 1000)
                decision = self._retry_decision(
                    operation, attempts=attempts, elapsed=elapsed, transport_error=True
                )
                if decision.retry:
                    self._sleep(decision.delay or 0.0)
                    continue
                mapped.retryable = mapped.retryable and self._retry.method_retryable(
                    operation.method, retry_safe=operation.retry_safe
                )
                self._fail(ctx, mapped, attempts=attempts, duration_ms=elapsed * 1000)
            elapsed = self._clock() - started
            if 200 <= response.status_code < 300:
                try:
                    data = self._map_success(operation, response)
                except DossierClientError as mapping_error:
                    self._fail(ctx, mapping_error, attempts=attempts, duration_ms=elapsed * 1000)
                return self._succeed(ctx, operation, response, data, attempts, elapsed)
            http_error = error_from_response(
                status=response.status_code,
                content=response.content,
                headers=response.headers,
                request_id=response.request_id,
            )
            decision = self._retry_decision(
                operation,
                attempts=attempts,
                elapsed=elapsed,
                status=response.status_code,
                retry_after=(
                    http_error.retry_after if isinstance(http_error, RateLimitedError) else None
                ),
            )
            if decision.retry:
                self._sleep(decision.delay or 0.0)
                continue
            self._fail(ctx, http_error, attempts=attempts, duration_ms=elapsed * 1000)


class AsyncExecutor(_ExecutorCore):
    """Awaitable executor over an :class:`AsyncTransport`; mirrors SyncExecutor."""

    def __init__(
        self,
        transport: AsyncTransport,
        *,
        registry: OperationRegistry,
        base_url: str,
        chain: PluginChain,
        retry: RetryPolicy | None = None,
        timeout: Timeout | None = None,
        clock: Clock = time.monotonic,
        sleep: AsyncSleep = asyncio.sleep,
    ) -> None:
        super().__init__(
            registry=registry,
            base_url=base_url,
            chain=chain,
            retry=retry,
            timeout=timeout,
            clock=clock,
        )
        self._transport = transport
        self._sleep = sleep

    async def execute(
        self,
        operation_id: str,
        *,
        path_params: Mapping[str, object] | None = None,
        query: Mapping[str, QueryValue] | None = None,
        body: BodyValue = None,
    ) -> OperationResult:
        operation, ctx, prepared = self._execute_setup(
            operation_id, path_params=path_params, query=query, body=body
        )
        started = self._clock()
        attempts = 0
        while True:
            attempts += 1
            try:
                response = await self._transport.send(prepared)
            except Exception as exc:
                elapsed = self._clock() - started
                mapped = self._transport_failure(operation, prepared, exc)
                if not isinstance(mapped, TransportError):
                    self._fail(ctx, mapped, attempts=attempts, duration_ms=elapsed * 1000)
                decision = self._retry_decision(
                    operation, attempts=attempts, elapsed=elapsed, transport_error=True
                )
                if decision.retry:
                    await self._sleep(decision.delay or 0.0)
                    continue
                mapped.retryable = mapped.retryable and self._retry.method_retryable(
                    operation.method, retry_safe=operation.retry_safe
                )
                self._fail(ctx, mapped, attempts=attempts, duration_ms=elapsed * 1000)
            elapsed = self._clock() - started
            if 200 <= response.status_code < 300:
                try:
                    data = self._map_success(operation, response)
                except DossierClientError as mapping_error:
                    self._fail(ctx, mapping_error, attempts=attempts, duration_ms=elapsed * 1000)
                return self._succeed(ctx, operation, response, data, attempts, elapsed)
            http_error = error_from_response(
                status=response.status_code,
                content=response.content,
                headers=response.headers,
                request_id=response.request_id,
            )
            decision = self._retry_decision(
                operation,
                attempts=attempts,
                elapsed=elapsed,
                status=response.status_code,
                retry_after=(
                    http_error.retry_after if isinstance(http_error, RateLimitedError) else None
                ),
            )
            if decision.retry:
                await self._sleep(decision.delay or 0.0)
                continue
            self._fail(ctx, http_error, attempts=attempts, duration_ms=elapsed * 1000)


def _content(body: BodyValue) -> bytes | None:
    if body is None:
        return None
    if isinstance(body, BaseModel):
        payload: Any = body.model_dump(mode="json", by_alias=True, exclude_unset=True)
    else:
        payload = dict(body)
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _quote(value: str) -> str:
    from urllib.parse import quote

    return quote(value, safe="")
