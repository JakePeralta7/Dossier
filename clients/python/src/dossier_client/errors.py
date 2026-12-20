"""Errors raised by dossier-client.

Dossier reports failures as RFC 9457 ``application/problem+json`` objects
(``ErrorOut``): the canonical ``type``/``title``/``status``/``detail``/
``instance`` members plus ``code``, ``request_id`` and field-level
``errors``. The client parses that envelope exactly once, in
:func:`error_from_response`, and maps it onto the hierarchy below; nothing
else in the package re-parses an error body.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, ClassVar

__all__ = [
    "RETRYABLE_STATUSES",
    "AuthenticationError",
    "ConfigurationError",
    "ConflictError",
    "DossierClientError",
    "FieldError",
    "NotFoundError",
    "PayloadTooLargeError",
    "PermissionDeniedError",
    "PluginError",
    "PreconditionRequiredError",
    "ProtocolError",
    "RangeNotSatisfiableError",
    "RateLimitedError",
    "ServerError",
    "TransportError",
    "UnsupportedMediaTypeError",
    "ValidationFailedError",
    "error_from_response",
]

#: Statuses a retry policy may repeat: rate limiting and transient gateway or
#: upstream failures. Everything else (including every other 4xx) is
#: deterministic.
RETRYABLE_STATUSES: frozenset[int] = frozenset({429, 502, 503, 504})


@dataclass(frozen=True, slots=True)
class FieldError:
    """One entry of the canonical ``ErrorOut.errors`` array."""

    field: str
    code: str
    detail: str


class DossierClientError(Exception):
    """Base class for every error raised by dossier-client.

    Attributes mirror Dossier's problem envelope plus the HTTP context:
    ``code``, ``message`` (the canonical ``detail`` string, also exposed as
    ``detail``), ``title``, ``status``, ``request_id``, ``errors`` (the
    canonical field failures) and ``fields`` (a grouped client-side view
    derived from ``errors``).
    """

    default_code: ClassVar[str] = "dossier_client_error"
    default_retryable: ClassVar[bool] = False

    code: str
    message: str
    title: str | None
    status: int | None
    request_id: str | None
    errors: tuple[FieldError, ...]
    fields: Mapping[str, list[str]]
    retryable: bool

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        title: str | None = None,
        status: int | None = None,
        request_id: str | None = None,
        errors: tuple[FieldError, ...] | None = None,
        retryable: bool | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = self.default_code if code is None else code
        self.title = title
        self.status = status
        self.request_id = request_id
        self.errors = tuple(errors or ())
        fields: dict[str, list[str]] = {}
        for entry in self.errors:
            messages = fields.setdefault(entry.field, [])
            if entry.detail not in messages:
                messages.append(entry.detail)
        self.fields = fields
        self.retryable = self.default_retryable if retryable is None else retryable

    @property
    def detail(self) -> str:
        """The canonical problem ``detail`` (alias of :attr:`message`)."""
        return self.message

    def __str__(self) -> str:
        context = [self.code]
        if self.status is not None:
            context.append(f"HTTP {self.status}")
        if self.request_id:
            context.append(f"request_id={self.request_id}")
        return f"{self.message} ({'; '.join(context)})"


class ConfigurationError(DossierClientError):
    """Invalid base URL, timeout, retry policy, query or plugin configuration."""

    default_code = "configuration_error"


class TransportError(DossierClientError):
    """The request never produced an HTTP response (connect, timeout, TLS, DNS)."""

    default_code = "transport_error"
    default_retryable = True


class AuthenticationError(DossierClientError):
    """HTTP 401: the bearer token is missing, invalid, expired or revoked."""

    default_code = "authentication_failed"


class PermissionDeniedError(DossierClientError):
    """HTTP 403: the token is valid but lacks the scope or the path is forbidden."""

    default_code = "permission_denied"


class NotFoundError(DossierClientError):
    """HTTP 404: the show, episode, person or other addressed object does not exist."""

    default_code = "not_found"


class ConflictError(DossierClientError):
    """HTTP 409: the request conflicts with the object's current state."""

    default_code = "conflict"


class ValidationFailedError(DossierClientError):
    """HTTP 400/422: the request body or parameters were rejected; see ``errors``."""

    default_code = "validation_failed"


class PayloadTooLargeError(DossierClientError):
    """HTTP 413: the uploaded body exceeds the server's limit."""

    default_code = "payload_too_large"


class UnsupportedMediaTypeError(DossierClientError):
    """HTTP 415: the server does not accept the request's content type."""

    default_code = "unsupported_media_type"


class RangeNotSatisfiableError(DossierClientError):
    """HTTP 416: the requested byte range is outside the representation."""

    default_code = "range_not_satisfiable"


class PreconditionRequiredError(DossierClientError):
    """HTTP 428: a required precondition (for example a CSRF token) is missing."""

    default_code = "precondition_required"


class RateLimitedError(DossierClientError):
    """HTTP 429: back off; ``retry_after`` carries the server hint in seconds."""

    default_code = "rate_limited"

    retry_after: float | None

    def __init__(
        self,
        message: str,
        *,
        retry_after: float | None = None,
        retryable: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(message, retryable=retryable, **kwargs)
        self.retry_after = retry_after


class ServerError(DossierClientError):
    """HTTP 5xx: the server failed; 502/503/504 are marked retryable."""

    default_code = "server_error"


class ProtocolError(DossierClientError):
    """The response was not the JSON envelope the Dossier API promises."""

    default_code = "protocol_error"


class PluginError(DossierClientError):
    """A plugin aborted the call before it was sent."""

    default_code = "plugin_error"

    plugin_id: str | None

    def __init__(self, message: str, *, plugin_id: str | None = None, **kwargs: Any) -> None:
        super().__init__(message, **kwargs)
        self.plugin_id = plugin_id


def error_from_response(
    *,
    status: int,
    content: bytes = b"",
    headers: Mapping[str, str] | None = None,
    request_id: str | None = None,
) -> DossierClientError:
    """Map one Dossier HTTP error response onto the typed hierarchy.

    The canonical ``ErrorOut`` envelope is parsed once here. ``message`` is
    ``detail`` (falling back to ``title`` and then ``HTTP <status>``),
    ``errors`` keeps the field-level entries and ``request_id`` prefers the
    envelope value over the transport header. A body that is not an envelope
    (non-JSON, a bare list, missing ``code``) still maps by status: the typed
    class is chosen from the HTTP status and the message degrades to
    ``HTTP <status>``; only a 2xx body can become a :class:`ProtocolError`.
    """
    response_headers = headers or {}
    retryable = status in RETRYABLE_STATUSES
    envelope = _parse_envelope(content)
    code = envelope.code if envelope is not None else _default_code(status)
    message = envelope.message if envelope is not None else f"HTTP {status}"
    title = envelope.title if envelope is not None else None
    errors = envelope.errors if envelope is not None else ()
    effective_request_id = (
        envelope.request_id if envelope is not None and envelope.request_id else request_id
    )
    common: dict[str, Any] = {
        "code": code,
        "title": title,
        "status": status,
        "request_id": effective_request_id,
        "errors": errors,
    }
    if status == 401:
        return AuthenticationError(message, **common)
    if status == 403:
        return PermissionDeniedError(message, **common)
    if status == 404:
        return NotFoundError(message, **common)
    if status == 409:
        return ConflictError(message, **common)
    if status in (400, 422):
        return ValidationFailedError(message, **common)
    if status == 413:
        return PayloadTooLargeError(message, **common)
    if status == 415:
        return UnsupportedMediaTypeError(message, **common)
    if status == 416:
        return RangeNotSatisfiableError(message, **common)
    if status == 428:
        return PreconditionRequiredError(message, **common)
    if status == 429:
        return RateLimitedError(message, retry_after=_retry_after(response_headers), **common)
    if 500 <= status <= 599:
        return ServerError(message, retryable=retryable, **common)
    return DossierClientError(message, retryable=retryable, **common)


@dataclass(frozen=True, slots=True)
class _Envelope:
    code: str
    message: str
    title: str | None
    request_id: str | None
    errors: tuple[FieldError, ...]


def _parse_envelope(content: bytes) -> _Envelope | None:
    """Parse the canonical problem envelope, or return ``None`` when malformed.

    ``code`` is required. Malformed ``errors`` entries are skipped rather
    than failing the whole response.
    """
    if not content:
        return None
    try:
        payload = json.loads(content)
    except UnicodeDecodeError, ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    code = payload.get("code")
    if not isinstance(code, str) or not code:
        return None
    title = payload.get("title")
    request_id = payload.get("request_id")
    return _Envelope(
        code=code,
        message=_message(payload),
        title=title if isinstance(title, str) and title else None,
        request_id=request_id if isinstance(request_id, str) and request_id else None,
        errors=_errors(payload.get("errors")),
    )


def _message(payload: Mapping[str, Any]) -> str:
    for key in ("detail", "title"):
        value = payload.get(key)
        if isinstance(value, str) and value:
            return value
    return "HTTP error"


def _errors(raw_errors: Any) -> tuple[FieldError, ...]:
    entries: list[FieldError] = []
    if not isinstance(raw_errors, list):
        return ()
    for entry in raw_errors:
        if not isinstance(entry, dict):
            continue
        field = entry.get("field")
        code = entry.get("code")
        detail = entry.get("detail")
        if not isinstance(field, str) or not field:
            continue
        if not isinstance(code, str) or not code:
            continue
        if not isinstance(detail, str) or not detail:
            continue
        entries.append(FieldError(field=field, code=code, detail=detail))
    return tuple(entries)


def _default_code(status: int) -> str:
    if status == 401:
        return AuthenticationError.default_code
    if status == 403:
        return PermissionDeniedError.default_code
    if status == 404:
        return NotFoundError.default_code
    if status == 409:
        return ConflictError.default_code
    if status in (400, 422):
        return ValidationFailedError.default_code
    if status == 413:
        return PayloadTooLargeError.default_code
    if status == 415:
        return UnsupportedMediaTypeError.default_code
    if status == 416:
        return RangeNotSatisfiableError.default_code
    if status == 428:
        return PreconditionRequiredError.default_code
    if status == 429:
        return RateLimitedError.default_code
    if 500 <= status <= 599:
        return ServerError.default_code
    return DossierClientError.default_code


def _retry_after(headers: Mapping[str, str], *, now: datetime | None = None) -> float | None:
    """Parse a `Retry-After` header: delta-seconds or an RFC 9110 HTTP-date."""
    value = _header(headers, "retry-after")
    if value is None:
        return None
    try:
        seconds = float(value.strip())
    except ValueError:
        try:
            when = parsedate_to_datetime(value.strip())
        except TypeError, ValueError:
            return None
        if when is None:
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=UTC)
        seconds = (when - (now or datetime.now(UTC))).total_seconds()
    if not math.isfinite(seconds) or seconds < 0:
        return None
    return seconds


def _header(headers: Mapping[str, str], name: str) -> str | None:
    wanted = name.lower()
    for key, value in headers.items():
        if key.lower() == wanted:
            return value
    return None
