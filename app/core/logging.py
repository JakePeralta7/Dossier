"""Keep editor capability tokens out of server logs; correlate requests.

The browser plays session media through ``<video>``/``<img>`` URLs, which cannot
send a custom request header, so the session token also travels in the ``token``
query parameter. Uvicorn's access log formats the full path including the query
string, which would copy the capability into container logs for its whole
lifetime. :class:`TokenRedactionFilter` rewrites the ``token`` value before the
record is formatted; it is installed on the ``uvicorn.access`` logger when the
application module loads (uvicorn configures logging before importing the app).

Only the token filter is access-logger-only: application loggers never format
request URLs, and the token is not otherwise logged.

Request correlation (DT3, mirroring the gateway trace middleware):
`request_id_var` carries the current request's `X-Request-ID` for the
duration of one request. :class:`RequestIdFilter` stamps it onto every log
record it sees as `record.request_id` (`""` outside a request, so a
percent-style formatter referencing the field can never KeyError). The filter
is installed on the root logger/handlers (for application records) and on
`uvicorn.access`. A stock uvicorn access handler that was never JSONified
still gains a trailing `request_id=%(request_id)s` field (see
:func:`install_request_id_filter`); once :func:`install_json_logging` has
run, the JSON formatter supersedes that patch.

JSON logs (DT8): :class:`JsonFormatter` emits one JSON object per line with
the shared fleet field set (`timestamp` RFC 3339 UTC, `level`,
`logger`, `service`, `version`, `message`, plus `request_id` only
while a request id is bound, `exception`/`stack` when present, and
`status_code` on uvicorn access records). :func:`install_json_logging`
puts that formatter (and the redaction/correlation filters) on the root
handler it creates on stdout plus every existing handler of the managed
loggers the long-lived entry points configure (root, `uvicorn`,
`uvicorn.access`, `arq`); it is idempotent and also re-run per request
by `RequestIdMiddleware` so handlers configured after import are picked
up. Entry points: the API (`app.main` import), the arq workers
(`app.queue.settings` import and `on_startup`, after arq's own CLI
`dictConfig` has run), and - in its own module, because the training
environment never imports `app/` - `dossier_training.worker`.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

from uvicorn.logging import AccessFormatter

from app import __version__

ACCESS_LOGGER = "uvicorn.access"
REDACTED = "[redacted]"

#: Shared fleet log vocabulary: every JSON line carries `service` so a
#: collector can route Dossier lines without parsing logger names.
SERVICE_NAME = "dossier"

#: Request id bound to the current context while a request is handled;
#: ``None`` outside a request (set/reset by ``RequestIdMiddleware``).
request_id_var: ContextVar[str | None] = ContextVar("dossier_request_id", default=None)


def get_current_request_id() -> str:
    """Request id bound to the current context, or ``"`` outside a request."""

    return request_id_var.get() or ""


# ``?token=...`` or ``&token=...`` up to the next separator or whitespace. The
# value is unpadded base64url, but match anything so a malformed token is
# redacted too.
_TOKEN_QUERY = re.compile(r"(?P<prefix>[?&]token=)[^&\s\"']*")


def redact_token(text: str) -> str:
    """Replace every ``token`` query value in ``text`` with ``[redacted]``."""

    return _TOKEN_QUERY.sub(lambda match: match.group("prefix") + REDACTED, text)


class TokenRedactionFilter(logging.Filter):
    """Redact token query values from access-log records before formatting.

    Uvicorn passes the request path as one of the ``%s`` arguments; a record
    can also carry a dict of arguments. The filter rewrites strings in place so
    handlers (including third-party ones attached later) never see the token.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.args, tuple):
            record.args = tuple(
                redact_token(arg) if isinstance(arg, str) else arg for arg in record.args
            )
        elif isinstance(record.args, dict):
            record.args = {
                key: redact_token(value) if isinstance(value, str) else value
                for key, value in record.args.items()
            }
        if isinstance(record.msg, str):
            record.msg = redact_token(record.msg)
        return True


def install_access_log_redaction() -> None:
    """Attach the filter to ``uvicorn.access`` exactly once."""

    logger = logging.getLogger(ACCESS_LOGGER)
    if not any(isinstance(item, TokenRedactionFilter) for item in logger.filters):
        logger.addFilter(TokenRedactionFilter())


class RequestIdFilter(logging.Filter):
    """Stamp log records with the current request's id (``"`` outside one).

    Always sets ``record.request_id`` — including the empty string outside a
    request — so a percent-style formatter field referencing it (the patched
    uvicorn access formatter) can never raise ``KeyError``; the JSON
    formatter treats ``"`` as omitted. Mirrors the gateway filter,
    whose ``trace_id`` is likewise always stamped.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get() or ""
        return True


_REQUEST_ID_FILTER = RequestIdFilter()

_TOKEN_REDACTION_FILTER = TokenRedactionFilter()


def _rfc3339_utc(epoch_seconds: float) -> str:
    """RFC 3339 UTC timestamp for a log record's creation time.

    Built from the explicit UTC tz (never local time), so the rendered
    value is independent of the host timezone.
    """
    return (
        datetime.fromtimestamp(epoch_seconds, tz=UTC)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


class JsonFormatter(logging.Formatter):
    """One JSON object per line, shared fleet field set (DT8).

    `timestamp`/`level`/`logger`/`service`/`version`/`message`
    are always present; `request_id` only while bound (the record attr
    stamped by `RequestIdFilter`, else the DT3 contextvar),
    `exception`/`stack` only with exc/stack info, and
    `status_code` only on records carrying one (uvicorn access).
    Token query values are redacted from the message and exception text
    here as well as by `TokenRedactionFilter`, so a handler using
    this formatter standalone can never leak a session token.
    """

    def __init__(self, *, service: str = SERVICE_NAME, version: str | None = None) -> None:
        super().__init__()
        self._service = service
        self._version = __version__ if version is None else version

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": _rfc3339_utc(record.created),
            "level": record.levelname,
            "logger": record.name,
            "service": self._service,
            "version": self._version,
            "message": redact_token(record.getMessage()),
        }
        request_id = getattr(record, "request_id", "") or request_id_var.get() or ""
        if request_id:
            payload["request_id"] = str(request_id)
        status_code = getattr(record, "status_code", None)
        if status_code is not None:
            payload["status_code"] = status_code
        if record.exc_info is not None and record.exc_info[0] is not None:
            payload["exception"] = redact_token(self.formatException(record.exc_info))
        if record.stack_info:
            payload["stack"] = redact_token(record.stack_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


_JSON_FORMATTER = JsonFormatter()

#: Loggers the long-lived entry points configure themselves (uvicorn's
#: dictConfig, arq's CLI dictConfig); their handlers must not stay plain.
_MANAGED_LOGGERS = ("uvicorn", "uvicorn.error", "uvicorn.access", "arq")

_JSON_HANDLER: logging.Handler | None = None


def _patch_access_formatter(handler: logging.Handler) -> None:
    """Give a stock uvicorn access handler a trailing request-id field.

    Only ``AccessFormatter`` handlers whose percent format already renders
    ``%(status_code)s`` are replaced (preserving date format and colour
    setting); other formatters are left alone — the record still carries
    ``request_id`` for any formatter that references it. Idempotent: a
    format already mentioning ``request_id`` is never patched twice.
    """

    formatter = handler.formatter
    if not isinstance(formatter, AccessFormatter):
        return
    fmt = getattr(getattr(formatter, "_style", None), "_fmt", None)
    if not isinstance(fmt, str) or "request_id" in fmt or "%(status_code)s" not in fmt:
        return
    handler.setFormatter(
        AccessFormatter(
            fmt=f"{fmt} request_id=%(request_id)s",
            datefmt=formatter.datefmt,
            use_colors=formatter.use_colors,
        )
    )


def install_request_id_filter() -> RequestIdFilter:
    """Attach the singleton filter to root, its handlers, and the access log.

    Handler filters are what stamp records propagated from child loggers;
    the root-logger filter covers records handled at the root itself. The
    access logger/handler patch makes the existing access line render the
    field. Idempotent, so the per-request call from ``RequestIdMiddleware``
    (which also picks up handlers/formatters configured after import, e.g.
    by uvicorn startup ordering or a test's capture handler) is a cheap
    membership check once everything is installed.
    """

    root = logging.getLogger()
    if _REQUEST_ID_FILTER not in root.filters:
        root.addFilter(_REQUEST_ID_FILTER)
    for handler in list(root.handlers):
        if _REQUEST_ID_FILTER not in handler.filters:
            handler.addFilter(_REQUEST_ID_FILTER)
    access_logger = logging.getLogger(ACCESS_LOGGER)
    if _REQUEST_ID_FILTER not in access_logger.filters:
        access_logger.addFilter(_REQUEST_ID_FILTER)
    for handler in list(access_logger.handlers):
        if _REQUEST_ID_FILTER not in handler.filters:
            handler.addFilter(_REQUEST_ID_FILTER)
        _patch_access_formatter(handler)
    return _REQUEST_ID_FILTER


def _jsonify_handler(handler: logging.Handler) -> None:
    """Route one existing handler through the JSON formatter and filters."""
    if type(handler).__module__.startswith("_pytest"):
        # pytest's capture handler stores records for assertions; it is not
        # a production output handler and must keep its own rendering.
        return
    if not isinstance(handler.formatter, JsonFormatter):
        handler.setFormatter(_JSON_FORMATTER)
    for flt in (_REQUEST_ID_FILTER, _TOKEN_REDACTION_FILTER):
        if flt not in handler.filters:
            handler.addFilter(flt)


def install_json_logging() -> logging.Handler:
    """Install JSON logging on the root handler and every managed handler.

    Creates (once) a stdout handler on the root logger - the sink for
    dossier.* and other propagating loggers, which uvicorn/arq leave
    handler-less - and routes every existing handler of the root and the
    managed loggers (uvicorn, uvicorn.access, arq) through JsonFormatter
    with the token-redaction and request-id filters, so no plain-text
    handler remains on an app-managed logger. The arq logger is made
    non-propagating when it has its own handler, or its records would be
    emitted twice (own handler plus root). Idempotent; safe to re-run per
    request (middleware) and at worker startup (after arq's CLI
    dictConfig, which runs after this module is imported).
    """
    global _JSON_HANDLER
    install_access_log_redaction()
    install_request_id_filter()
    if _JSON_HANDLER is None:
        handler: logging.Handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(_JSON_FORMATTER)
        handler.addFilter(_REQUEST_ID_FILTER)
        handler.addFilter(_TOKEN_REDACTION_FILTER)
        _JSON_HANDLER = handler
    root = logging.getLogger()
    if _JSON_HANDLER not in root.handlers:
        root.addHandler(_JSON_HANDLER)
    for handler in list(root.handlers):
        _jsonify_handler(handler)
    for name in _MANAGED_LOGGERS:
        managed = logging.getLogger(name)
        for handler in list(managed.handlers):
            _jsonify_handler(handler)
        if name == "arq" and managed.handlers:
            managed.propagate = False
    return _JSON_HANDLER
