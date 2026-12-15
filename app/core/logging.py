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
``request_id_var`` carries the current request's ``X-Request-ID`` for the
duration of one request. :class:`RequestIdFilter` stamps it onto every log
record it sees as ``record.request_id`` (``"`` outside a request, so a
percent-style formatter referencing the field can never KeyError). The filter
is installed on the root logger/handlers (for application records) and on
``uvicorn.access``; the access handlers' stock uvicorn formatter gains a
trailing ``request_id=%(request_id)s`` field so the existing access line
carries it until the DT8 JSON-log overhaul replaces the formatter wholesale.
"""

from __future__ import annotations

import logging
import re
from contextvars import ContextVar

from uvicorn.logging import AccessFormatter

ACCESS_LOGGER = "uvicorn.access"
REDACTED = "[redacted]"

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
                redact_token(arg) if isinstance(arg, str) else arg
                for arg in record.args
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
    uvicorn access formatter) can never raise ``KeyError``; a future JSON
    formatter (DT8) can treat ``"`` as omitted. Mirrors the gateway filter,
    whose ``trace_id`` is likewise always stamped.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get() or ""
        return True


_REQUEST_ID_FILTER = RequestIdFilter()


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
