"""Dossier's part of the fleet log-redaction reference (XAPP-05).

This module owns the redaction policy for log records: the capability-token
query rule (``?token=``/``&token=``, lowercase ``[redacted]``), the
credential-shape rules (URL userinfo, bearer tokens, sensitive
``key=value`` pairs, quoted literals), the recursive value redactor, the
record filter and the single scoped setup-token exemption.
:mod:`app.core.logging` keeps the JSON formatter, the handlers and the
uvicorn installation and re-exports these names.

Pure stdlib (``logging``, ``re``, ``typing``) with no ``app`` import, so
the policy can be lifted into a shared observability module without
dragging Dossier internals along.
"""

from __future__ import annotations

import logging
import re
from typing import Any

#: Capability-token placeholder; the existing ``?token=`` contract, lowercase.
REDACTED = "[redacted]"

#: Credential placeholder for every other secret shape.
SECRET = "[REDACTED]"

# ``?token=...`` or ``&token=...`` up to the next separator or whitespace. The
# value is unpadded base64url, but match anything so a malformed token is
# redacted too.
_TOKEN_QUERY = re.compile(r"(?P<prefix>[?&]token=)[^&\s\"']*")

# A mapping key that names a credential: the whole value is redacted.
_SENSITIVE_KEY = re.compile(
    r"(?:^|_)(token|secret|password|passwd|pwd|credential|authorization|api_key"
    r"|access_token|cookie|master_key|database_url)(?:$|_)",
    re.IGNORECASE,
)

# ``key=value``/``key: value`` inline pairs whose key names a credential. The
# value stops at whitespace or ``&`` so a redacted query parameter never
# swallows the parameters that follow it (the token rule rewrites those).
_SENSITIVE_VALUE = re.compile(
    r"(?i)([A-Za-z0-9_-]*?(?:token|secret|password|passwd|pwd|credential|api_key"
    r"|access_token|authorization|cookie|session|csrf|master_key|database_url))"
    r"\s*[:=]\s*[^\s&]+"
)

# ``scheme://user:password@host`` - keep the user, drop the password.
_URL_USERINFO = re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://[^/\s:@]+):([^@\s/]+)@")

# ``Bearer <token>`` authorization headers.
_BEARER = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+")

# Dossier API tokens (``dos_`` + urlsafe payload) can surface without the
# ``Bearer`` scheme - exception text, structured fields, copied URLs - so the
# token shape itself is a credential rule. The prefix stays readable.
_API_TOKEN = re.compile(r"\bdos_[A-Za-z0-9_-]{16,}")

# Single- or double-quoted literals, escapes included.
_QUOTED = re.compile(r"'([^'\\]|\\.)*'|\"([^\"\\]|\\.)*\"")

# A quoted literal is redacted when its inner text names a secret...
_QUOTED_SECRET = re.compile(r"(?i)(token|secret|password|passwd|pwd|credential|api_key|bearer)")

# ...or is long enough to be an opaque credential.
_MAX_QUOTED_LITERAL = 64

# The one operator-readable emission: ``app.services.setup`` logs the minted
# setup token once so an operator can retrieve it from the API logs.
_SETUP_LOGGER = "dossier.setup"
_SETUP_TEMPLATE = "setup_token=%s"

#: Standard ``LogRecord`` attributes (plus uvicorn's ``color_message``) that
#: are not caller extras and therefore are never treated as key/value fields.
RESERVED = frozenset(
    {
        "name",
        "msg",
        "args",
        "levelname",
        "levelno",
        "pathname",
        "filename",
        "module",
        "exc_info",
        "exc_text",
        "stack_info",
        "lineno",
        "funcName",
        "created",
        "msecs",
        "relativeCreated",
        "thread",
        "threadName",
        "processName",
        "process",
        "taskName",
        "message",
        "asctime",
        "color_message",
    }
)

# Correlation fields are stamped by middleware and stay searchable.
_CORRELATION_KEYS = frozenset(
    {
        "request_id",
        "trace_id",
        "otelTraceID",
        "otelSpanID",
        "otelTraceSampled",
        "otelServiceName",
    }
)


def redact_token(text: str) -> str:
    """Replace every ``token`` query value in ``text`` with ``[redacted]``."""

    return _TOKEN_QUERY.sub(lambda match: match.group("prefix") + REDACTED, text)


def _redact_quoted(match: re.Match[str]) -> str:
    """Redact a quoted literal that names a secret or is a long opaque value."""

    literal = match.group(0)
    inner = literal[1:-1]
    if _QUOTED_SECRET.search(inner) or len(inner) > _MAX_QUOTED_LITERAL:
        return SECRET
    return literal


def redact_secrets(text: str) -> str:
    """Redact credential shapes (URL userinfo, bearer, key/value, quoted)."""

    text = _URL_USERINFO.sub("\\1:" + SECRET + "@", text)
    text = _BEARER.sub("Bearer " + SECRET, text)
    text = _API_TOKEN.sub("dos_" + SECRET, text)
    text = _SENSITIVE_VALUE.sub("\\1=" + SECRET, text)
    return _QUOTED.sub(_redact_quoted, text)


def redact_text(text: str) -> str:
    """Redact every credential shape, keeping the token-query contract.

    Capability-token redaction runs last so ``?token=`` values keep the
    existing lowercase ``[redacted]`` spelling while every other credential
    shape uses ``[REDACTED]``.
    """

    return redact_token(redact_secrets(text))


def redact_value(value: Any, key: str | None = None) -> Any:
    """Redact one log value recursively, honouring a credential-shaped key."""

    if key is not None and _SENSITIVE_KEY.search(key):
        return SECRET
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        return {
            str(item_key): redact_value(item, str(item_key)) for item_key, item in value.items()
        }
    if isinstance(value, tuple):
        return tuple(redact_value(item) for item in value)
    if isinstance(value, list):
        return [redact_value(item) for item in value]
    if isinstance(value, set):
        return {redact_value(item) for item in value}
    return value


def is_setup_token_emission(record: logging.LogRecord) -> bool:
    """True only for the exact operator-readable setup-token log line."""

    return record.name == _SETUP_LOGGER and record.msg == _SETUP_TEMPLATE


class RedactionFilter(logging.Filter):
    """Redact credentials from a log record before any handler formats it.

    Rewrites argument values (tuple or mapping), ``exc_text`` and caller
    extras in place, then rewrites the message with the capability-token rule
    only - the credential patterns could consume ``%s`` placeholders the
    arguments still have to fill. The one ``dossier.setup`` emission of the
    setup token is left untouched so the operator can still read it.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if is_setup_token_emission(record):
            return True
        if isinstance(record.args, tuple):
            record.args = tuple(redact_value(arg) for arg in record.args)
        elif isinstance(record.args, dict):
            record.args = {
                str(key): redact_value(value, str(key)) for key, value in record.args.items()
            }
        if record.exc_text:
            record.exc_text = redact_text(record.exc_text)
        for key, value in list(record.__dict__.items()):
            if key.startswith("_") or key in RESERVED or key in _CORRELATION_KEYS:
                continue
            record.__dict__[key] = redact_value(value, key)
        if isinstance(record.msg, str):
            record.msg = redact_token(record.msg)
        return True
