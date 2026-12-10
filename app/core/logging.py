"""Keep editor capability tokens out of server logs.

The browser plays session media through ``<video>``/``<img>`` URLs, which cannot
send a custom request header, so the session token also travels in the ``token``
query parameter. Uvicorn's access log formats the full path including the query
string, which would copy the capability into container logs for its whole
lifetime. :class:`TokenRedactionFilter` rewrites the ``token`` value before the
record is formatted; it is installed on the ``uvicorn.access`` logger when the
application module loads (uvicorn configures logging before importing the app).

Only the access logger is filtered: application loggers never format request
URLs, and the token is not otherwise logged.
"""

from __future__ import annotations

import logging
import re

ACCESS_LOGGER = "uvicorn.access"
REDACTED = "[redacted]"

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
