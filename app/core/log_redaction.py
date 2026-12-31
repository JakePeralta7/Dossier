"""Dossier's policy extension over ``quoin-web`` log redaction (XAPP-05).

The fleet credential-shape rules, recursive value redactor, scoped setup-token
exemption and record filter now come from ``quoin_web.redaction``. This module
keeps only Dossier's host policy: the lowercase ``?token=``/``&token=``
capability-token rule, the ``dos_`` API-token shape and the one scoped
``dossier.setup`` setup-token exemption, plus thin default-policy wrappers so
existing callers keep their public names.

Pure stdlib (``logging``, ``re``, ``typing``) plus ``quoin_web`` with no
``app`` import, so the policy can be shared without dragging Dossier internals
along.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from typing import Any

from quoin_web.redaction import (
    RESERVED,
    LogExemption,
    RedactionPolicy,
    RedactionRule,
)
from quoin_web.redaction import RedactionFilter as _SharedRedactionFilter

#: Capability-token placeholder; the existing ``?token=`` contract, lowercase.
REDACTED = "[redacted]"

#: Credential placeholder for every other secret shape.
SECRET = "[REDACTED]"

# ``?token=...`` or ``&token=...`` value only (lookbehind keeps the prefix), up
# to the next separator or whitespace. The value is unpadded base64url, but
# match anything so a malformed token is redacted too.
_TOKEN_QUERY_VALUE = re.compile(r"(?<=[?&]token=)[^&\s\"']*")

# Dossier API tokens (``dos_`` + urlsafe payload) can surface without the
# ``Bearer`` scheme - exception text, structured fields, copied URLs - so the
# token shape itself is a credential rule. The prefix stays readable.
_API_TOKEN = re.compile(r"\bdos_[A-Za-z0-9_-]{16,}")

# The one operator-readable emission: ``app.services.setup`` logs the minted
# setup token once so an operator can retrieve it from the API logs.
_SETUP_EXEMPTION = LogExemption(
    logger_name="dossier.setup",
    message_template="setup_token=%s",
)

_TOKEN_QUERY_RULE = RedactionRule(_TOKEN_QUERY_VALUE, REDACTED)
_API_TOKEN_RULE = RedactionRule(_API_TOKEN, f"dos_{SECRET}")

#: Policy for credential shapes only (no capability-token query rewrite).
SECRET_POLICY = RedactionPolicy(
    placeholder=SECRET,
    extra_rules=(_API_TOKEN_RULE,),
)

#: Dossier's complete log-redaction policy handed to quoin-web helpers.
REDACTION_POLICY = RedactionPolicy(
    placeholder=SECRET,
    extra_rules=(_API_TOKEN_RULE, _TOKEN_QUERY_RULE),
    exemptions=(_SETUP_EXEMPTION,),
)


def redact_token(text: str) -> str:
    """Replace every ``token`` query value in ``text`` with ``[redacted]``."""

    return _TOKEN_QUERY_RULE.apply(text, SECRET)


def redact_text(text: str) -> str:
    """Redact every credential shape, keeping the token-query contract."""

    return REDACTION_POLICY.redact_text(text)


def redact_secrets(text: str) -> str:
    """Redact credential shapes (URL userinfo, bearer, key/value, quoted)."""

    return SECRET_POLICY.redact_text(text)


def redact_value(value: Any, key: str | None = None) -> Any:
    """Redact one log value recursively, honouring a credential-shaped key."""

    return REDACTION_POLICY.redact_value(value, key)


def is_setup_token_emission(record: logging.LogRecord) -> bool:
    """True only for the exact operator-readable setup-token log line."""

    return _SETUP_EXEMPTION.matches(record)


class RedactionFilter(_SharedRedactionFilter):
    """Dossier's default-policy subclass of the shared redaction filter.

    uvicorn access records carry a long quoted request line
    (``"GET /path?token=... HTTP/1.1"``); the shared filter re-runs the full
    text policy over the rendered record, whose long-quoted-literal rule would
    collapse that entire request line to ``[REDACTED]``. For the access logger
    only, scrub arguments/extras/exceptions through the shared policy and keep
    the line structure with the capability-token query rule applied to the
    message template (matching the pre-migration access-log contract).
    """

    def __init__(self, name: str = "", *, policy: RedactionPolicy = REDACTION_POLICY) -> None:
        super().__init__(name, policy=policy)

    def filter(self, record: logging.LogRecord) -> bool:
        if record.name != "uvicorn.access":
            return super().filter(record)
        policy = self._policy
        if isinstance(record.args, tuple):
            record.args = tuple(policy.redact_value(arg) for arg in record.args)
        elif isinstance(record.args, Mapping):
            record.args = {
                str(key): policy.redact_value(value, str(key)) for key, value in record.args.items()
            }
        if record.exc_info and record.exc_info[0] is not None and not record.exc_text:
            record.exc_text = policy.redact_text(
                logging.Formatter().formatException(record.exc_info)
            )
        elif record.exc_text:
            record.exc_text = policy.redact_text(record.exc_text)
        if record.stack_info:
            record.stack_info = policy.redact_text(str(record.stack_info))
        for key, value in list(record.__dict__.items()):
            if key == "request_id" or key in RESERVED or key.startswith("_"):
                continue
            record.__dict__[key] = policy.redact_value(value, key)
        if isinstance(record.msg, str):
            record.msg = redact_token(record.msg)
        return True
