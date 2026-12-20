"""Secret redaction for error details, messages and telemetry payloads.

Configured secret values are removed verbatim (longest first), then
authorization headers, cookies and token-like ``key=value`` pairs are replaced
with ``[REDACTED]``. The Dossier token shape (``dos_``) is always recognized in
addition to generic bearer values. The plugin never replaces the typed error
itself: it records a redacted copy of the message that the executor applies
before raising.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from pydantic import SecretStr

from ..base import ErrorContext, Plugin, PluginSlot

__all__ = ["REDACTED", "RedactionPlugin"]

REDACTED = "[REDACTED]"

_TOKEN_KEY_RE = (
    r"access[_-]?token|api[_-]?key|bearer|password|passwd|refresh[_-]?token|secret|token"
)

_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # URL userinfo (user:password@host) before any token-shape rule.
    (
        re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)([^/\s@]+)@"),
        rf"\1{REDACTED}@",
    ),
    (
        re.compile(r"(?i)\b(proxy-authorization|authorization)\s*[:=]\s*[^\r\n]+"),
        rf"\1: {REDACTED}",
    ),
    (
        re.compile(r"(?i)\b(set-cookie|cookie)\s*[:=]\s*[^\r\n]+"),
        rf"\1: {REDACTED}",
    ),
    (
        re.compile(r"(?i)\bbearer\s+[A-Za-z0-9\-._~+/]+=*"),
        f"Bearer {REDACTED}",
    ),
    # Dossier API tokens: dos_ + urlsafe base64. Recognized even when they
    # appear outside an Authorization header (a URL, a note, an exception).
    (
        re.compile(r"\bdos_[A-Za-z0-9_-]{8,}"),
        REDACTED,
    ),
    (
        re.compile(rf"(?i)\b({_TOKEN_KEY_RE})\s*[:=]\s*[^\s,;&]+"),
        rf"\1={REDACTED}",
    ),
    (
        re.compile(r"\b(?:gh[pousr]|glpat|xox[abprs]|sk|pk)_[A-Za-z0-9_\-]{16,}\b"),
        REDACTED,
    ),
)


class RedactionPlugin(Plugin):
    """Scrub secrets from the strings plugins attach to a failure."""

    id = "redaction"
    slot = PluginSlot.OBSERVABILITY

    def __init__(self, secrets: Iterable[str | SecretStr] = ()) -> None:
        values: set[str] = set()
        for secret in secrets:
            raw = secret.get_secret_value() if isinstance(secret, SecretStr) else str(secret)
            if raw:
                values.add(raw)
        self._secrets = tuple(sorted(values, key=len, reverse=True))

    def redact(self, text: str) -> str:
        """Return ``text`` with configured secrets and token-like values removed."""
        result = text
        for secret in self._secrets:
            result = result.replace(secret, REDACTED)
        for pattern, replacement in _PATTERNS:
            result = pattern.sub(replacement, result)
        return result

    def on_error(self, ctx: ErrorContext) -> None:
        for name, value in ctx.details.items():
            ctx.add_detail(name, self.redact(value))
        message = getattr(ctx.error, "message", None)
        text = str(message if message is not None else ctx.error)
        redacted = self.redact(text)
        ctx.add_detail("error_message", redacted)
        # The executor applies this to the raised error after every hook ran,
        # so the secret-free message is what leaves the process.
        ctx.set_redacted_message(redacted)
