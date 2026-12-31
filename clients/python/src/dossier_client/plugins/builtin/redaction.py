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
from quoin_client.redaction import REDACTED as _REDACTED
from quoin_client.redaction import Redactor

from ..base import ErrorContext, Plugin, PluginSlot

__all__ = ["REDACTED", "RedactionPlugin"]

REDACTED = _REDACTED

# quoin-client redacts Authorization/Cookie headers and `Bearer <token>` scheme
# values, but not the legacy `bearer=...` / `bearer: ...` key form Dossier
# historically scrubbed. Keep that coverage here while delegating the rest.
_BEARER_KEY_RE = re.compile(r"(?i)\b(bearer)\s*[:=]\s*[^\s,;&]+")
_BEARER_KEY_REPL = rf"\1={REDACTED}"


class RedactionPlugin(Plugin):
    """Scrub secrets from the strings plugins attach to a failure."""

    id = "redaction"
    slot = PluginSlot.OBSERVABILITY

    def __init__(self, secrets: Iterable[str | SecretStr] = ()) -> None:
        self._redactor = Redactor(secrets)

    def redact(self, text: str) -> str:
        """Return ``text`` with configured secrets and token-like values removed."""
        result = self._redactor.redact(text)
        return _BEARER_KEY_RE.sub(_BEARER_KEY_REPL, result)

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
