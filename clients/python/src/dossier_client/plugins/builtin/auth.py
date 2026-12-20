"""Bearer-token injection.

The token is held as a :class:`pydantic.SecretStr` and written only into the
``Authorization`` header. It never appears in a URL, repr, log, error message or
OpenAPI document, and this plugin's repr deliberately shows nothing about it.
Dossier can run with authentication disabled, so the token is optional: with no
token no header is added and the server's pass-through posture applies.
"""

from __future__ import annotations

from pydantic import SecretStr

from ...errors import ConfigurationError
from ..base import Plugin, PluginSlot, RequestContext

__all__ = ["AuthPlugin"]


class AuthPlugin(Plugin):
    """Inject ``Authorization: Bearer <token>`` exactly once per request."""

    id = "auth"
    slot = PluginSlot.AUTH
    protected = True

    def __init__(self, token: SecretStr | None = None) -> None:
        if token is not None and not isinstance(token, SecretStr):
            raise ConfigurationError("the bearer token must be a pydantic SecretStr")
        self._token = token

    @property
    def token_configured(self) -> bool:
        """Whether a non-empty bearer token is configured (never the token)."""
        return self._token is not None and bool(self._token.get_secret_value())

    def before_request(self, ctx: RequestContext) -> None:
        if self._token is not None:
            ctx.headers.set("Authorization", f"Bearer {self._token.get_secret_value()}")

    def __repr__(self) -> str:
        return f"{type(self).__name__}(id={self.id!r}, token_configured={self.token_configured!r})"
