"""Read-only guard: block unsafe methods at the client seam.

This is defence in depth for consumers (the future MCP server's read-only
default), never the authorization boundary: the Dossier server enforces token
scopes itself.
"""

from __future__ import annotations

from ...errors import PermissionDeniedError
from ..base import Plugin, PluginSlot, RequestContext

__all__ = ["ReadOnlyGuardPlugin"]

_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS", "TRACE"})


class ReadOnlyGuardPlugin(Plugin):
    """Refuse every non-safe request while read-only mode is enabled."""

    id = "read_only_guard"
    slot = PluginSlot.POLICY
    protected = True

    def __init__(self, read_only: bool = True) -> None:
        self._read_only = read_only

    @property
    def read_only(self) -> bool:
        return self._read_only

    def before_request(self, ctx: RequestContext) -> None:
        if self._read_only and ctx.method not in _SAFE_METHODS:
            raise PermissionDeniedError(
                f"read-only mode blocks {ctx.method} {ctx.operation.id}",
                code="read_only_violation",
            )
