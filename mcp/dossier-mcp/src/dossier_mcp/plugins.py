"""Consumer plugins for the dossier-client backed facade.

``ReadOnlyGuard`` is the MCP half of the read-only gate at the client seam:
tool registration already hides write tools, and this plugin refuses any
non-safe method that still reaches the client. dossier-client installs its own
protected read-only guard too; both consult the same configured mode, so a
write cannot slip through by calling a helper directly.
"""

from __future__ import annotations

from dossier_client.plugins.base import Plugin, PluginSlot, RequestContext

from dossier_mcp import runtime

READ_ONLY_GUARD_ID = "dossier_mcp_read_only_guard"

_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS", "TRACE"})


class ReadOnlyGuard(Plugin):
    """Refuse write requests at the client seam while the process is read-only."""

    id = READ_ONLY_GUARD_ID
    slot = PluginSlot.POLICY
    protected = False
    best_effort = False

    def before_request(self, ctx: RequestContext) -> None:
        if ctx.method.upper() not in _SAFE_METHODS:
            runtime.ensure_writes_allowed()


__all__ = ["READ_ONLY_GUARD_ID", "ReadOnlyGuard"]
