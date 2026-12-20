"""Plugin layer: ordered, fail-closed hooks around every request.

The protocol, contexts and chain live in :mod:`dossier_client.plugins.base`;
the built-in plugins live in :mod:`dossier_client.plugins.builtin`.
"""

from .base import (
    ErrorContext,
    Plugin,
    PluginChain,
    PluginIssue,
    PluginSlot,
    RequestContext,
    ResponseContext,
)

__all__ = [
    "ErrorContext",
    "Plugin",
    "PluginChain",
    "PluginIssue",
    "PluginSlot",
    "RequestContext",
    "ResponseContext",
]
