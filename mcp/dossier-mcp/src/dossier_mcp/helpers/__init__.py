"""Domain modules and the write-tool registration entry point.

Importing this package registers every read tool. Write tools are registered
by register_writes(), which server.main calls only after settings load and
only when the process is not read-only (and a token is configured).

Every domain's register_writes() adds its write tools; the package guard here
makes that registration happen at most once per process.
"""

from __future__ import annotations

from dossier_mcp.helpers import (
    episodes,
    exports,
    identity,
    jobs,
    people,
    resources,
    seasons,
    shows,
    stats,
    tracks,
    training,
    transcript,
    turns,
)

_MODULES = (
    shows,
    seasons,
    episodes,
    people,
    jobs,
    tracks,
    turns,
    transcript,
    stats,
    identity,
    resources,
    exports,
    training,
)

_writes_registered = False


def register_writes() -> None:
    """Register write tools for every domain exactly once."""
    global _writes_registered
    if _writes_registered:
        return
    for module in _MODULES:
        register = getattr(module, "register_writes", None)
        if register is not None:
            register()
    _writes_registered = True


def writes_registered() -> bool:
    """Report whether write registration ran in this process."""
    return _writes_registered


__all__ = ["register_writes", "writes_registered"]
