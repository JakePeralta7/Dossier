"""Export tools: episode export and roster export bundle (job triggers)."""

from __future__ import annotations

from typing import Any

from dossier_client.models import RosterExportBundleRequest

from dossier_mcp import runtime
from dossier_mcp.helpers._shared import write
from dossier_mcp.schema import EpisodeId, ShowId

__all__ = ["exports_episode", "exports_show_roster_bundle", "register_writes"]


@runtime.dossier_errors
def exports_episode(episode_id: EpisodeId) -> dict[str, Any]:
    """Queue an export job for one episode (returns the job)."""
    return write(
        runtime.get_client(),
        "exports_episode",
        path_params={"episode_id": str(episode_id)},
    )


@runtime.dossier_errors
def exports_show_roster_bundle(
    show_id: ShowId, body: RosterExportBundleRequest | None = None
) -> dict[str, Any]:
    """Queue a roster export bundle for a show (optional model selection; returns the job)."""
    return write(
        runtime.get_client(),
        "exports_show_roster_bundle",
        path_params={"show_id": str(show_id)},
        body=body,
    )


def register_writes() -> None:
    """Register this domain's write tools (called only when writes are enabled)."""
    runtime.register_tool(exports_episode, "exports_episode")
    runtime.register_tool(exports_show_roster_bundle, "exports_show_roster_bundle")
