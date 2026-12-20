"""Face-track read tools."""

from __future__ import annotations

from dossier_mcp import runtime
from dossier_mcp.helpers._shared import paged
from dossier_mcp.results import ListResult
from dossier_mcp.schema import EpisodeId, Limit, Offset

__all__ = ["tracks_list"]


@runtime.dossier_errors
def tracks_list(episode_id: EpisodeId, limit: Limit = 50, offset: Offset = 0) -> ListResult:
    """List an episode's face tracks (paginated envelope)."""
    return paged(
        runtime.get_client(),
        "tracks_list",
        path_params={"episode_id": str(episode_id)},
        limit=limit,
        offset=offset,
    )


runtime.register_tool(tracks_list, "tracks_list")
