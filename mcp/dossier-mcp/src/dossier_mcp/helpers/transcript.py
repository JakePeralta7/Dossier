"""Transcript read tools."""

from __future__ import annotations

from typing import Any

from dossier_mcp import runtime
from dossier_mcp.helpers._shared import one
from dossier_mcp.schema import EpisodeId

__all__ = ["transcript_get"]


@runtime.dossier_errors
def transcript_get(episode_id: EpisodeId) -> dict[str, Any]:
    """Get an episode's transcript."""
    return one(
        runtime.get_client(),
        "transcript_get",
        path_params={"episode_id": str(episode_id)},
    )


runtime.register_tool(transcript_get, "transcript_get")
