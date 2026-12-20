"""Rollup statistics read tools."""

from __future__ import annotations

from typing import Any

from dossier_mcp import runtime
from dossier_mcp.helpers._shared import one
from dossier_mcp.schema import EpisodeId, SeasonId, ShowId

__all__ = ["stats_episode", "stats_season", "stats_show"]


@runtime.dossier_errors
def stats_episode(episode_id: EpisodeId) -> dict[str, Any]:
    """Get statistics for one episode."""
    return one(
        runtime.get_client(),
        "stats_episode",
        path_params={"episode_id": str(episode_id)},
    )


@runtime.dossier_errors
def stats_season(show_id: ShowId, season_id: SeasonId) -> dict[str, Any]:
    """Get statistics for one season."""
    return one(
        runtime.get_client(),
        "stats_season",
        path_params={"show_id": str(show_id), "season_id": str(season_id)},
    )


@runtime.dossier_errors
def stats_show(show_id: ShowId) -> dict[str, Any]:
    """Get statistics for one show."""
    return one(
        runtime.get_client(),
        "stats_show",
        path_params={"show_id": str(show_id)},
    )


runtime.register_tool(stats_episode, "stats_episode")
runtime.register_tool(stats_season, "stats_season")
runtime.register_tool(stats_show, "stats_show")
