"""Episode tools: list/detail, create and ingest/analyze, season and source updates, delete."""

from __future__ import annotations

from typing import Any

from dossier_client.models import (
    EpisodeCreate,
    EpisodeIngest,
    EpisodeSeasonUpdate,
    SourceKindUpdate,
)

from dossier_mcp import runtime
from dossier_mcp.helpers._shared import deleted, one, paged, write
from dossier_mcp.results import DeletedResult, ListResult
from dossier_mcp.schema import (
    Confirm,
    EpisodeId,
    Limit,
    Offset,
    ShowId,
    SourceId,
)

__all__ = [
    "episodes_analyze",
    "episodes_create",
    "episodes_delete",
    "episodes_get",
    "episodes_ingest",
    "episodes_list",
    "episodes_move_to_season",
    "episodes_set_source_kind",
    "register_writes",
]


@runtime.dossier_errors
def episodes_list(show_id: ShowId, limit: Limit = 50, offset: Offset = 0) -> ListResult:
    """List a show's episodes (paginated envelope)."""
    return paged(
        runtime.get_client(),
        "episodes_list",
        path_params={"show_id": str(show_id)},
        limit=limit,
        offset=offset,
    )


@runtime.dossier_errors
def episodes_get(episode_id: EpisodeId) -> dict[str, Any]:
    """Get one episode with its detail fields."""
    return one(
        runtime.get_client(),
        "episodes_get",
        path_params={"episode_id": str(episode_id)},
    )


@runtime.dossier_errors
def episodes_create(show_id: ShowId, body: EpisodeCreate) -> dict[str, Any]:
    """Create an episode in a show."""
    return write(
        runtime.get_client(),
        "episodes_create",
        path_params={"show_id": str(show_id)},
        body=body,
    )


@runtime.dossier_errors
def episodes_move_to_season(episode_id: EpisodeId, body: EpisodeSeasonUpdate) -> dict[str, Any]:
    """Move an episode to another season (or to unseasoned when null)."""
    return write(
        runtime.get_client(),
        "episodes_move_to_season",
        path_params={"episode_id": str(episode_id)},
        body=body,
    )


@runtime.dossier_errors
def episodes_set_source_kind(
    episode_id: EpisodeId, source_id: SourceId, body: SourceKindUpdate
) -> dict[str, Any]:
    """Set the kind of one episode source."""
    return write(
        runtime.get_client(),
        "episodes_set_source_kind",
        path_params={"episode_id": str(episode_id), "source_id": str(source_id)},
        body=body,
    )


@runtime.dossier_errors
def episodes_ingest(episode_id: EpisodeId, body: EpisodeIngest) -> dict[str, Any]:
    """Ingest an episode's sources (optionally rebuilding them)."""
    return write(
        runtime.get_client(),
        "episodes_ingest",
        path_params={"episode_id": str(episode_id)},
        body=body,
    )


@runtime.dossier_errors
def episodes_analyze(episode_id: EpisodeId) -> dict[str, Any]:
    """Queue the analysis pipeline for an episode (returns the job)."""
    return write(
        runtime.get_client(),
        "episodes_analyze",
        path_params={"episode_id": str(episode_id)},
    )


@runtime.dossier_errors
def episodes_delete(episode_id: EpisodeId, confirm: Confirm = False) -> DeletedResult:
    """Delete an episode (requires confirm=true)."""
    runtime.require_confirm(confirm, "episodes_delete")
    return deleted(
        runtime.get_client(),
        "episodes_delete",
        path_params={"episode_id": str(episode_id)},
    )


def register_writes() -> None:
    """Register this domain's write tools (called only when writes are enabled)."""
    for fn, operation_id in (
        (episodes_create, "episodes_create"),
        (episodes_move_to_season, "episodes_move_to_season"),
        (episodes_set_source_kind, "episodes_set_source_kind"),
        (episodes_ingest, "episodes_ingest"),
        (episodes_analyze, "episodes_analyze"),
        (episodes_delete, "episodes_delete"),
    ):
        runtime.register_tool(fn, operation_id)


runtime.register_tool(episodes_list, "episodes_list")
runtime.register_tool(episodes_get, "episodes_get")
