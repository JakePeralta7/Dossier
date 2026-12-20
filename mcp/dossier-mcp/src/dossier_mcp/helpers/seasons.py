"""Season tools: list, create, rename and delete."""

from __future__ import annotations

from typing import Any

from dossier_client.models import SeasonCreate, SeasonUpdate

from dossier_mcp import runtime
from dossier_mcp.helpers._shared import array, deleted, write
from dossier_mcp.results import ArrayResult, DeletedResult
from dossier_mcp.schema import Confirm, SeasonId, ShowId

__all__ = [
    "register_writes",
    "seasons_create",
    "seasons_delete",
    "seasons_list",
    "seasons_rename",
]


@runtime.dossier_errors
def seasons_list(show_id: ShowId) -> ArrayResult:
    """List a show's seasons (bare array, capped by DOSSIER_MAX_ROWS)."""
    return array(
        runtime.get_client(),
        "seasons_list",
        path_params={"show_id": str(show_id)},
    )


@runtime.dossier_errors
def seasons_create(show_id: ShowId, body: SeasonCreate) -> dict[str, Any]:
    """Create a season in a show."""
    return write(
        runtime.get_client(),
        "seasons_create",
        path_params={"show_id": str(show_id)},
        body=body,
    )


@runtime.dossier_errors
def seasons_rename(show_id: ShowId, season_id: SeasonId, body: SeasonUpdate) -> dict[str, Any]:
    """Rename a season."""
    return write(
        runtime.get_client(),
        "seasons_rename",
        path_params={"show_id": str(show_id), "season_id": str(season_id)},
        body=body,
    )


@runtime.dossier_errors
def seasons_delete(show_id: ShowId, season_id: SeasonId, confirm: Confirm = False) -> DeletedResult:
    """Delete a season (requires confirm=true)."""
    runtime.require_confirm(confirm, "seasons_delete")
    return deleted(
        runtime.get_client(),
        "seasons_delete",
        path_params={"show_id": str(show_id), "season_id": str(season_id)},
    )


def register_writes() -> None:
    """Register this domain's write tools (called only when writes are enabled)."""
    runtime.register_tool(seasons_create, "seasons_create")
    runtime.register_tool(seasons_rename, "seasons_rename")
    runtime.register_tool(seasons_delete, "seasons_delete")


runtime.register_tool(seasons_list, "seasons_list")
