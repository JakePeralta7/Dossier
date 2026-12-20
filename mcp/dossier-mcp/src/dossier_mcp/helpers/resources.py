"""Show resource metadata tools: list, update, archive and restore."""

from __future__ import annotations

from typing import Any

from dossier_client.models import ResourceUpdate

from dossier_mcp import runtime
from dossier_mcp.helpers._shared import paged, write
from dossier_mcp.results import ListResult
from dossier_mcp.schema import Limit, Offset, ResourceId, ShowId

__all__ = [
    "register_writes",
    "resources_archive",
    "resources_list",
    "resources_restore",
    "resources_update",
]


@runtime.dossier_errors
def resources_list(
    show_id: ShowId,
    kind: str | None = None,
    include_archived: bool | None = None,
    limit: Limit = 50,
    offset: Offset = 0,
) -> ListResult:
    """List a show's resources, optionally filtered by kind or archived state."""
    return paged(
        runtime.get_client(),
        "resources_list",
        path_params={"show_id": str(show_id)},
        query={"kind": kind, "include_archived": include_archived},
        limit=limit,
        offset=offset,
    )


@runtime.dossier_errors
def resources_update(
    show_id: ShowId, resource_id: ResourceId, body: ResourceUpdate
) -> dict[str, Any]:
    """Update a resource's name or metadata."""
    return write(
        runtime.get_client(),
        "resources_update",
        path_params={"show_id": str(show_id), "resource_id": str(resource_id)},
        body=body,
    )


@runtime.dossier_errors
def resources_archive(show_id: ShowId, resource_id: ResourceId) -> dict[str, Any]:
    """Archive a resource."""
    return write(
        runtime.get_client(),
        "resources_archive",
        path_params={"show_id": str(show_id), "resource_id": str(resource_id)},
    )


@runtime.dossier_errors
def resources_restore(show_id: ShowId, resource_id: ResourceId) -> dict[str, Any]:
    """Restore an archived resource."""
    return write(
        runtime.get_client(),
        "resources_restore",
        path_params={"show_id": str(show_id), "resource_id": str(resource_id)},
    )


def register_writes() -> None:
    """Register this domain's write tools (called only when writes are enabled)."""
    runtime.register_tool(resources_update, "resources_update")
    runtime.register_tool(resources_archive, "resources_archive")
    runtime.register_tool(resources_restore, "resources_restore")


runtime.register_tool(resources_list, "resources_list")
