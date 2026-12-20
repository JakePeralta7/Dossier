"""Show tools: list, get, list people and create."""

from __future__ import annotations

from typing import Any

from dossier_client.models import ShowCreate

from dossier_mcp import runtime
from dossier_mcp.helpers._shared import one, paged, write
from dossier_mcp.results import ListResult
from dossier_mcp.schema import Limit, Offset, ShowId

__all__ = ["register_writes", "shows_create", "shows_get", "shows_list", "shows_list_people"]


@runtime.dossier_errors
def shows_list(limit: Limit = 50, offset: Offset = 0) -> ListResult:
    """List shows (paginated envelope)."""
    return paged(runtime.get_client(), "shows_list", limit=limit, offset=offset)


@runtime.dossier_errors
def shows_get(show_id: ShowId) -> dict[str, Any]:
    """Get one show with its detail fields."""
    return one(runtime.get_client(), "shows_get", path_params={"show_id": str(show_id)})


@runtime.dossier_errors
def shows_list_people(
    show_id: ShowId,
    search: str | None = None,
    limit: Limit = 50,
    offset: Offset = 0,
) -> ListResult:
    """List people attached to a show (optional name search)."""
    return paged(
        runtime.get_client(),
        "shows_list_people",
        path_params={"show_id": str(show_id)},
        query={"search": search},
        limit=limit,
        offset=offset,
    )


@runtime.dossier_errors
def shows_create(body: ShowCreate) -> dict[str, Any]:
    """Create a show."""
    return write(runtime.get_client(), "shows_create", body=body)


def register_writes() -> None:
    """Register this domain's write tools (called only when writes are enabled)."""
    runtime.register_tool(shows_create, "shows_create")


runtime.register_tool(shows_list, "shows_list")
runtime.register_tool(shows_get, "shows_get")
runtime.register_tool(shows_list_people, "shows_list_people")
