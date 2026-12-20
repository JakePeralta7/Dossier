"""People tools: roster and detail, voiceprint metadata, seats and enrollment."""

from __future__ import annotations

from typing import Any

from dossier_client.models import (
    EnrollRequest,
    PersonCreate,
    PersonUpdate,
    SeatUpsert,
)

from dossier_mcp import runtime
from dossier_mcp.helpers._shared import array, deleted, one, paged, write
from dossier_mcp.results import ArrayResult, DeletedResult, ListResult
from dossier_mcp.schema import (
    CameraKey,
    Confirm,
    Limit,
    Offset,
    PersonId,
    ShowId,
)

__all__ = [
    "people_create",
    "people_delete",
    "people_enroll",
    "people_get",
    "people_list",
    "people_list_voiceprints",
    "people_set_seat",
    "people_update",
    "register_writes",
]


@runtime.dossier_errors
def people_list(
    show_id: ShowId | None = None,
    search: str | None = None,
    limit: Limit = 50,
    offset: Offset = 0,
) -> ListResult:
    """List people, optionally filtered by show or name search."""
    return paged(
        runtime.get_client(),
        "people_list",
        query={"show_id": str(show_id) if show_id is not None else None, "search": search},
        limit=limit,
        offset=offset,
    )


@runtime.dossier_errors
def people_get(person_id: PersonId) -> dict[str, Any]:
    """Get one person with their detail fields."""
    return one(
        runtime.get_client(),
        "people_get",
        path_params={"person_id": str(person_id)},
    )


@runtime.dossier_errors
def people_list_voiceprints(person_id: PersonId) -> ArrayResult:
    """List a person's voiceprints (metadata only, capped by DOSSIER_MAX_ROWS)."""
    return array(
        runtime.get_client(),
        "people_list_voiceprints",
        path_params={"person_id": str(person_id)},
    )


@runtime.dossier_errors
def people_create(body: PersonCreate) -> dict[str, Any]:
    """Create a person in a show."""
    return write(runtime.get_client(), "people_create", body=body)


@runtime.dossier_errors
def people_update(person_id: PersonId, body: PersonUpdate) -> dict[str, Any]:
    """Update a person's name, role, aliases or consent metadata."""
    return write(
        runtime.get_client(),
        "people_update",
        path_params={"person_id": str(person_id)},
        body=body,
    )


@runtime.dossier_errors
def people_set_seat(person_id: PersonId, camera_key: CameraKey, body: SeatUpsert) -> dict[str, Any]:
    """Set a person's seat position for one camera."""
    return write(
        runtime.get_client(),
        "people_set_seat",
        path_params={"person_id": str(person_id), "camera_key": camera_key},
        body=body,
    )


@runtime.dossier_errors
def people_enroll(person_id: PersonId, body: EnrollRequest) -> dict[str, Any]:
    """Enroll a voiceprint for a person from an episode cluster."""
    return write(
        runtime.get_client(),
        "people_enroll",
        path_params={"person_id": str(person_id)},
        body=body,
    )


@runtime.dossier_errors
def people_delete(person_id: PersonId, confirm: Confirm = False) -> DeletedResult:
    """Delete a person (requires confirm=true)."""
    runtime.require_confirm(confirm, "people_delete")
    return deleted(
        runtime.get_client(),
        "people_delete",
        path_params={"person_id": str(person_id)},
    )


def register_writes() -> None:
    """Register this domain's write tools (called only when writes are enabled)."""
    for fn, operation_id in (
        (people_create, "people_create"),
        (people_update, "people_update"),
        (people_set_seat, "people_set_seat"),
        (people_enroll, "people_enroll"),
        (people_delete, "people_delete"),
    ):
        runtime.register_tool(fn, operation_id)


runtime.register_tool(people_list, "people_list")
runtime.register_tool(people_get, "people_get")
runtime.register_tool(people_list_voiceprints, "people_list_voiceprints")
