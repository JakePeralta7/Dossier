"""Transport-neutral show-resource read models."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID

from app.models.show_resource import ShowResource


@dataclass(frozen=True, slots=True)
class ResourceDTO:
    id: UUID
    show_id: UUID
    kind: str
    name: str
    filename: str
    mime: str
    size_bytes: int
    sha256: str
    metadata: dict[str, Any]
    archived_at: datetime | None
    created_at: datetime
    updated_at: datetime


def resource_dto(row: ShowResource) -> ResourceDTO:
    """Map a row to the API read model.

    The ORM attribute is ``details`` (``metadata`` is reserved on declarative
    classes); the API keeps the plan's name.
    """

    return ResourceDTO(
        id=row.id,
        show_id=row.show_id,
        kind=row.kind,
        name=row.name,
        filename=row.filename,
        mime=row.mime,
        size_bytes=row.size_bytes,
        sha256=row.sha256,
        metadata=row.details,
        archived_at=row.archived_at,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )
