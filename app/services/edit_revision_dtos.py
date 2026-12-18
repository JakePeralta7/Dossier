"""Transport-neutral edit-project revision read models."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

from app.models.edit_project import EditProjectRevision


@dataclass(frozen=True, slots=True)
class EditRevisionDTO:
    id: UUID
    revision: int
    source: str
    base_revision: int | None
    schema_version: int
    sha256: str
    size_bytes: int
    created_at: datetime


def edit_revision_dto(row: EditProjectRevision) -> EditRevisionDTO:
    return EditRevisionDTO(
        id=row.id,
        revision=row.revision,
        # The database check constraint allows exactly worker/web.
        source=row.source,
        base_revision=row.base_revision,
        schema_version=row.schema_version,
        sha256=row.sha256,
        size_bytes=row.size_bytes,
        created_at=row.created_at,
    )
