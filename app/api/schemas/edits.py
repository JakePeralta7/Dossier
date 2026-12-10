"""Edit project revision response models.

A revision row also carries its workspace-relative storage path. The API never
exposes it: this model declares only the metadata the editor needs, and every
download derives its path from ids inside the service.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal, cast
from uuid import UUID

from app.api.schemas.common import APIModel
from app.models.edit_project import EditProjectRevision

RevisionSource = Literal["worker", "web"]


class EditRevisionOut(APIModel):
    id: UUID
    revision: int
    source: RevisionSource
    base_revision: int | None
    schema_version: int
    sha256: str
    size_bytes: int
    created_at: datetime

    @classmethod
    def from_row(cls, row: EditProjectRevision) -> EditRevisionOut:
        return cls(
            id=row.id,
            revision=row.revision,
            # The database check constraint allows exactly the two values.
            source=cast(RevisionSource, row.source),
            base_revision=row.base_revision,
            schema_version=row.schema_version,
            sha256=row.sha256,
            size_bytes=row.size_bytes,
            created_at=row.created_at,
        )


__all__ = ["EditRevisionOut", "RevisionSource"]
