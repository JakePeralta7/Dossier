"""Show resource request/response models."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import Field

from app.api.schemas.common import APIModel
from app.models.show_resource import ShowResource


class ResourceOut(APIModel):
    id: UUID
    show_id: UUID
    kind: str
    name: str
    filename: str
    mime: str
    size_bytes: int
    sha256: str
    # The ORM attribute is ``details``: ``metadata`` is reserved on declarative
    # classes. The API keeps the plan's name.
    metadata: dict[str, Any]
    archived_at: datetime | None
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_row(cls, row: ShowResource) -> ResourceOut:
        return cls(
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


class ResourceUpdate(APIModel):
    name: str | None = Field(default=None, max_length=200)
    metadata: dict[str, Any] | None = None


__all__ = ["ResourceOut", "ResourceUpdate"]
