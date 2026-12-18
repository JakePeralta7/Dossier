"""Show resource request/response models."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import Field

from app.api.schemas.common import APIModel
from app.services.resource_dtos import ResourceDTO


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
    def from_dto(cls, dto: ResourceDTO) -> ResourceOut:
        return cls(
            id=dto.id,
            show_id=dto.show_id,
            kind=dto.kind,
            name=dto.name,
            filename=dto.filename,
            mime=dto.mime,
            size_bytes=dto.size_bytes,
            sha256=dto.sha256,
            metadata=dto.metadata,
            archived_at=dto.archived_at,
            created_at=dto.created_at,
            updated_at=dto.updated_at,
        )


class ResourceUpdate(APIModel):
    name: str | None = Field(default=None, max_length=200)
    metadata: dict[str, Any] | None = None


__all__ = ["ResourceOut", "ResourceUpdate"]
