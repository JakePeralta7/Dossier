"""Season request and response models."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import Field

from app.api.schemas.common import APIModel
from app.models.season import Season


class SeasonCreate(APIModel):
    name: str = Field(min_length=1, max_length=200)


class SeasonUpdate(APIModel):
    name: str = Field(min_length=1, max_length=200)


class SeasonOut(APIModel):
    id: UUID
    show_id: UUID
    name: str
    episode_count: int
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_row(cls, row: Season, episode_count: int) -> SeasonOut:
        return cls(
            id=row.id,
            show_id=row.show_id,
            name=row.name,
            episode_count=episode_count,
            created_at=row.created_at,
            updated_at=row.updated_at,
        )


__all__ = ["SeasonCreate", "SeasonOut", "SeasonUpdate"]
