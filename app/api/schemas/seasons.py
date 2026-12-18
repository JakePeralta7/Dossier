"""Season request and response models."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import Field

from app.api.schemas.common import APIModel
from app.services.season_dtos import SeasonDTO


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
    def from_dto(cls, dto: SeasonDTO) -> SeasonOut:
        return cls(
            id=dto.id,
            show_id=dto.show_id,
            name=dto.name,
            episode_count=dto.episode_count,
            created_at=dto.created_at,
            updated_at=dto.updated_at,
        )


__all__ = ["SeasonCreate", "SeasonOut", "SeasonUpdate"]
