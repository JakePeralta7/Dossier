"""Transport-neutral season read models.

Frozen dataclasses built by SeasonService from ORM rows; API schemas map
from these and never import an ORM entity. No database access.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

from app.models.season import Season


@dataclass(frozen=True, slots=True)
class SeasonDTO:
    id: UUID
    show_id: UUID
    name: str
    episode_count: int
    created_at: datetime
    updated_at: datetime


def season_dto(row: Season, episode_count: int) -> SeasonDTO:
    return SeasonDTO(
        id=row.id,
        show_id=row.show_id,
        name=row.name,
        episode_count=episode_count,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )
