"""Transport-neutral episode read models.

Frozen dataclasses built by EpisodeService from ORM rows whose relationships
the repository has already eager-loaded. API schemas map from these; they
never read an ORM relationship.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID

from app.core.enums import SourceKind
from app.models.episode import Episode
from app.models.source import Source


@dataclass(frozen=True, slots=True)
class SourceDTO:
    id: UUID
    kind: SourceKind
    key: str
    path: str
    role: str
    stream_index: int | None
    sha256: str
    width: int | None
    height: int | None
    fps: float | None
    sample_rate: int | None
    channels: int | None


@dataclass(frozen=True, slots=True)
class EpisodeDTO:
    id: UUID
    show_id: UUID
    show_name: str
    season_id: UUID | None
    season_name: str | None
    title: str
    source_hash: str | None
    duration_s: float | None
    status: str
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True, slots=True)
class EpisodeDetailDTO(EpisodeDTO):
    sources: tuple[SourceDTO, ...]


def source_dto(row: Source) -> SourceDTO:
    return SourceDTO(
        id=row.id,
        kind=row.kind,
        key=row.key,
        path=row.path,
        role=row.role,
        stream_index=row.stream_index,
        sha256=row.sha256,
        width=row.width,
        height=row.height,
        fps=row.fps,
        sample_rate=row.sample_rate,
        channels=row.channels,
    )


def _episode_fields(row: Episode) -> dict[str, Any]:
    return {
        "id": row.id,
        "show_id": row.show_id,
        "show_name": row.show.name,
        "season_id": row.season_id,
        "season_name": row.season.name if row.season is not None else None,
        "title": row.title,
        "source_hash": row.source_hash,
        "duration_s": row.duration_s,
        "status": row.status,
        "created_at": row.created_at,
        "updated_at": row.updated_at,
    }


def episode_dto(row: Episode) -> EpisodeDTO:
    """Map a row whose ``show``/``season`` the repository has loaded."""

    return EpisodeDTO(**_episode_fields(row))


def episode_detail_dto(row: Episode) -> EpisodeDetailDTO:
    """Map a row whose ``show``/``season``/``sources`` are loaded."""

    return EpisodeDetailDTO(
        **_episode_fields(row),
        sources=tuple(source_dto(source) for source in row.sources),
    )
