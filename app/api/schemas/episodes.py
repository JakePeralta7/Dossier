"""Episode and source request/response models."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import Field

from app.api.schemas.common import APIModel
from app.core.enums import EpisodeStatus
from app.core.enums import SourceKind as CoreSourceKind
from app.services.episode_dtos import EpisodeDetailDTO, EpisodeDTO, SourceDTO


class EpisodeCreate(APIModel):
    title: str = Field(default="", max_length=500)
    season_id: UUID


class EpisodeIngest(APIModel):
    # Re-ingest takes no path: the stored bucket copy is re-probed in place.
    # The base model forbids unknown keys, so a stale ``source_path`` fails
    # loudly (422) instead of being silently ignored.
    #
    # ``rebuild_sources`` lifts the pending/failed restriction so a ready
    # episode can re-derive its sources from the stored bundle after a
    # discovery fix (for example a microphone the old rules dropped). It is
    # refused while any job for the episode is active and once operator labels
    # or matches exist, because those describe the old sources.
    rebuild_sources: bool = False


class EpisodeSeasonUpdate(APIModel):
    # The field must be present: null unassigns the episode ("Needs season"),
    # a UUID assigns it. A missing key is a 422, never a silent unassign.
    season_id: UUID | None


class SourceKindUpdate(APIModel):
    """Operator override of the ingest classifier's mic/program-mix verdict."""

    kind: Literal[CoreSourceKind.MIC, CoreSourceKind.MIXED]


class SourceOut(APIModel):
    id: UUID
    kind: str
    key: str
    path: str
    role: str = ""
    stream_index: int | None = None
    sha256: str
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    sample_rate: int | None = None
    channels: int | None = None

    @classmethod
    def from_dto(cls, dto: SourceDTO) -> SourceOut:
        return cls(
            id=dto.id,
            kind=dto.kind,
            key=dto.key,
            path=dto.path,
            role=dto.role,
            stream_index=dto.stream_index,
            sha256=dto.sha256,
            width=dto.width,
            height=dto.height,
            fps=dto.fps,
            sample_rate=dto.sample_rate,
            channels=dto.channels,
        )


def _episode_out_fields(dto: EpisodeDTO) -> dict[str, Any]:
    return {
        "id": dto.id,
        "show_id": dto.show_id,
        "show_name": dto.show_name,
        "season_id": dto.season_id,
        "season_name": dto.season_name,
        "title": dto.title,
        "source_hash": dto.source_hash,
        "duration_s": dto.duration_s,
        "status": dto.status,
        "created_at": dto.created_at,
        "updated_at": dto.updated_at,
    }


class EpisodeOut(APIModel):
    id: UUID
    show_id: UUID
    show_name: str
    season_id: UUID | None = None
    season_name: str | None = None
    title: str
    source_hash: str | None = None
    duration_s: float | None = None
    status: EpisodeStatus
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_dto(cls, dto: EpisodeDTO) -> EpisodeOut:
        return cls(**_episode_out_fields(dto))


class EpisodeDetailOut(EpisodeOut):
    sources: list[SourceOut]
    # True only on an upload response whose program file matched an existing
    # episode: nothing was imported and no analysis was enqueued.
    already_existed: bool = False

    # The detail DTO refines the summary DTO; the narrower parameter is intended.
    @classmethod
    def from_dto(  # type: ignore[override]
        cls, dto: EpisodeDetailDTO, *, already_existed: bool = False
    ) -> EpisodeDetailOut:
        return cls(
            **_episode_out_fields(dto),
            sources=[SourceOut.from_dto(source) for source in dto.sources],
            already_existed=already_existed,
        )
