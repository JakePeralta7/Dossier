"""Episode and source request/response models."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Literal
from uuid import UUID

from pydantic import Field

from app.api.schemas.common import APIModel
from app.core.enums import EpisodeStatus

if TYPE_CHECKING:
    from app.models.episode import Episode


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

    kind: Literal["mic", "mixed"]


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
    def from_row(cls, row: Episode) -> EpisodeOut:
        """Build from an episode whose ``show``/``season`` are eager-loaded."""

        return cls(
            id=row.id,
            show_id=row.show_id,
            show_name=row.show.name,
            season_id=row.season_id,
            season_name=row.season.name if row.season is not None else None,
            title=row.title,
            source_hash=row.source_hash,
            duration_s=row.duration_s,
            status=row.status,
            created_at=row.created_at,
            updated_at=row.updated_at,
        )


class EpisodeDetailOut(EpisodeOut):
    sources: list[SourceOut]
    # True only on an upload response whose program file matched an existing
    # episode: nothing was imported and no analysis was enqueued.
    already_existed: bool = False

    @classmethod
    def from_row(
        cls, row: Episode, *, already_existed: bool = False
    ) -> EpisodeDetailOut:
        return cls(
            id=row.id,
            show_id=row.show_id,
            show_name=row.show.name,
            season_id=row.season_id,
            season_name=row.season.name if row.season is not None else None,
            title=row.title,
            source_hash=row.source_hash,
            duration_s=row.duration_s,
            status=row.status,
            created_at=row.created_at,
            updated_at=row.updated_at,
            sources=[SourceOut.model_validate(source) for source in row.sources],
            already_existed=already_existed,
        )
