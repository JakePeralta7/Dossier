"""Episode and source request/response models."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import Field

from app.api.schemas.common import APIModel
from app.core.enums import EpisodeStatus


class EpisodeCreate(APIModel):
    title: str = Field(default="", max_length=500)


class EpisodeIngest(APIModel):
    # Re-ingest takes no path: the stored bucket copy is re-probed in place.
    # The base model forbids unknown keys, so a stale ``source_path`` fails
    # loudly (422) instead of being silently ignored.
    pass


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
    title: str
    source_hash: str | None = None
    duration_s: float | None = None
    status: EpisodeStatus
    created_at: datetime
    updated_at: datetime


class EpisodeDetailOut(EpisodeOut):
    sources: list[SourceOut]
