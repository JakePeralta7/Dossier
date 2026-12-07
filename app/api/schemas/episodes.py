"""Episode and source request/response models."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import Field

from app.api.schemas.common import APIModel
from app.core.enums import EpisodeStatus


class EpisodeCreate(APIModel):
    title: str = Field(default="", max_length=500)
    # A server-side bundle path. When present, ingest runs synchronously.
    source_path: str | None = Field(default=None, max_length=4096)


class EpisodeIngest(APIModel):
    source_path: str | None = Field(default=None, max_length=4096)


class SourceOut(APIModel):
    id: UUID
    kind: str
    key: str
    path: str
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
