"""Episode and source request/response models."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import Field, model_validator

from app.api.schemas.common import APIModel
from app.core.enums import EpisodeStatus


class EpisodeCreate(APIModel):
    title: str = Field(default="", max_length=500)
    # ``source_path`` is only meaningful relative to a configured media
    # root (``storage_root``): the masters are imported into the bucket.
    # The former bare server-path mode (a bundle under the local datasets
    # directory) is removed - create via multipart upload or a media root.
    source_path: str | None = Field(default=None, max_length=4096)
    storage_root: str | None = Field(default=None, max_length=64)

    @model_validator(mode="after")
    def _source_path_requires_storage_root(self) -> EpisodeCreate:
        if self.source_path and not self.storage_root:
            raise ValueError(
                "source_path requires storage_root; upload the files or "
                "choose a media root instead"
            )
        return self


class EpisodeIngest(APIModel):
    # Only meaningful for reference episodes: a folder relative to the
    # episode's stored media root. Managed episodes re-ingest in place
    # from the bucket (empty path); a path for them is rejected.
    source_path: str | None = Field(default=None, max_length=4096)


class SourceOut(APIModel):
    id: UUID
    kind: str
    key: str
    path: str
    root: str = ""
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
    storage: str = "managed"
    media_root: str = ""
    created_at: datetime
    updated_at: datetime


class EpisodeDetailOut(EpisodeOut):
    sources: list[SourceOut]
