"""Person, seat, mic and biometric print request/response models."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import Field

from app.api.schemas.common import APIModel


class PersonCreate(APIModel):
    show_id: UUID
    name: str = Field(min_length=1, max_length=200)
    role: str = Field(default="", max_length=200)
    aliases: list[str] = Field(default_factory=list)
    consent: dict[str, Any] = Field(default_factory=dict)


class PersonUpdate(APIModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    role: str | None = Field(default=None, max_length=200)
    aliases: list[str] | None = None
    consent: dict[str, Any] | None = None


class SeatOut(APIModel):
    camera_key: str
    cx: float
    cy: float
    confidence: float


class SeatUpsert(APIModel):
    """Create or adjust one person's seat centre on one camera."""

    cx: float = Field(ge=0.0, le=1.0)
    cy: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class MicOut(APIModel):
    track_title: str
    gain_db: float | None = None


class VoiceprintOut(APIModel):
    id: UUID
    model: str
    quality: float
    episode_id: UUID | None = None
    created_at: datetime


class FaceprintOut(APIModel):
    id: UUID
    model: str
    quality: float
    episode_id: UUID | None = None
    created_at: datetime


class PersonOut(APIModel):
    id: UUID
    show_id: UUID
    name: str
    role: str
    aliases: list[str]
    consent: dict[str, Any]
    created_at: datetime
    updated_at: datetime
    # Mic assignments ride along on the roster so review surfaces can match
    # a dedicated-mic voice cluster to its person without a detail fetch.
    mics: list[MicOut] = Field(default_factory=list)


class PersonDetailOut(PersonOut):
    voiceprints: list[VoiceprintOut]
    faceprints: list[FaceprintOut]
    seats: list[SeatOut]
