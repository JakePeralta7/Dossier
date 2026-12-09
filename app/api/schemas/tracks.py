"""Face-track and speaker-turn response models."""

from __future__ import annotations

from uuid import UUID

from app.api.schemas.common import APIModel


class FaceTrackOut(APIModel):
    id: UUID
    episode_id: UUID
    source_id: UUID
    start_s: float
    end_s: float
    cx: float
    cy: float
    w: float
    h: float
    cluster: str
    quality: float


class SpeakerTurnOut(APIModel):
    id: UUID
    episode_id: UUID
    cluster: str
    start_s: float
    end_s: float
    origin: str
    confidence: float
    overlap: bool | None
    asd_score: float | None
    face_track_id: UUID | None


__all__ = ["FaceTrackOut", "SpeakerTurnOut"]
