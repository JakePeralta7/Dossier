"""Face-track and speaker-turn response models."""

from __future__ import annotations

from uuid import UUID

from pydantic import ConfigDict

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


class SpeakerAuditOut(APIModel):
    person_id: UUID
    person_name: str
    expected_speech_s: float
    detected_speech_s: float
    detected: bool
    reason: str


class TranscriptSegmentOut(APIModel):
    # The stored transcript is passed through as-is: the producer writes
    # exactly these fields today (``speaker`` omitted when unlabelled), but
    # unknown keys are preserved rather than failing the response, so a
    # future producer field does not break the viewer.
    model_config = ConfigDict(from_attributes=True, extra="allow")

    start_s: float
    end_s: float
    text: str
    speaker: str | None = None


class TranscriptOut(APIModel):
    # Passthrough of the producer's payload (see TranscriptSegmentOut):
    # ``extra="allow"`` keeps stored keys the schema does not name yet.
    model_config = ConfigDict(from_attributes=True, extra="allow")

    version: int
    backend: str
    model: str
    language: str | None
    duration_s: float
    segments: list[TranscriptSegmentOut]


__all__ = [
    "FaceTrackOut",
    "SpeakerAuditOut",
    "SpeakerTurnOut",
    "TranscriptOut",
    "TranscriptSegmentOut",
]
