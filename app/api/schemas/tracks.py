"""Face-track and speaker-turn response models."""

from __future__ import annotations

from datetime import datetime
from typing import Any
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
    # Materialised person attribution (additive; null until resolution
    # runs, person null with kind "unattributed" when it abstained).
    person_id: UUID | None = None
    person_name: str | None = None
    resolution_confidence: float | None = None
    resolution_kind: str | None = None
    evidence_summary: dict[str, Any] | None = None


class SpeakerResolutionOut(APIModel):
    episode_id: UUID
    run_id: UUID
    total_turns: int
    attributed: int
    unattributed: int
    by_kind: dict[str, int]


class EvidenceCandidateOut(APIModel):
    person_id: UUID
    person_name: str
    kind: str
    score: float | None


class UnattributedTurnOut(APIModel):
    turn_id: UUID
    cluster: str
    start_s: float
    end_s: float
    snippet: str
    candidates: list[EvidenceCandidateOut]


class SpeakerOverrideRequest(APIModel):
    person_id: UUID


class TurnSpeakerOverrideOut(APIModel):
    turn_id: UUID
    person_id: UUID
    person_name: str
    kind: str
    score: float
    confidence: float
    resolved_at: datetime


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
    # Person enrichment (additive; present once speaker resolution has
    # run for the episode -- absent on the pre-resolution passthrough).
    person_id: UUID | None = None
    person_name: str | None = None
    speaker_confidence: float | None = None
    resolution_kind: str | None = None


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
    "EvidenceCandidateOut",
    "FaceTrackOut",
    "SpeakerAuditOut",
    "SpeakerOverrideRequest",
    "SpeakerResolutionOut",
    "SpeakerTurnOut",
    "TranscriptOut",
    "TranscriptSegmentOut",
    "TurnSpeakerOverrideOut",
    "UnattributedTurnOut",
]
