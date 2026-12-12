"""Mapping, enrollment and export request/response models."""

from __future__ import annotations

from typing import Literal
from uuid import UUID

from pydantic import Field

from app.api.schemas.common import APIModel


class MatchOverviewOut(APIModel):
    cluster: str
    match_id: UUID | None = None
    person_id: UUID | None = None
    person_name: str | None = None
    face_track_id: UUID | None = None
    score: float
    margin: float
    method: str
    confirmed: bool
    turn_count: int
    duration_s: float
    voiceprint: bool
    face: bool = False
    mic_key: str | None = None


class MatchUpsert(APIModel):
    """Replace the match for ``cluster``.

    ``person_id``/``face_track_id`` are assignments as a whole: omitting or
    sending ``null`` clears that side. ``confirmed=true`` requires a person.
    """

    cluster: str = Field(min_length=1, max_length=200)
    person_id: UUID | None = None
    face_track_id: UUID | None = None
    confirmed: bool = False


class MatchOut(APIModel):
    id: UUID
    episode_id: UUID
    cluster: str
    person_id: UUID | None = None
    face_track_id: UUID | None = None
    score: float
    margin: float
    method: str
    confirmed: bool


class MatchMerge(APIModel):
    """Move every turn from one cluster into another."""

    from_cluster: str = Field(min_length=1, max_length=200)
    into_cluster: str = Field(min_length=1, max_length=200)


class MatchMergeOut(APIModel):
    from_cluster: str
    into_cluster: str
    moved_turns: int


class MatchSplit(APIModel):
    """Move selected turns of a cluster into a new (or named) cluster."""

    turn_ids: list[UUID] = Field(min_length=1)
    new_cluster: str | None = Field(default=None, min_length=1, max_length=200)


class MatchSplitOut(APIModel):
    cluster: str
    moved: int


class FaceClusterOut(APIModel):
    """One cross-camera face identity cluster and its person assignment."""

    key: str
    track_ids: list[UUID]
    representative_track_id: UUID
    person_id: UUID | None = None
    person_name: str | None = None
    confirmed: bool
    mixed: bool
    embedding_ready: bool
    source_keys: list[str]


class FaceClusterSuggestionOut(APIModel):
    """A below-the-bar cluster pair offered as a merge suggestion."""

    left_key: str
    right_key: str
    avg_cos: float | None = None
    min_cos: float | None = None
    reasons: list[str]


class FaceConflictOut(APIModel):
    """An operator must-link contradicting a hard cannot-link."""

    track_ids: list[UUID]


class FaceClustersOut(APIModel):
    clusters: list[FaceClusterOut]
    suggestions: list[FaceClusterSuggestionOut]
    conflicts: list[FaceConflictOut]
    excluded_track_ids: list[UUID]


class FaceClusterAssign(APIModel):
    """Attach a whole face cluster to ``person_id`` (or clear it with null)."""

    person_id: UUID | None = None
    confirmed: bool = False


class FaceClusterMerge(APIModel):
    """Must-link two face clusters by their current keys."""

    from_key: str = Field(min_length=1, max_length=200)
    into_key: str = Field(min_length=1, max_length=200)


class FaceClusterSplit(APIModel):
    """Split ``track_ids`` out of a face cluster into their own group."""

    cluster_key: str = Field(min_length=1, max_length=200)
    track_ids: list[UUID] = Field(min_length=1)


class FaceTrackExclude(APIModel):
    excluded: bool


class EnrollRequest(APIModel):
    episode_id: UUID
    cluster: str = Field(min_length=1, max_length=200)


class IdentityCandidateOut(APIModel):
    """One ranked person; ``accepted`` means the thresholds were met."""

    person_id: UUID
    person_name: str
    score: float
    margin: float
    accepted: bool
    evidence: Literal["voice", "face"]


class FaceSuggestionOut(APIModel):
    face_track_id: UUID
    cluster: str
    start_s: float
    end_s: float
    quality: float
    candidates: list[IdentityCandidateOut]


class ClusterSuggestionOut(APIModel):
    cluster: str
    voice_quality: float
    voice_candidates: list[IdentityCandidateOut]
    face_suggestions: list[FaceSuggestionOut]


class IdentitySuggestionsOut(APIModel):
    episode_id: UUID
    match_floor: float
    match_margin: float
    threshold_source: str
    face_match_floor: float
    face_match_margin: float
    face_threshold_source: str
    clusters: list[ClusterSuggestionOut]
    skipped: list[str]


__all__ = [
    "ClusterSuggestionOut",
    "EnrollRequest",
    "FaceClusterAssign",
    "FaceClusterMerge",
    "FaceClusterOut",
    "FaceClusterSplit",
    "FaceClusterSuggestionOut",
    "FaceClustersOut",
    "FaceConflictOut",
    "FaceSuggestionOut",
    "FaceTrackExclude",
    "IdentityCandidateOut",
    "IdentitySuggestionsOut",
    "MatchMerge",
    "MatchMergeOut",
    "MatchOut",
    "MatchOverviewOut",
    "MatchSplit",
    "MatchSplitOut",
    "MatchUpsert",
]
