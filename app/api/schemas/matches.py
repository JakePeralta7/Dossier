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



class CarryoverPreviewRowOut(APIModel):
    """One unconfirmed dedicated-mic cluster and its carry-over proposal.

    ``tier`` is one of ``agree`` (the only pre-checkable row),
    ``template_only``, ``title_only``, ``slot_only``, ``conflict`` or
    ``none``; ``reason`` explains the tier in operator words. Template and
    title proposals are named separately so a conflict shows both.
    """

    cluster: str
    mic_key: str
    stream_index: int | None = None
    container: str | None = None
    proposed_person_id: UUID | None = None
    proposed_person_name: str | None = None
    template_person_id: UUID | None = None
    template_person_name: str | None = None
    title_person_id: UUID | None = None
    title_person_name: str | None = None
    tier: str
    reason: str
    precheckable: bool
    turn_count: int
    duration_s: float
    template_episode_id: UUID


class CarryoverPreviewOut(APIModel):
    """Carry-over preview for an episode; abstains with no template episode."""

    episode_id: UUID
    template_episode_id: UUID | None = None
    template_episode_title: str | None = None
    rows: list[CarryoverPreviewRowOut] = []


class CarryoverSelectionIn(APIModel):
    """One operator-selected mic cluster-to-person pair to confirm."""

    cluster: str = Field(min_length=1, max_length=200)
    person_id: UUID


class CarryoverConfirmIn(APIModel):
    """Confirm selected carry-over pairs; ``attested`` is always required.

    Attesting means the operator confirms the cast and mic seating are the
    same as in the template episode. The batch is one-to-one (each person
    at most once) and writes nothing when any part is refused.
    """

    attested: bool
    selections: list[CarryoverSelectionIn] = Field(min_length=1)


class CarryoverConfirmOut(APIModel):
    """The match rows one attested carry-over batch confirmed."""

    episode_id: UUID
    template_episode_id: UUID
    matches: list[MatchOut] = []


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
    assignment_method: str | None = None
    auto_score: float | None = None
    auto_margin: float | None = None
    mic_lift: float | None = None
    asd_votes: int | None = None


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




class FaceClusterEnrol(APIModel):
    """Enrol one face cluster as ``person_id``'s exemplar (seed)."""

    person_id: UUID


class FaceClusterEnrolOut(APIModel):
    """Enrolment outcome: the refreshed cluster plus the faceprint verdict."""

    cluster: FaceClusterOut
    faceprint_id: UUID | None = None
    faceprint_created: bool
    deduped: bool


class SeedCandidateOut(APIModel):
    """One ranked seed-cluster proposal for a person, by mic lift."""

    cluster_key: str
    mic_lift: float | None = None
    samples: int
    assigned_person_id: UUID | None = None
    assigned_person_name: str | None = None


class SeedProposalOut(APIModel):
    """Seed proposals for one roster person (top clusters by mic lift)."""

    person_id: UUID
    person_name: str
    mic_cluster: str | None = None
    candidates: list[SeedCandidateOut]


class SeedProposalsOut(APIModel):
    episode_id: UUID
    proposals: list[SeedProposalOut]


class AutoAssignResultOut(APIModel):
    """One cluster's auto-assign outcome with its scores."""

    cluster_key: str
    route: str
    person_id: UUID | None = None
    person_name: str | None = None
    score: float | None = None
    margin: float | None = None
    runner_up_person_id: UUID | None = None
    runner_up_person_name: str | None = None
    runner_up_score: float | None = None
    mic_lift: float | None = None
    asd_votes: int | None = None
    asd_available: bool = False
    effective_floor: float | None = None
    reason: str = ""


class AutoAssignRunOut(APIModel):
    episode_id: UUID
    enabled: bool
    floor: float
    margin: float
    threshold_source: str
    results: list[AutoAssignResultOut]


class AutoAssignFitOut(APIModel):
    """Fitted thresholds and the labelled evidence behind them.

    ``genuine_n`` is the raw candidate count; ``genuine_distinct_n`` is
    the number of distinct genuine cluster-pair relationships actually
    fitted on. ``fit_precision``/``fit_recall`` describe the fit set
    only (pair-level, same-episode): they are preliminary numbers, not
    a measured precision — see ``caveat``.
    """

    episode_id: UUID
    face_floor: float
    face_margin: float
    model_id: UUID
    genuine_n: int
    genuine_distinct_n: int = 0
    impostor_n: int
    genuine_min: float | None = None
    impostor_max: float | None = None
    genuine_margin_min: float | None = None
    fit_precision: float = 0.0
    fit_recall: float = 0.0
    separable: bool = False
    preliminary: bool = True
    enabled: bool = True
    caveat: str = (
        "preliminary same-episode fit; precision unmeasured until an "
        "independent golden check"
    )


class DerivedSeatOut(APIModel):
    person_id: UUID
    person_name: str
    camera_key: str
    cx: float
    cy: float
    confidence: float
    samples: int
    created: bool


class DerivedSeatRemovedOut(APIModel):
    person_id: UUID
    person_name: str
    camera_key: str


class DeriveSeatsOut(APIModel):
    episode_id: UUID
    seats: list[DerivedSeatOut]
    removed: list[DerivedSeatRemovedOut] = []

__all__ = [
    "AutoAssignFitOut",
    "AutoAssignResultOut",
    "AutoAssignRunOut",
    "CarryoverConfirmIn",
    "CarryoverConfirmOut",
    "CarryoverPreviewOut",
    "CarryoverPreviewRowOut",
    "CarryoverSelectionIn",
    "DerivedSeatOut",
    "DerivedSeatRemovedOut",
    "DeriveSeatsOut",
    "FaceClusterEnrol",
    "FaceClusterEnrolOut",
    "SeedCandidateOut",
    "SeedProposalOut",
    "SeedProposalsOut",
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
