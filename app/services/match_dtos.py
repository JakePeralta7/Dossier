"""Match outcome data-transfer objects.

Plain frozen dataclasses returned by MatchService and re-exported from
app.services.matches. Extracted verbatim; no database access.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
from uuid import UUID

from app.models.person_match import PersonMatch


@dataclass(frozen=True, slots=True)
class MatchOverview:
    """One diarization cluster plus its current match, if any."""

    cluster: str
    match_id: UUID | None
    person_id: UUID | None
    person_name: str | None
    face_track_id: UUID | None
    score: float
    margin: float
    method: str
    confirmed: bool
    turn_count: int
    duration_s: float
    voiceprint: bool
    # Face evidence attached to the matched person, whichever side carries
    # it: a legacy ``face_track_id`` on this row, or a confirmed face-cluster
    # assignment to the same person in this episode (``face_identity_match``).
    face: bool = False
    # Dedicated-mic key for ``mic:<key>`` clusters, else ``None``.
    mic_key: str | None = None


# ---------------------------------------------------------------------------
# Mic-mapping template carry-over
#
# The preview proposes, never writes: voiceprint scores are not consulted
# anywhere in it (measured near-chance on bleed-heavy lav tracks). Only an
# agree row -- the latest prior episode's confirmed mic match and the
# mic-title prefill naming the same person, on a semantic (non-generic) mic
# key -- is pre-checkable. Everything else is an unchecked suggestion the
# operator reviews row by row before the attested confirm writes anything.

CarryoverTier = Literal["agree", "template_only", "title_only", "slot_only", "conflict", "none"]


@dataclass(frozen=True, slots=True)
class CarryoverPreviewRow:
    """One unconfirmed dedicated-mic cluster and its carry-over proposal."""

    cluster: str
    mic_key: str
    stream_index: int | None
    container: str | None
    proposed_person_id: UUID | None
    proposed_person_name: str | None
    template_person_id: UUID | None
    template_person_name: str | None
    title_person_id: UUID | None
    title_person_name: str | None
    tier: CarryoverTier
    reason: str
    precheckable: bool
    turn_count: int
    duration_s: float
    template_episode_id: UUID


@dataclass(frozen=True, slots=True)
class CarryoverPreview:
    """Previewed carry-over from the latest prior episode, or abstention.

    ``template_episode_id`` is ``None`` (and ``rows`` empty) when the show
    has no earlier episode to carry over from.
    """

    episode_id: UUID
    template_episode_id: UUID | None
    template_episode_title: str | None
    rows: tuple[CarryoverPreviewRow, ...]


@dataclass(frozen=True, slots=True)
class CarryoverSelection:
    """One operator-selected cluster-to-person pair to confirm."""

    cluster: str
    person_id: UUID


@dataclass(frozen=True, slots=True)
class CarryoverConfirmResult:
    """The match rows one attested carry-over batch confirmed."""

    template_episode_id: UUID
    matches: tuple[PersonMatch, ...]


@dataclass(frozen=True, slots=True)
class SplitResult:
    """The cluster a split produced and how many turns moved into it."""

    cluster: str
    moved: int


@dataclass(frozen=True, slots=True)
class FaceClusterOverview:
    """One cross-camera face identity cluster plus its person assignment."""

    key: str
    track_ids: tuple[UUID, ...]
    representative_track_id: UUID
    person_id: UUID | None
    person_name: str | None
    confirmed: bool
    mixed: bool
    embedding_ready: bool
    source_keys: tuple[str, ...]
    assignment_method: str | None = None
    auto_score: float | None = None
    auto_margin: float | None = None
    mic_lift: float | None = None
    asd_votes: int | None = None


@dataclass(frozen=True, slots=True)
class FaceClusterSuggestion:
    """A below-the-bar cluster pair the operator may merge, with reasons."""

    left_key: str
    right_key: str
    avg_cos: float | None
    min_cos: float | None
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class FaceClustersOverview:
    """The episode's face identity clusters, suggestions and exclusions."""

    clusters: tuple[FaceClusterOverview, ...]
    suggestions: tuple[FaceClusterSuggestion, ...]
    conflicts: tuple[tuple[UUID, UUID], ...]
    excluded_track_ids: tuple[UUID, ...]


@dataclass(frozen=True, slots=True)
class FaceAutoInfo:
    """Assignment provenance from the latest face event for a cluster.

    ``method`` is ``"auto"`` (auto-assign) or ``"enrol"`` (exemplar
    enrolment); manual stamps clear the entry, so a shown value always
    describes the assignment currently on the tracks.
    """

    person_id: UUID | None
    method: str
    score: float | None = None
    margin: float | None = None
    mic_lift: float | None = None
    asd_votes: int | None = None


@dataclass(frozen=True, slots=True)
class EnrollExemplarResult:
    """Outcome of enrolling one cluster as a person's face exemplar."""

    cluster: FaceClusterOverview
    faceprint_id: UUID | None
    faceprint_created: bool
    deduped: bool


@dataclass(frozen=True, slots=True)
class SeedCandidate:
    """One ranked seed-cluster proposal for a person, by mic lift."""

    cluster_key: str
    mic_lift: float | None
    samples: int
    assigned_person_id: UUID | None = None
    assigned_person_name: str | None = None


@dataclass(frozen=True, slots=True)
class SeedProposal:
    """Ranked exemplar candidates for one roster person (top three)."""

    person_id: UUID
    person_name: str
    mic_cluster: str | None
    candidates: tuple[SeedCandidate, ...]


@dataclass(frozen=True, slots=True)
class AutoAssignResultRow:
    """One cluster's auto-assign outcome: assigned, queued or suggest-only."""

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


@dataclass(frozen=True, slots=True)
class AutoAssignRun:
    """A whole-episode auto-assign pass with its resolved gate."""

    enabled: bool
    floor: float
    margin: float
    threshold_source: str
    results: tuple[AutoAssignResultRow, ...]


@dataclass(frozen=True, slots=True)
class AutoAssignFit:
    """Fitted thresholds plus the labelled evidence they came from."""

    floor: float
    margin: float
    model_id: UUID
    genuine_n: int
    impostor_n: int
    genuine_min: float | None
    impostor_max: float | None
    genuine_margin_min: float | None
    genuine_distinct_n: int = 0
    fit_precision: float = 0.0
    fit_recall: float = 0.0
    separable: bool = False
    enabled: bool = True


@dataclass(frozen=True, slots=True)
class DerivedSeat:
    """One seat row derived from assigned clusters' detection centres."""

    person_id: UUID
    person_name: str
    camera_key: str
    cx: float
    cy: float
    confidence: float
    samples: int
    created: bool


@dataclass(frozen=True, slots=True)
class DerivedSeatRemoved:
    """A derived seat deleted because its source assignments changed."""

    person_id: UUID
    person_name: str
    camera_key: str


@dataclass(frozen=True, slots=True)
class DeriveSeatsResult:
    """Derived seats written plus derived seats removed by reconciliation."""

    seats: tuple[DerivedSeat, ...]
    removed: tuple[DerivedSeatRemoved, ...]
