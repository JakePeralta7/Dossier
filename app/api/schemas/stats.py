"""Statistics response models (episode, season and show rollups)."""

from __future__ import annotations

from uuid import UUID

from pydantic import Field

from app.api.schemas.common import APIModel

OVERLAPPED_S_DESCRIPTION = (
    "Seconds at least two attributed people are active at once, computed "
    "on raw speaking unions (gap-joined segments never contribute "
    "seconds); activity stretches under 0.3 s are excluded. Mic bleed "
    "inflates this upper bound."
)
OVERLAP_PAIR_S_DESCRIPTION = (
    "Intersection seconds of the two people's raw speaking unions; "
    "intersection intervals under 0.3 s excluded. Symmetric across "
    "directions; bleed-inflated upper bound."
)
OVERLAP_EVENTS_DESCRIPTION = (
    "Directional talk-over onset events on gap-joined utterance "
    "segments (intersections at or above 0.3 s); the later starter is "
    "the talker-over."
)
SPEAKING_SHARE_DESCRIPTION = (
    "Share of total attributed speaking seconds (the sum of per-person "
    "speaking unions). Unions overlap under mic bleed, so this is a "
    "share of attributed speaking, not of runtime; compare words/min."
)
INTERRUPTION_ATTEMPTS_DESCRIPTION = (
    "Segment onsets while another person's segment was active, counted "
    "per victim pair (one onset vs four active bleed segments counts "
    "four attempts): bleed-inflated upper bound, not a conversation "
    "count."
)
INTERRUPTION_RATE_DESCRIPTION = (
    "Successful interruptions divided by attempts. A success requires "
    "at least 0.3 s of actual overlap, the interrupted speaker stopping "
    "within 1.0 s, and the interrupter continuing at least 1.0 s past "
    "that stop. Bleed-inflated upper bound; compare words/min and "
    "response latency."
)


class SpeakerAuditStatsOut(APIModel):
    expected_speech_s: float
    detected_speech_s: float
    detected: bool
    reason: str


class PersonStatsOut(APIModel):
    person_id: UUID
    person_name: str
    speaking_s: float
    speaking_share_pct: float = Field(description=SPEAKING_SHARE_DESCRIPTION)
    turn_count: int
    mean_turn_s: float
    median_turn_s: float
    words: int
    words_per_minute: float
    segment_s: float
    longest_monologue_s: float
    screen_s: float
    screen_pct_runtime: float
    speaking_visible_s: float
    speaking_visible_share_pct: float
    interruptions: int
    interruption_attempts: int = Field(description=INTERRUPTION_ATTEMPTS_DESCRIPTION)
    successful_interruption_rate: float = Field(
        description=INTERRUPTION_RATE_DESCRIPTION
    )
    backchannels: int
    appearances_speaking: int
    appearances_visible: int
    # Null in season/show rollups (clearance is an episode verdict).
    cleared: bool | None = None
    clearance_missing: list[str] = Field(default_factory=list)
    clusters_total: int = 0
    clusters_cleared: int = 0
    audit: SpeakerAuditStatsOut | None = None


class PairOverlapOut(APIModel):
    person_id: UUID
    person_name: str
    other_person_id: UUID
    other_person_name: str
    overlap_s: float = Field(description=OVERLAP_PAIR_S_DESCRIPTION)
    events: int = Field(description=OVERLAP_EVENTS_DESCRIPTION)


class CoverageStatsOut(APIModel):
    segments_total: int
    segments_attributed: int
    segments_attributed_pct: float
    segment_duration_s: float
    segment_duration_attributed_s: float
    segment_duration_attributed_pct: float
    turns_total: int
    turns_attributed: int
    turns_attributed_pct: float
    unattributed_s: float
    unattributed_segment_s: float
    asd_available: bool
    asd_scored_share_pct: float
    asd_chunked_entries: int
    asd_legacy_entries: int
    asd_frame_s: float
    unassigned_face_clusters: int
    transcript_available: bool
    mean_speaker_confidence: float | None


class EpisodeStatsOut(APIModel):
    episode_id: UUID
    show_id: UUID
    season_id: UUID | None
    runtime_s: float
    cast_size: int
    total_speaking_s: float
    speech_s: float
    overlapped_s: float = Field(description=OVERLAPPED_S_DESCRIPTION)
    overlapped_pct_runtime: float
    silence_s: float
    silence_ratio: float
    pairwise: list[PairOverlapOut]
    median_response_latency_s: float | None
    response_latency_count: int
    longest_pause_s: float
    persons: list[PersonStatsOut]
    coverage: CoverageStatsOut


class RollupStatsOut(APIModel):
    scope: str
    show_id: UUID
    season_id: UUID | None
    episode_count: int
    runtime_s: float
    cast_sizes: list[int]
    cast_size_mean: float
    total_speaking_s: float
    speech_s: float
    overlapped_s: float = Field(description=OVERLAPPED_S_DESCRIPTION)
    overlapped_pct_runtime: float
    silence_s: float
    silence_ratio: float
    pairwise: list[PairOverlapOut]
    median_response_latency_s: float | None
    response_latency_count: int
    longest_pause_s: float
    audit_flag_episodes: int
    persons: list[PersonStatsOut]
    coverage: CoverageStatsOut