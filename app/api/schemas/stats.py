"""Statistics response models (episode, season and show rollups)."""

from __future__ import annotations

from uuid import UUID

from pydantic import Field

from app.api.schemas.common import APIModel


class SpeakerAuditStatsOut(APIModel):
    expected_speech_s: float
    detected_speech_s: float
    detected: bool
    reason: str


class PersonStatsOut(APIModel):
    person_id: UUID
    person_name: str
    speaking_s: float
    speaking_share_pct: float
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
    interruption_attempts: int
    successful_interruption_rate: float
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
    overlap_s: float
    events: int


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
    overlapped_s: float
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
    overlapped_s: float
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