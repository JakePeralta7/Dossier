"""Episode/season/show speaking, overlap and coverage statistics.

Pure interval rules plus a service over materialised tables (resolved
speaker turns, confirmed face assignments, the stored transcript,
analysis/asd.json, speaker-audit rows and the identity-review clearance
overview). No model runs at request time. Definitions and constants are
documented in docs/review.md ("Statistics definitions"); the short form:

- Speaking seconds per person: union of resolved turns. Turn stats use
  the raw resolved turns.
- Overlap seconds (headline and pairwise) use the raw speaking unions;
  stretches/intersections under MIN_OVERLAP_EVENT_S never contribute
  seconds. Gap-joined utterance segments (SEGMENT_JOIN_GAP_S) are used
  only for event onsets (pairwise directional events, interruptions,
  backchannels), where joining fragments is semantically needed.
  Speaking seconds never use joined segments (joins carry no extra
  seconds).
- Response latency uses the attributed transcript segment floor, the
  only sequential floor in the materialised data.
- Screen seconds: union of confirmed-assigned, non-excluded face tracks.
- Bleed: per-mic VAD hears the room, so speaking/overlap magnitudes on
  S7E10 are upper bounds (see docs/review.md). Stats disclose this
  through segment confidence and coverage rather than hiding it.
"""

from __future__ import annotations

import logging
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from app.config import settings
from app.models.episode import Episode
from app.models.show import Show
from app.repositories.episode import EpisodeRepository
from app.repositories.season import SeasonRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import BaseService
from app.services.stats_intervals import (
    Interval,
    _mean,
    _median,
    _pct,
)
from app.services.stats_intervals import (
    backchannel_counts as backchannel_counts,
)
from app.services.stats_intervals import (
    clip_intervals as clip_intervals,
)
from app.services.stats_intervals import (
    interruption_counts as interruption_counts,
)
from app.services.stats_intervals import (
    intersection_seconds as intersection_seconds,
)
from app.services.stats_intervals import (
    join_segments as join_segments,
)
from app.services.stats_intervals import (
    longest_pause as longest_pause,
)
from app.services.stats_intervals import (
    overlapped_seconds as overlapped_seconds,
)
from app.services.stats_intervals import (
    pairwise_overlap as pairwise_overlap,
)
from app.services.stats_intervals import (
    response_latencies as response_latencies,
)
from app.services.stats_intervals import (
    union_seconds as union_seconds,
)
from app.services.stats_readmodel import (
    AsdCoverageCache,
    AsdCoverageEntry,
    AuditStats,
    CoverageStats,
    StatsReadModel,
    _EpisodeIntermediate,
    _PersonIntermediate,
)
from app.storage import datasets_store
from app.storage.base import ObjectStore

logger = logging.getLogger("dossier.stats")

# HEAD-keyed ASD coverage cache: (object key, etag-or-size:mtime token)
# -> parsed (available, chunked, legacy, intervals). Cleared wholesale
# at the bound; failures are never cached so a retry re-HEADs. The cache
# object is owned here and injected into the read model; when a caller
# does not inject one, every StatsService shares this default instance,
# exactly as the former module-global cache behaved across the
# per-request service instances. ``_ASD_COVERAGE_CACHE`` stays as an
# alias of that default cache's backing dict for existing callers.
_ASD_COVERAGE_CACHE_MAX = 128
_DEFAULT_ASD_COVERAGE_CACHE = AsdCoverageCache(max_entries=_ASD_COVERAGE_CACHE_MAX)
_ASD_COVERAGE_CACHE: dict[tuple[str, str], AsdCoverageEntry] = _DEFAULT_ASD_COVERAGE_CACHE.entries


# ---------------------------------------------------------------------------
# Result shapes (field names mirror app/api/schemas/stats.py)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PersonStats:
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
    cleared: bool | None = None
    clearance_missing: list[str] = field(default_factory=list)
    clusters_total: int = 0
    clusters_cleared: int = 0
    audit: AuditStats | None = None


@dataclass(frozen=True, slots=True)
class PairOverlap:
    person_id: UUID
    person_name: str
    other_person_id: UUID
    other_person_name: str
    overlap_s: float
    events: int


@dataclass(frozen=True, slots=True)
class EpisodeStats:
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
    pairwise: list[PairOverlap]
    median_response_latency_s: float | None
    response_latency_count: int
    longest_pause_s: float
    persons: list[PersonStats]
    coverage: CoverageStats


@dataclass(frozen=True, slots=True)
class RollupStats:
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
    pairwise: list[PairOverlap]
    median_response_latency_s: float | None
    response_latency_count: int
    longest_pause_s: float
    audit_flag_episodes: int
    persons: list[PersonStats]
    coverage: CoverageStats


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


class StatsService(BaseService):
    """Materialised-data statistics for episodes, seasons and shows."""

    def __init__(
        self,
        uow: UnitOfWork,
        *,
        store: ObjectStore | None = None,
        asd_coverage_cache: AsdCoverageCache | None = None,
    ) -> None:
        super().__init__(uow)
        self._store = datasets_store(settings, injected=store)
        self._asd_coverage_cache = (
            _DEFAULT_ASD_COVERAGE_CACHE if asd_coverage_cache is None else asd_coverage_cache
        )
        self._readmodel = StatsReadModel(
            uow, store=self._store, asd_coverage_cache=self._asd_coverage_cache
        )

    async def episode_stats(self, episode_id: UUID) -> EpisodeStats:
        episode = await self._uow.repository(Episode).require(episode_id)
        data = await self._episode_intermediate(episode)
        return EpisodeStats(
            episode_id=data.episode_id,
            show_id=data.show_id,
            season_id=data.season_id,
            runtime_s=data.runtime_s,
            cast_size=data.cast_size,
            total_speaking_s=data.total_speaking_s,
            speech_s=data.speech_s,
            overlapped_s=data.overlapped_s,
            overlapped_pct_runtime=_pct(data.overlapped_s, data.runtime_s),
            silence_s=data.silence_s,
            silence_ratio=(data.silence_s / data.runtime_s) if data.runtime_s > 0 else 0.0,
            pairwise=_pair_rows(data.pairwise, _names(data.persons)),
            median_response_latency_s=(
                float(statistics.median(data.latencies)) if data.latencies else None
            ),
            response_latency_count=len(data.latencies),
            longest_pause_s=data.longest_pause_s,
            persons=_person_rows(list(data.persons.values()), data),
            coverage=data.coverage,
        )

    async def season_stats(self, show_id: UUID, season_id: UUID) -> RollupStats:
        await self._uow.repository(Show).require(show_id)
        season = await self._uow.repo(SeasonRepository).require_for_show(show_id, season_id)
        episodes = await self._uow.repo(EpisodeRepository).list_all_for_rollup(show_id, season_id)
        return await self._rollup(episodes, "season", show_id, season.id)

    async def show_stats(self, show_id: UUID) -> RollupStats:
        await self._uow.repository(Show).require(show_id)
        episodes = await self._uow.repo(EpisodeRepository).list_all_for_rollup(show_id)
        return await self._rollup(episodes, "show", show_id, None)

    async def _rollup(
        self,
        episodes: list[Episode],
        scope: str,
        show_id: UUID,
        season_id: UUID | None,
    ) -> RollupStats:
        intermediates = [await self._episode_intermediate(ep) for ep in episodes]
        pooled: dict[UUID, _PersonIntermediate] = {}
        for data in intermediates:
            for pid, person in data.persons.items():
                row = pooled.get(pid)
                if row is None:
                    row = _PersonIntermediate(person_id=pid, person_name=person.person_name)
                    pooled[pid] = row
                row.speaking_s += person.speaking_s
                row.turn_durations.extend(person.turn_durations)
                row.words += person.words
                row.segment_s += person.segment_s
                row.screen_s += person.screen_s
                row.speaking_visible_s += person.speaking_visible_s
                row.interruptions += person.interruptions
                row.interruption_attempts += person.interruption_attempts
                row.backchannels += person.backchannels
                row.appearances_speaking += person.appearances_speaking
                row.appearances_visible += person.appearances_visible
                # Rollups carry no per-episode clearance or audit verdict.
                row.cleared = None
        runtime = sum(d.runtime_s for d in intermediates)
        total_speaking = sum(d.total_speaking_s for d in intermediates)
        speech = sum(d.speech_s for d in intermediates)
        overlapped = sum(d.overlapped_s for d in intermediates)
        silence = sum(d.silence_s for d in intermediates)
        latencies = [gap for d in intermediates for gap in d.latencies]
        pairwise: dict[tuple[UUID, UUID], tuple[float, int]] = defaultdict(lambda: (0.0, 0))
        for data in intermediates:
            for pair, (seconds, events) in data.pairwise.items():
                prev_s, prev_e = pairwise[pair]
                pairwise[pair] = (prev_s + seconds, prev_e + events)
        names = {pid: row.person_name for pid, row in pooled.items()}
        coverage = _rollup_coverage(intermediates)
        pseudo = _TotalsView(runtime_s=runtime, total_speaking_s=total_speaking)
        cast_sizes = [d.cast_size for d in intermediates]
        return RollupStats(
            scope=scope,
            show_id=show_id,
            season_id=season_id,
            episode_count=len(intermediates),
            runtime_s=runtime,
            cast_sizes=cast_sizes,
            cast_size_mean=(statistics.fmean(cast_sizes) if cast_sizes else 0.0),
            total_speaking_s=total_speaking,
            speech_s=speech,
            overlapped_s=overlapped,
            overlapped_pct_runtime=_pct(overlapped, runtime),
            silence_s=silence,
            silence_ratio=(silence / runtime) if runtime > 0 else 0.0,
            pairwise=_pair_rows(dict(pairwise), names),
            median_response_latency_s=(float(statistics.median(latencies)) if latencies else None),
            response_latency_count=len(latencies),
            longest_pause_s=max((d.longest_pause_s for d in intermediates), default=0.0),
            audit_flag_episodes=sum(1 for d in intermediates if d.audit_flagged),
            persons=_person_rows(list(pooled.values()), pseudo),
            coverage=coverage,
        )

    async def _episode_intermediate(self, episode: Episode) -> _EpisodeIntermediate:
        return await self._readmodel._episode_intermediate(episode)

    async def _transcript_segments(self, episode_id: UUID) -> tuple[list[Any], bool]:
        return await self._readmodel._transcript_segments(episode_id)

    async def _asd_coverage(self, episode: Episode) -> tuple[bool, int, int, list[Interval]]:
        return await self._readmodel._asd_coverage(episode)


@dataclass(frozen=True, slots=True)
class _TotalsView:
    runtime_s: float
    total_speaking_s: float


def _names(persons: dict[UUID, _PersonIntermediate]) -> dict[UUID, str]:
    return {pid: row.person_name for pid, row in persons.items()}


def _pair_rows(
    pairwise: dict[tuple[UUID, UUID], tuple[float, int]],
    names: dict[UUID, str],
) -> list[PairOverlap]:
    rows = [
        PairOverlap(
            person_id=first,
            person_name=names.get(first, "Unknown"),
            other_person_id=second,
            other_person_name=names.get(second, "Unknown"),
            overlap_s=seconds,
            events=events,
        )
        for (first, second), (seconds, events) in pairwise.items()
        if seconds > 0 or events > 0
    ]
    rows.sort(key=lambda r: (-r.overlap_s, r.person_name, r.other_person_name))
    return rows


def _person_rows(
    rows: list[_PersonIntermediate], totals: _TotalsView | _EpisodeIntermediate
) -> list[PersonStats]:
    runtime = totals.runtime_s
    total_speaking = totals.total_speaking_s
    result: list[PersonStats] = []
    for row in rows:
        result.append(
            PersonStats(
                person_id=row.person_id,
                person_name=row.person_name,
                speaking_s=row.speaking_s,
                speaking_share_pct=_pct(row.speaking_s, total_speaking),
                turn_count=len(row.turn_durations),
                mean_turn_s=_mean(row.turn_durations),
                median_turn_s=_median(row.turn_durations),
                words=row.words,
                words_per_minute=(row.words / (row.segment_s / 60.0) if row.segment_s > 0 else 0.0),
                segment_s=row.segment_s,
                longest_monologue_s=(max(row.turn_durations) if row.turn_durations else 0.0),
                screen_s=row.screen_s,
                screen_pct_runtime=_pct(row.screen_s, runtime),
                speaking_visible_s=row.speaking_visible_s,
                speaking_visible_share_pct=_pct(row.speaking_visible_s, row.speaking_s),
                interruptions=row.interruptions,
                interruption_attempts=row.interruption_attempts,
                successful_interruption_rate=(
                    row.interruptions / row.interruption_attempts
                    if row.interruption_attempts > 0
                    else 0.0
                ),
                backchannels=row.backchannels,
                appearances_speaking=row.appearances_speaking,
                appearances_visible=row.appearances_visible,
                cleared=row.cleared,
                clearance_missing=list(row.clearance_missing),
                clusters_total=row.clusters_total,
                clusters_cleared=row.clusters_cleared,
                audit=row.audit,
            )
        )
    result.sort(key=lambda r: (-r.speaking_s, r.person_name, str(r.person_id)))
    return result


def _rollup_coverage(intermediates: list[_EpisodeIntermediate]) -> CoverageStats:
    covs = [d.coverage for d in intermediates]
    seg_total = sum(c.segments_total for c in covs)
    seg_attributed = sum(c.segments_attributed for c in covs)
    seg_duration = sum(c.segment_duration_s for c in covs)
    seg_duration_attr = sum(c.segment_duration_attributed_s for c in covs)
    turns_total = sum(c.turns_total for c in covs)
    turns_attributed = sum(c.turns_attributed for c in covs)
    speech = sum(d.speech_s for d in intermediates)
    covered = sum(d.asd_covered_speaking_s for d in intermediates)
    conf_count = sum(d.confidence_count for d in intermediates)
    conf_sum = sum(d.confidence_sum for d in intermediates)
    return CoverageStats(
        segments_total=seg_total,
        segments_attributed=seg_attributed,
        segments_attributed_pct=_pct(float(seg_attributed), float(seg_total)),
        segment_duration_s=seg_duration,
        segment_duration_attributed_s=seg_duration_attr,
        segment_duration_attributed_pct=_pct(seg_duration_attr, seg_duration),
        turns_total=turns_total,
        turns_attributed=turns_attributed,
        turns_attributed_pct=_pct(float(turns_attributed), float(turns_total)),
        unattributed_s=sum(c.unattributed_s for c in covs),
        unattributed_segment_s=sum(c.unattributed_segment_s for c in covs),
        asd_available=any(c.asd_available for c in covs),
        asd_scored_share_pct=_pct(covered, speech),
        asd_chunked_entries=sum(c.asd_chunked_entries for c in covs),
        asd_legacy_entries=sum(c.asd_legacy_entries for c in covs),
        asd_frame_s=sum(c.asd_frame_s for c in covs),
        unassigned_face_clusters=sum(c.unassigned_face_clusters for c in covs),
        transcript_available=any(c.transcript_available for c in covs),
        mean_speaker_confidence=(conf_sum / conf_count if conf_count else None),
    )
