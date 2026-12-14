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

import bisect
import json
import logging
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, cast
from uuid import UUID

from app.config import settings
from app.core.exceptions import InvalidOperationError, NotFoundError
from app.models.episode import Episode
from app.models.show import Show
from app.repositories.episode import EpisodeRepository, SourceRepository
from app.repositories.person import PersonRepository
from app.repositories.season import SeasonRepository
from app.repositories.track import (
    EpisodeSpeakerAuditRepository,
    FaceIdentityMatchRepository,
    FaceTrackRepository,
    SpeakerTurnRepository,
)
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import BaseService
from app.services.matches import MatchService, missing_evidence
from app.services.paths import analysis_key, resolve_workspace_prefix
from app.services.speaker_evidence import merge_intervals
from app.services.tracks import ASD_FPS, TrackService, _get_store_bytes
from app.storage import datasets_store
from app.storage.base import ObjectStore

logger = logging.getLogger("dossier.stats")

# HEAD-keyed ASD coverage cache: (object key, etag-or-size:mtime token)
# -> parsed (available, chunked, legacy, intervals). Cleared wholesale
# at the bound; failures are never cached so a retry re-HEADs.
_ASD_COVERAGE_CACHE: dict[
    tuple[str, str], tuple[bool, int, int, tuple[tuple[float, float], ...]]
] = {}
_ASD_COVERAGE_CACHE_MAX = 128

# Same-speaker fragments separated by at most this gap are one utterance
# for event counting (the Task 4 voice-window join precedent). Speaking
# seconds still use the raw resolved-turn union.
SEGMENT_JOIN_GAP_S = 0.3
# Intersections shorter than this are turn-transition micro-overlaps, not
# talk-over events.
MIN_OVERLAP_EVENT_S = 0.3
# Interruption: the interrupted speaker must stop within this long after
# the interrupter's onset, and the interrupter must continue at least
# INTERRUPT_MIN_CONTINUE_S past the interrupted speaker's end.
INTERRUPT_GRACE_S = 1.0
INTERRUPT_MIN_CONTINUE_S = 1.0
# Backchannels are short overlapping turns under this duration.
BACKCHANNEL_MAX_S = 1.0

Interval = tuple[float, float]


# ---------------------------------------------------------------------------
# Result shapes (field names mirror app/api/schemas/stats.py)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AuditStats:
    expected_speech_s: float
    detected_speech_s: float
    detected: bool
    reason: str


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
class CoverageStats:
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
# Pure interval rules
# ---------------------------------------------------------------------------


def union_seconds(intervals: list[Interval]) -> float:
    """Total seconds covered by the union of intervals."""

    return sum(end - start for start, end in merge_intervals(intervals))


def clip_intervals(intervals: list[Interval], lo: float, hi: float) -> list[Interval]:
    """Intervals clipped to [lo, hi], dropping empty results."""

    clipped: list[Interval] = []
    for start, end in intervals:
        s = max(lo, float(start))
        e = min(hi, float(end))
        if e > s:
            clipped.append((s, e))
        elif e == s and end > start:
            # A boundary-touching interval keeps no duration; skip it.
            continue
    return clipped


def join_segments(intervals: list[Interval], gap_s: float) -> list[Interval]:
    """Merge intervals separated by at most gap_s (utterance segments)."""

    clean = sorted(
        (float(s), float(e))
        for s, e in intervals
        if math.isfinite(float(s)) and math.isfinite(float(e)) and float(e) > float(s)
    )
    merged: list[Interval] = []
    for start, end in clean:
        if merged and start <= merged[-1][1] + gap_s:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def intersection_intervals(
    left: list[Interval], right: list[Interval]
) -> list[Interval]:
    """Merged intersections of two sorted disjoint interval lists."""

    result: list[Interval] = []
    i = 0
    j = 0
    while i < len(left) and j < len(right):
        start = max(left[i][0], right[j][0])
        end = min(left[i][1], right[j][1])
        if end > start:
            if result and start <= result[-1][1]:
                result[-1] = (result[-1][0], max(result[-1][1], end))
            else:
                result.append((start, end))
        if left[i][1] <= right[j][1]:
            i += 1
        else:
            j += 1
    return result


def intersection_seconds(left: list[Interval], right: list[Interval]) -> float:
    """Seconds covered by both interval lists (each already union-merged)."""

    return sum(
        end - start
        for start, end in intersection_intervals(
            merge_intervals(left), merge_intervals(right)
        )
    )


def overlapped_seconds(unions_by_person: dict[UUID, list[Interval]]) -> float:
    """Seconds at least two people's raw speaking unions overlap.

    Raw unions only: gap-joined segments would fill same-speaker gaps
    (<= SEGMENT_JOIN_GAP_S) and manufacture overlap seconds across a
    gap where nobody was speaking. A stretch of >=2-way activity
    counts only when it lasts at least MIN_OVERLAP_EVENT_S, matching
    the pairwise-seconds rule below, so sub-0.3 s brushes never enter
    the headline either.
    """

    events: list[tuple[float, int]] = []
    for union in unions_by_person.values():
        for start, end in union:
            events.append((start, 1))
            events.append((end, -1))
    if not events:
        return 0.0
    events.sort()
    stretches: list[Interval] = []
    active = 0
    previous: float | None = None
    index = 0
    while index < len(events):
        moment = events[index][0]
        if previous is not None and moment > previous and active >= 2:
            if stretches and stretches[-1][1] == previous:
                stretches[-1] = (stretches[-1][0], moment)
            else:
                stretches.append((previous, moment))
        # Apply every event at this moment (ends sort before starts).
        while index < len(events) and events[index][0] == moment:
            active += events[index][1]
            index += 1
        previous = moment
    return sum(
        end - start
        for start, end in stretches
        if end - start >= MIN_OVERLAP_EVENT_S
    )


def pairwise_overlap(
    unions_by_person: dict[UUID, list[Interval]],
    segments_by_person: dict[UUID, list[Interval]],
) -> dict[tuple[UUID, UUID], tuple[float, int]]:
    """Ordered-pair (seconds, directional onset events) per pair.

    Seconds come from the raw speaking unions: intersection intervals
    of the two unions (at or above MIN_OVERLAP_EVENT_S) summed, and
    symmetric across directions. Gap-joined segments never contribute
    seconds. Events come from the gap-joined segments: an onset event
    counts for (A over B) when an A segment starts at a counted
    joined-segment intersection start (A joined, or both started
    together).
    """

    result: dict[tuple[UUID, UUID], tuple[float, int]] = {}
    ids = list(segments_by_person)
    for pos, first in enumerate(ids):
        first_starts = {start for start, _end in segments_by_person[first]}
        for second in ids[pos + 1 :]:
            second_starts = {start for start, _end in segments_by_person[second]}
            raw_counted = [
                (s, e)
                for s, e in intersection_intervals(
                    unions_by_person.get(first, []),
                    unions_by_person.get(second, []),
                )
                if e - s >= MIN_OVERLAP_EVENT_S
            ]
            seconds = sum(e - s for s, e in raw_counted)
            counted = [
                (s, e)
                for s, e in intersection_intervals(
                    segments_by_person[first], segments_by_person[second]
                )
                if e - s >= MIN_OVERLAP_EVENT_S
            ]
            first_events = sum(1 for s, _e in counted if s in first_starts)
            second_events = sum(1 for s, _e in counted if s in second_starts)
            result[(first, second)] = (seconds, first_events)
            result[(second, first)] = (seconds, second_events)
    return result


def _covering(
    segments: list[Interval], starts: list[float], moment: float
) -> Interval | None:
    """The segment covering moment (start <= moment < end), if any."""

    index = bisect.bisect_right(starts, moment) - 1
    if index < 0:
        return None
    segment = segments[index]
    return segment if segment[1] > moment else None


def interruption_counts(
    segments_by_person: dict[UUID, list[Interval]],
) -> dict[UUID, tuple[int, int]]:
    """Per interrupter (B): (attempts, successful) onset counts.

    An attempt is a B segment onset while A's segment is active (per
    (B segment, A person) pair; one onset against four active bleed
    segments counts four attempts, so attempts are an upper bound,
    not a conversation count). It succeeds only when all of: the
    actual overlap between B's onset and A's active stretch lasts at
    least MIN_OVERLAP_EVENT_S (A does not stop within 0.3 s of the
    onset), A stops within INTERRUPT_GRACE_S of the onset, and B
    continues at least INTERRUPT_MIN_CONTINUE_S past A's end.
    """

    starts = {
        pid: [start for start, _end in segs]
        for pid, segs in segments_by_person.items()
    }
    counts: dict[UUID, tuple[int, int]] = {
        pid: (0, 0) for pid in segments_by_person
    }
    for interrupter, own in segments_by_person.items():
        attempts = 0
        successes = 0
        for b_start, b_end in own:
            for other, other_segs in segments_by_person.items():
                if other == interrupter:
                    continue
                covering = _covering(other_segs, starts[other], b_start)
                if covering is None:
                    continue
                attempts += 1
                a_end = covering[1]
                if (
                    a_end - b_start >= MIN_OVERLAP_EVENT_S
                    and a_end - b_start <= INTERRUPT_GRACE_S
                    and b_end - a_end >= INTERRUPT_MIN_CONTINUE_S
                ):
                    successes += 1
        counts[interrupter] = (attempts, successes)
    return counts


def backchannel_counts(
    segments_by_person: dict[UUID, list[Interval]],
) -> dict[UUID, int]:
    """Per person: short segments inside another person's ongoing segment.

    A segment counts when it is shorter than BACKCHANNEL_MAX_S and some
    other person's segment is active at its start and still active at
    its end (the other speaker keeps the floor throughout).
    """

    starts = {
        pid: [start for start, _end in segs]
        for pid, segs in segments_by_person.items()
    }
    counts: dict[UUID, int] = {pid: 0 for pid in segments_by_person}
    for pid, own in segments_by_person.items():
        total = 0
        for start, end in own:
            if end - start >= BACKCHANNEL_MAX_S:
                continue
            for other, other_segs in segments_by_person.items():
                if other == pid:
                    continue
                covering = _covering(other_segs, starts[other], start)
                if covering is not None and covering[1] > end:
                    total += 1
                    break
        counts[pid] = total
    return counts


def response_latencies(
    sequence: list[tuple[float, float, UUID]],
) -> list[float]:
    """Gaps between consecutive different-person segments (floor changes).

    ``sequence`` is (start, end, person_id) in start order. Only
    non-negative gaps count; overlapping onsets are talk-over, not a
    response.
    """

    gaps: list[float] = []
    for (_prev_start, prev_end, prev_pid), (next_start, _next_end, next_pid) in zip(
        sequence, sequence[1:], strict=False
    ):
        if next_pid == prev_pid:
            continue
        gap = next_start - prev_end
        if gap >= 0:
            gaps.append(gap)
    return gaps


def longest_pause(merged_union: list[Interval]) -> float:
    """Largest internal gap of a merged speech union (0 when none)."""

    longest = 0.0
    for (_s1, end1), (start2, _e2) in zip(
        merged_union, merged_union[1:], strict=False
    ):
        longest = max(longest, start2 - end1)
    return longest


def _median(values: list[float]) -> float:
    return float(statistics.median(values)) if values else 0.0


def _mean(values: list[float]) -> float:
    return float(statistics.fmean(values)) if values else 0.0


def _pct(part: float, whole: float) -> float:
    return (100.0 * part / whole) if whole > 0 else 0.0


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


@dataclass
class _PersonIntermediate:
    person_id: UUID
    person_name: str
    speaking_union: list[Interval] = field(default_factory=list)
    speaking_s: float = 0.0
    turn_durations: list[float] = field(default_factory=list)
    words: int = 0
    segment_s: float = 0.0
    screen_union: list[Interval] = field(default_factory=list)
    screen_s: float = 0.0
    speaking_visible_s: float = 0.0
    interruptions: int = 0
    interruption_attempts: int = 0
    backchannels: int = 0
    appearances_speaking: int = 0
    appearances_visible: int = 0
    cleared: bool | None = None
    clearance_missing: list[str] = field(default_factory=list)
    clusters_total: int = 0
    clusters_cleared: int = 0
    audit: AuditStats | None = None


@dataclass
class _EpisodeIntermediate:
    episode_id: UUID
    show_id: UUID
    season_id: UUID | None
    runtime_s: float
    persons: dict[UUID, _PersonIntermediate]
    cast_size: int
    total_speaking_s: float
    speech_s: float
    overlapped_s: float
    silence_s: float
    longest_pause_s: float
    pairwise: dict[tuple[UUID, UUID], tuple[float, int]]
    latencies: list[float]
    coverage: CoverageStats
    asd_covered_speaking_s: float
    confidence_sum: float
    confidence_count: int
    audit_flagged: bool


class StatsService(BaseService):
    """Materialised-data statistics for episodes, seasons and shows."""

    def __init__(self, uow: UnitOfWork, *, store: ObjectStore | None = None) -> None:
        super().__init__(uow)
        self._store = datasets_store(settings, injected=store)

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
            silence_ratio=(data.silence_s / data.runtime_s)
            if data.runtime_s > 0
            else 0.0,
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
        season = await self._uow.repo(SeasonRepository).require_for_show(
            show_id, season_id
        )
        episodes = await self._uow.repo(EpisodeRepository).list_all_for_rollup(
            show_id, season_id
        )
        return await self._rollup(episodes, "season", show_id, season.id)

    async def show_stats(self, show_id: UUID) -> RollupStats:
        await self._uow.repository(Show).require(show_id)
        episodes = await self._uow.repo(EpisodeRepository).list_all_for_rollup(
            show_id
        )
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
                    row = _PersonIntermediate(
                        person_id=pid, person_name=person.person_name
                    )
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
        pairwise: dict[tuple[UUID, UUID], tuple[float, int]] = defaultdict(
            lambda: (0.0, 0)
        )
        for data in intermediates:
            for pair, (seconds, events) in data.pairwise.items():
                prev_s, prev_e = pairwise[pair]
                pairwise[pair] = (prev_s + seconds, prev_e + events)
        names = {pid: row.person_name for pid, row in pooled.items()}
        coverage = _rollup_coverage(intermediates)
        pseudo = _TotalsView(
            runtime_s=runtime, total_speaking_s=total_speaking
        )
        cast_sizes = [d.cast_size for d in intermediates]
        return RollupStats(
            scope=scope,
            show_id=show_id,
            season_id=season_id,
            episode_count=len(intermediates),
            runtime_s=runtime,
            cast_sizes=cast_sizes,
            cast_size_mean=(
                statistics.fmean(cast_sizes) if cast_sizes else 0.0
            ),
            total_speaking_s=total_speaking,
            speech_s=speech,
            overlapped_s=overlapped,
            overlapped_pct_runtime=_pct(overlapped, runtime),
            silence_s=silence,
            silence_ratio=(silence / runtime) if runtime > 0 else 0.0,
            pairwise=_pair_rows(dict(pairwise), names),
            median_response_latency_s=(
                float(statistics.median(latencies)) if latencies else None
            ),
            response_latency_count=len(latencies),
            longest_pause_s=max(
                (d.longest_pause_s for d in intermediates), default=0.0
            ),
            audit_flag_episodes=sum(
                1 for d in intermediates if d.audit_flagged
            ),
            persons=_person_rows(list(pooled.values()), pseudo),
            coverage=coverage,
        )

    async def _episode_intermediate(self, episode: Episode) -> _EpisodeIntermediate:
        turns = await self._uow.repo(SpeakerTurnRepository).list_for_episode(
            episode.id
        )
        people = await self._uow.repo(PersonRepository).list_by_show(
            episode.show_id
        )
        names: dict[UUID, str] = {person.id: str(person.name) for person in people}

        raw_runtime = float(cast(Any, episode.duration_s)) if episode.duration_s else 0.0
        last_end = max(
            (float(cast(Any, t.end_s)) for t in turns), default=0.0
        )
        runtime = raw_runtime if raw_runtime > 0 else last_end

        def clipped(intervals: list[Interval]) -> list[Interval]:
            if runtime > 0:
                return clip_intervals(intervals, 0.0, runtime)
            return [(float(s), float(e)) for s, e in intervals if e > s]

        per_person_raw: dict[UUID, list[Interval]] = defaultdict(list)
        durations: dict[UUID, list[float]] = defaultdict(list)
        all_intervals: list[Interval] = []
        unattributed_intervals: list[Interval] = []
        for turn in turns:
            start = float(cast(Any, turn.start_s))
            end = float(cast(Any, turn.end_s))
            if end < start:
                continue
            all_intervals.append((start, end))
            pid = turn.resolved_person_id
            if pid is None:
                unattributed_intervals.append((start, end))
            else:
                per_person_raw[pid].append((start, end))
                durations[pid].append(max(0.0, end - start))

        persons: dict[UUID, _PersonIntermediate] = {}

        def person_row(pid: UUID) -> _PersonIntermediate:
            row = persons.get(pid)
            if row is None:
                row = _PersonIntermediate(
                    person_id=pid, person_name=names.get(pid, "Unknown")
                )
                persons[pid] = row
            return row

        speaking_unions: dict[UUID, list[Interval]] = {}
        segments_by_person: dict[UUID, list[Interval]] = {}
        for pid, intervals in per_person_raw.items():
            row = person_row(pid)
            union = merge_intervals(clipped(intervals))
            speaking_unions[pid] = union
            row.speaking_union = union
            row.speaking_s = sum(e - s for s, e in union)
            row.turn_durations = durations.get(pid, [])
            row.appearances_speaking = 1 if row.speaking_s > 0 else 0
            segments_by_person[pid] = join_segments(
                clipped(intervals), SEGMENT_JOIN_GAP_S
            )

        speech_union = merge_intervals(clipped(all_intervals))
        speech_s = sum(e - s for s, e in speech_union)
        silence_s = max(0.0, runtime - speech_s) if runtime > 0 else 0.0

        # Transcript: reuse the enriched read (Task 5 segment rule).
        segments_raw, transcript_available = await self._transcript_segments(
            episode.id
        )
        seg_total = len(segments_raw)
        seg_attributed = 0
        seg_duration = 0.0
        seg_duration_attributed = 0.0
        confidence_sum = 0.0
        confidence_count = 0
        attributed_sequence: list[tuple[float, float, UUID]] = []
        for seg in segments_raw:
            if not isinstance(seg, dict):
                continue
            try:
                s_start = float(seg.get("start_s", 0.0))
                s_end = float(seg.get("end_s", 0.0))
            except (TypeError, ValueError):
                continue
            duration = max(0.0, s_end - s_start)
            seg_duration += duration
            raw_pid = seg.get("person_id")
            if not raw_pid:
                continue
            try:
                pid = UUID(str(raw_pid))
            except ValueError:
                continue
            seg_attributed += 1
            seg_duration_attributed += duration
            row = person_row(pid)
            if pid not in names and seg.get("person_name"):
                names[pid] = str(seg["person_name"])
                row.person_name = names[pid]
            row.words += len(str(seg.get("text") or "").split())
            row.segment_s += duration
            attributed_sequence.append((s_start, s_end, pid))
            confidence = seg.get("speaker_confidence")
            if isinstance(confidence, (int, float)) and not isinstance(
                confidence, bool
            ):
                confidence_sum += float(confidence)
                confidence_count += 1
        attributed_sequence.sort()
        latencies = response_latencies(attributed_sequence)

        # Screen: union of confirmed-assigned, non-excluded face tracks.
        tracks = await self._uow.repo(FaceTrackRepository).list_for_episode(
            episode.id
        )
        assignments = await self._uow.repo(
            FaceIdentityMatchRepository
        ).list_for_episode(episode.id)
        track_by_id = {track.id: track for track in tracks}
        screen_intervals: dict[UUID, list[Interval]] = defaultdict(list)
        for assignment in assignments:
            if not assignment.confirmed or assignment.person_id is None:
                continue
            track = track_by_id.get(assignment.face_track_id)
            if track is None or track.excluded:
                continue
            screen_intervals[assignment.person_id].append(
                (float(cast(Any, track.start_s)), float(cast(Any, track.end_s)))
            )
        for pid, intervals in screen_intervals.items():
            row = person_row(pid)
            row.screen_union = merge_intervals(clipped(intervals))
            row.screen_s = sum(e - s for s, e in row.screen_union)
            row.appearances_visible = 1 if row.screen_s > 0 else 0

        for _pid, row in persons.items():
            row.speaking_visible_s = intersection_seconds(
                row.speaking_union, row.screen_union
            )

        # Conversation events on gap-joined segments.
        pair_data = pairwise_overlap(speaking_unions, segments_by_person)
        interruptions = interruption_counts(segments_by_person)
        backchannels = backchannel_counts(segments_by_person)
        for pid, row in persons.items():
            attempts, successes = interruptions.get(pid, (0, 0))
            row.interruption_attempts = attempts
            row.interruptions = successes
            row.backchannels = backchannels.get(pid, 0)

        # Audit flags (Task 4 rows, joined verbatim).
        audit_rows = await self._uow.repo(
            EpisodeSpeakerAuditRepository
        ).list_for_episode_detailed(episode.id)
        audit_flagged = False
        for audit_row, _name in audit_rows:
            row = person_row(audit_row.person_id)
            row.audit = AuditStats(
                expected_speech_s=float(cast(Any, audit_row.expected_speech_s)),
                detected_speech_s=float(cast(Any, audit_row.detected_speech_s)),
                detected=bool(audit_row.detected),
                reason=str(audit_row.reason),
            )
            if str(audit_row.reason) != "ok":
                audit_flagged = True

        # Clearance per person reuses identity-review logic.
        match_service = MatchService(self._uow, store=self._store)
        overview = await match_service.overview(episode.id)
        canonical_missing = [
            "no match",
            "unconfirmed",
            "no person",
            "no face",
            "no voiceprint",
        ]
        grouped: dict[UUID, list[Any]] = defaultdict(list)
        for cluster_row in overview:
            if cluster_row.person_id is not None:
                grouped[cluster_row.person_id].append(cluster_row)
        for pid, rows_for_person in grouped.items():
            row = person_row(pid)
            row.clusters_total = len(rows_for_person)
            cleared_count = 0
            missing_seen: set[str] = set()
            for entry in rows_for_person:
                missing = missing_evidence(entry)
                if not missing:
                    cleared_count += 1
                missing_seen.update(missing)
            row.clusters_cleared = cleared_count
            row.cleared = (
                cleared_count == row.clusters_total and row.clusters_total > 0
            )
            row.clearance_missing = [
                item for item in canonical_missing if item in missing_seen
            ]
        for _pid, row in persons.items():
            if row.clusters_total == 0:
                # Speaking/visible/audited person with no matched speaker
                # cluster: not cleared, and the reason is the review
                # vocabulary for a missing match row.
                row.cleared = False
                row.clearance_missing = ["no match"] if (
                    row.speaking_s > 0 or row.screen_s > 0 or row.audit is not None
                ) else row.clearance_missing

        face_overview = await match_service.face_clusters(episode.id)
        unassigned_clusters = sum(
            1 for cluster in face_overview.clusters if cluster.person_id is None
        )

        asd_available, chunked, legacy, frame_intervals = await self._asd_coverage(
            episode
        )
        frame_union = merge_intervals(clipped(frame_intervals))
        asd_frame_s = sum(e - s for s, e in frame_union)
        asd_covered = (
            intersection_seconds(speech_union, frame_union) if frame_union else 0.0
        )

        turns_attributed = sum(1 for t in turns if t.resolved_person_id is not None)
        coverage = CoverageStats(
            segments_total=seg_total,
            segments_attributed=seg_attributed,
            segments_attributed_pct=_pct(float(seg_attributed), float(seg_total)),
            segment_duration_s=seg_duration,
            segment_duration_attributed_s=seg_duration_attributed,
            segment_duration_attributed_pct=_pct(
                seg_duration_attributed, seg_duration
            ),
            turns_total=len(turns),
            turns_attributed=turns_attributed,
            turns_attributed_pct=_pct(
                float(turns_attributed), float(len(turns))
            ),
            unattributed_s=union_seconds(clipped(unattributed_intervals)),
            unattributed_segment_s=max(
                0.0, seg_duration - seg_duration_attributed
            ),
            asd_available=asd_available,
            asd_scored_share_pct=_pct(asd_covered, speech_s),
            asd_chunked_entries=chunked,
            asd_legacy_entries=legacy,
            asd_frame_s=asd_frame_s,
            unassigned_face_clusters=unassigned_clusters,
            transcript_available=transcript_available,
            mean_speaker_confidence=(
                confidence_sum / confidence_count if confidence_count else None
            ),
        )
        total_speaking = sum(row.speaking_s for row in persons.values())
        return _EpisodeIntermediate(
            episode_id=episode.id,
            show_id=episode.show_id,
            season_id=episode.season_id,
            runtime_s=runtime,
            persons=persons,
            cast_size=sum(1 for row in persons.values() if row.speaking_s > 0),
            total_speaking_s=total_speaking,
            speech_s=speech_s,
            overlapped_s=overlapped_seconds(speaking_unions),
            silence_s=silence_s,
            longest_pause_s=longest_pause(speech_union),
            pairwise=pair_data,
            latencies=latencies,
            coverage=coverage,
            asd_covered_speaking_s=asd_covered,
            confidence_sum=confidence_sum,
            confidence_count=confidence_count,
            audit_flagged=audit_flagged,
        )

    async def _transcript_segments(
        self, episode_id: UUID
    ) -> tuple[list[Any], bool]:
        try:
            payload = await TrackService(
                self._uow, store=self._store
            ).get_transcript(episode_id)
        except (NotFoundError, InvalidOperationError):
            return [], False
        segments = payload.get("segments")
        if not isinstance(segments, list):
            return [], True
        return list(segments), True

    async def _asd_coverage(
        self, episode: Episode
    ) -> tuple[bool, int, int, list[Interval]]:
        """Chunked-entry frame intervals from analysis/asd.json (best effort).

        Entries carrying a numeric start_s are chunked scoring output;
        entries without one are legacy unknown-time output and never
        contribute frame time. Any read or parse failure reports the
        artifact unavailable with zero counts instead of failing stats.
        """

        try:
            sources = await self._uow.repo(SourceRepository).list_for_episode(
                episode.id
            )
            prefix = await resolve_workspace_prefix(self._store, episode, sources)
            key = analysis_key(prefix, "asd.json")
            head = await self._store.head(key)
            if head is None:
                logger.warning("stats: asd.json unavailable for episode %s", episode.id)
                return False, 0, 0, []
            token = head.etag or f"{head.size_bytes}:{head.last_modified}"
            cached = _ASD_COVERAGE_CACHE.get((key, token))
            if cached is not None:
                available, chunked_c, legacy_c, cached_intervals = cached
                return available, chunked_c, legacy_c, list(cached_intervals)
            raw = await _get_store_bytes(self._store, key)
            payload = json.loads(raw.decode("utf-8"))
        except Exception:
            logger.warning("stats: asd.json unavailable for episode %s", episode.id)
            return False, 0, 0, []
        entries = payload.get("tracks") if isinstance(payload, dict) else None
        if not isinstance(entries, list):
            return False, 0, 0, []
        chunked = 0
        legacy = 0
        intervals: list[Interval] = []
        for entry in entries:
            if not isinstance(entry, dict):
                legacy += 1
                continue
            start_raw = entry.get("start_s")
            if (
                isinstance(start_raw, bool)
                or not isinstance(start_raw, (int, float))
                or not math.isfinite(float(start_raw))
            ):
                legacy += 1
                continue
            chunked += 1
            frames = entry.get("frame_scores")
            count = len(frames) if isinstance(frames, list) else 0
            if count:
                start = float(start_raw)
                intervals.append((start, start + count / ASD_FPS))
        if len(_ASD_COVERAGE_CACHE) >= _ASD_COVERAGE_CACHE_MAX:
            _ASD_COVERAGE_CACHE.clear()
        _ASD_COVERAGE_CACHE[(key, token)] = (True, chunked, legacy, tuple(intervals))
        return True, chunked, legacy, list(intervals)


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
                words_per_minute=(
                    row.words / (row.segment_s / 60.0) if row.segment_s > 0 else 0.0
                ),
                segment_s=row.segment_s,
                longest_monologue_s=(
                    max(row.turn_durations) if row.turn_durations else 0.0
                ),
                screen_s=row.screen_s,
                screen_pct_runtime=_pct(row.screen_s, runtime),
                speaking_visible_s=row.speaking_visible_s,
                speaking_visible_share_pct=_pct(
                    row.speaking_visible_s, row.speaking_s
                ),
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