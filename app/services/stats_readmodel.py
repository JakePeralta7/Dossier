"""Read model behind StatsService: per-episode intermediates.

Extracted from StatsService: the per-episode intermediate build, the
transcript-segment read and the ASD-coverage read (with its HEAD-keyed
cache as an injected object instead of a module global). All reads are
repository listings plus object-store reads; nothing here writes. The
StatsService facade keeps the public episode/season/show shapes and the
rollup rendering, delegating the intermediate build below.
"""

from __future__ import annotations

import json
import logging
import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, cast
from uuid import UUID

from app.core.exceptions import InvalidOperationError, NotFoundError
from app.models.episode import Episode
from app.repositories.episode import SourceRepository
from app.repositories.person import PersonRepository
from app.repositories.track import (
    EpisodeSpeakerAuditRepository,
    FaceIdentityMatchRepository,
    FaceTrackRepository,
    SpeakerTurnRepository,
)
from app.repositories.unit_of_work import UnitOfWork
from app.services.match_reads import missing_evidence
from app.services.matches import MatchService
from app.services.paths import analysis_key, resolve_workspace_prefix
from app.services.speaker_evidence import merge_intervals
from app.services.stats_intervals import (
    SEGMENT_JOIN_GAP_S,
    Interval,
    _pct,
    backchannel_counts,
    clip_intervals,
    interruption_counts,
    intersection_seconds,
    join_segments,
    longest_pause,
    overlapped_seconds,
    pairwise_overlap,
    response_latencies,
    union_seconds,
)
from app.services.track_refs import ASD_FPS, _get_store_bytes
from app.services.tracks import TrackService
from app.storage.base import ObjectStore

logger = logging.getLogger("dossier.stats")

AsdCoverageEntry = tuple[bool, int, int, tuple[tuple[float, float], ...]]


class AsdCoverageCache:
    """HEAD-keyed ASD-coverage cache (injected into the read model).

    Keyed by (object key, etag-or-size:mtime token); cleared wholesale at
    the entry bound, exactly as the former module-global cache behaved.
    Failures are never stored, so a retry re-HEADs. ``entries`` is the
    backing dict itself, exposed so the stats facade can keep its
    historical ``_ASD_COVERAGE_CACHE`` alias pointing at the same dict
    (in-place clears keep the alias valid).
    """

    def __init__(self, max_entries: int = 128) -> None:
        self._max_entries = max_entries
        self.entries: dict[tuple[str, str], AsdCoverageEntry] = {}

    def get(self, key: str, token: str) -> AsdCoverageEntry | None:
        return self.entries.get((key, token))

    def put(self, key: str, token: str, value: AsdCoverageEntry) -> None:
        if len(self.entries) >= self._max_entries:
            self.entries.clear()
        self.entries[(key, token)] = value

    def clear(self) -> None:
        self.entries.clear()


@dataclass(frozen=True, slots=True)
class AuditStats:
    expected_speech_s: float
    detected_speech_s: float
    detected: bool
    reason: str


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


class StatsReadModel:
    """Per-episode intermediate build behind StatsService."""

    def __init__(
        self, uow: UnitOfWork, *, store: ObjectStore, asd_coverage_cache: AsdCoverageCache
    ) -> None:
        self._uow = uow
        self._store = store
        self._asd_cache = asd_coverage_cache

    async def _episode_intermediate(self, episode: Episode) -> _EpisodeIntermediate:
        turns = await self._uow.repo(SpeakerTurnRepository).list_for_episode(episode.id)
        people = await self._uow.repo(PersonRepository).list_by_show(episode.show_id)
        names: dict[UUID, str] = {person.id: str(person.name) for person in people}

        raw_runtime = float(cast(Any, episode.duration_s)) if episode.duration_s else 0.0
        last_end = max((float(cast(Any, t.end_s)) for t in turns), default=0.0)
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
                row = _PersonIntermediate(person_id=pid, person_name=names.get(pid, "Unknown"))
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
            segments_by_person[pid] = join_segments(clipped(intervals), SEGMENT_JOIN_GAP_S)

        speech_union = merge_intervals(clipped(all_intervals))
        speech_s = sum(e - s for s, e in speech_union)
        silence_s = max(0.0, runtime - speech_s) if runtime > 0 else 0.0

        # Transcript: reuse the enriched read (Task 5 segment rule).
        segments_raw, transcript_available = await self._transcript_segments(episode.id)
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
            except TypeError, ValueError:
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
            if isinstance(confidence, (int, float)) and not isinstance(confidence, bool):
                confidence_sum += float(confidence)
                confidence_count += 1
        attributed_sequence.sort()
        latencies = response_latencies(attributed_sequence)

        # Screen: union of confirmed-assigned, non-excluded face tracks.
        tracks = await self._uow.repo(FaceTrackRepository).list_for_episode(episode.id)
        assignments = await self._uow.repo(FaceIdentityMatchRepository).list_for_episode(episode.id)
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
            row.speaking_visible_s = intersection_seconds(row.speaking_union, row.screen_union)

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
        audit_rows = await self._uow.repo(EpisodeSpeakerAuditRepository).list_for_episode_detailed(
            episode.id
        )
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
            row.cleared = cleared_count == row.clusters_total and row.clusters_total > 0
            row.clearance_missing = [item for item in canonical_missing if item in missing_seen]
        for _pid, row in persons.items():
            if row.clusters_total == 0:
                # Speaking/visible/audited person with no matched speaker
                # cluster: not cleared, and the reason is the review
                # vocabulary for a missing match row.
                row.cleared = False
                row.clearance_missing = (
                    ["no match"]
                    if (row.speaking_s > 0 or row.screen_s > 0 or row.audit is not None)
                    else row.clearance_missing
                )

        face_overview = await match_service.face_clusters(episode.id)
        unassigned_clusters = sum(
            1 for cluster in face_overview.clusters if cluster.person_id is None
        )

        asd_available, chunked, legacy, frame_intervals = await self._asd_coverage(episode)
        frame_union = merge_intervals(clipped(frame_intervals))
        asd_frame_s = sum(e - s for s, e in frame_union)
        asd_covered = intersection_seconds(speech_union, frame_union) if frame_union else 0.0

        turns_attributed = sum(1 for t in turns if t.resolved_person_id is not None)
        coverage = CoverageStats(
            segments_total=seg_total,
            segments_attributed=seg_attributed,
            segments_attributed_pct=_pct(float(seg_attributed), float(seg_total)),
            segment_duration_s=seg_duration,
            segment_duration_attributed_s=seg_duration_attributed,
            segment_duration_attributed_pct=_pct(seg_duration_attributed, seg_duration),
            turns_total=len(turns),
            turns_attributed=turns_attributed,
            turns_attributed_pct=_pct(float(turns_attributed), float(len(turns))),
            unattributed_s=union_seconds(clipped(unattributed_intervals)),
            unattributed_segment_s=max(0.0, seg_duration - seg_duration_attributed),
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

    async def _transcript_segments(self, episode_id: UUID) -> tuple[list[Any], bool]:
        try:
            payload = await TrackService(self._uow, store=self._store).get_transcript(episode_id)
        except NotFoundError, InvalidOperationError:
            return [], False
        segments = payload.get("segments")
        if not isinstance(segments, list):
            return [], True
        return list(segments), True

    async def _asd_coverage(self, episode: Episode) -> tuple[bool, int, int, list[Interval]]:
        """Chunked-entry frame intervals from analysis/asd.json (best effort).

        Entries carrying a numeric start_s are chunked scoring output;
        entries without one are legacy unknown-time output and never
        contribute frame time. Any read or parse failure reports the
        artifact unavailable with zero counts instead of failing stats.
        """

        try:
            sources = await self._uow.repo(SourceRepository).list_for_episode(episode.id)
            prefix = await resolve_workspace_prefix(self._store, episode, sources)
            key = analysis_key(prefix, "asd.json")
            head = await self._store.head(key)
            if head is None:
                logger.warning("stats: asd.json unavailable for episode %s", episode.id)
                return False, 0, 0, []
            token = head.etag or f"{head.size_bytes}:{head.last_modified}"
            cached = self._asd_cache.get(key, token)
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
        self._asd_cache.put(key, token, (True, chunked, legacy, tuple(intervals)))
        return True, chunked, legacy, list(intervals)
