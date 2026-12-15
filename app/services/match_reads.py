"""Read-only matching queries: overview, clearance and face clusters.

Extracted from MatchService. The overview/clearance reads and the
face-clustering loader (which only lists rows and recomputes the grouping)
live here; every write path stays in app.services.matches, and its facade
delegates these reads with identical signatures. The grouping loader is
moved verbatim: it still carries the live ORM rows in ``track_rows`` /
``assignments`` because the write callers in the facade mutate and flush
those rows inside their transaction — no transaction or inference boundary
is crossed between load and use on either side.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, cast
from uuid import UUID

from app.config import settings
from app.core.exceptions import ConflictError
from app.models.episode import Episode
from app.models.face_identity_match import FaceIdentityMatch
from app.models.face_track import FaceTrack
from app.models.seat import Seat
from app.models.speaker_turn import SpeakerTurn
from app.repositories.episode import SourceRepository
from app.repositories.match_event import MatchEventRepository
from app.repositories.person import PersonRepository, SeatRepository, VoiceprintRepository
from app.repositories.track import (
    FaceIdentityMatchRepository,
    FaceTrackRepository,
    PersonMatchRepository,
    SpeakerTurnRepository,
)
from app.repositories.unit_of_work import UnitOfWork
from app.services.face_clusters import (
    FaceClusterTrack,
    cannot_link,
    compute_face_clusters,
    pair_scores,
)
from app.services.identity import face_provenance_accepted
from app.services.match_dtos import (
    FaceAutoInfo,
    FaceClusterOverview,
    FaceClustersOverview,
    FaceClusterSuggestion,
    MatchOverview,
)
from app.services.thresholds import resolve_face_thresholds


@dataclass(slots=True)
class _FaceGrouping:
    """Loaded rows plus the current grouping, for reads and writes alike."""

    groups: tuple[tuple[str, tuple[FaceClusterTrack, ...]], ...]
    track_rows: dict[UUID, FaceTrack]
    assignments: dict[UUID, FaceIdentityMatch]
    people_names: dict[UUID, str]
    conflicts: tuple[tuple[UUID, UUID], ...]
    excluded_track_ids: tuple[UUID, ...]
    suggestions: tuple[FaceClusterSuggestion, ...]
    auto_info: dict[str, FaceAutoInfo]


class MatchReads:
    """Read side of MatchService: overview, clearance, face clusters."""

    def __init__(self, uow: UnitOfWork) -> None:
        self._uow = uow

    async def require_episode(self, episode_id: UUID) -> Episode:
        return await self._uow.repository(Episode).require(episode_id)

    async def overview(self, episode_id: UUID) -> list[MatchOverview]:
        """Every cluster from the turns or an existing match, with turn stats."""

        await self.require_episode(episode_id)
        turns = await self._uow.repo(SpeakerTurnRepository).list_for_episode(episode_id)
        matches = {
            match.cluster: match
            for match in await self._uow.repo(PersonMatchRepository).list_for_episode(episode_id)
        }

        stats: dict[str, tuple[int, float]] = {}
        counts: dict[str, int] = defaultdict(int)
        durations: dict[str, float] = defaultdict(float)
        for turn in turns:
            counts[turn.cluster] += 1
            durations[turn.cluster] += max(
                0.0,
                float(cast(Any, turn.end_s)) - float(cast(Any, turn.start_s)),
            )
        for cluster, count in counts.items():
            stats[cluster] = (count, durations[cluster])

        person_ids = {match.person_id for match in matches.values() if match.person_id is not None}
        people = {
            person.id: person
            for person in await self._uow.repo(PersonRepository).list_by_ids(person_ids)
        }
        # Voiceprint presence is show-scoped evidence: any episode of the
        # person counts, not only the episode being reviewed. This reads
        # presence only; no voiceprint scores are consulted here.
        voiceprint_person_ids = {
            voiceprint.person_id
            for voiceprint in await self._uow.repo(VoiceprintRepository).list_for_persons(
                person_ids
            )
        }
        # Face evidence attaches to the person, separately from voice: a
        # confirmed face-cluster assignment to the same person in this
        # episode counts exactly like a legacy face track on the match row.
        # Excluded phantom tracks never count.
        episode_tracks = await self._uow.repo(FaceTrackRepository).list_for_episode(episode_id)
        excluded_ids = {track.id for track in episode_tracks if track.excluded}
        face_person_ids = {
            assignment.person_id
            for assignment in await self._uow.repo(FaceIdentityMatchRepository).list_for_episode(
                episode_id
            )
            if assignment.confirmed
            and assignment.person_id is not None
            and assignment.face_track_id not in excluded_ids
        }

        rows: list[MatchOverview] = []
        for cluster in sorted(set(stats) | set(matches)):
            match = matches.get(cluster)
            count, duration = stats.get(cluster, (0, 0.0))
            pid = match.person_id if match is not None else None
            person = people.get(pid) if pid is not None else None
            rows.append(
                MatchOverview(
                    cluster=cluster,
                    match_id=match.id if match is not None else None,
                    person_id=match.person_id if match is not None else None,
                    person_name=person.name if person is not None else None,
                    face_track_id=(match.face_track_id if match is not None else None),
                    score=float(match.score) if match is not None else 0.0,
                    margin=float(match.margin) if match is not None else 0.0,
                    method=match.method if match is not None else "",
                    confirmed=bool(match.confirmed) if match is not None else False,
                    turn_count=count,
                    duration_s=duration,
                    voiceprint=pid is not None and pid in voiceprint_person_ids,
                    face=(
                        (
                            match is not None
                            and match.face_track_id is not None
                            and match.face_track_id not in excluded_ids
                        )
                        or (pid is not None and pid in face_person_ids)
                    ),
                    mic_key=cluster.removeprefix("mic:") if cluster.startswith("mic:") else None,
                )
            )
        return rows

    async def unresolved(self, episode_id: UUID) -> list[str]:
        """Clusters that are not cleared for export, with the missing evidence.

        One entry per cluster, ordered like :meth:`overview` so the 409 message
        is stable between calls.
        """

        return [
            f"{row.cluster} ({', '.join(missing)})"
            for row in await self.overview(episode_id)
            if (missing := _missing_evidence(row))
        ]

    async def require_cleared(self, episode_id: UUID) -> None:
        """Refuse export until every cluster has a complete, confirmed match."""

        blocked = await self.unresolved(episode_id)
        if blocked:
            raise ConflictError(
                "the episode is not ready to export; resolve every cluster "
                "first: " + "; ".join(blocked)
            )

    async def face_clusters(self, episode_id: UUID) -> FaceClustersOverview:
        """Identity clusters over the episode's face tracks, with assignments.

        Grouping is recomputed deterministically on every call (precision-
        first constrained agglomeration over embeddings, operator overrides
        replayed as must-/cannot-links); assignments are read from the
        per-track ``face_identity_match`` rows. Grouping and person mapping
        stay separate acts: merging clusters never assigns a person.
        """

        episode = await self.require_episode(episode_id)
        grouping = await self._face_grouping(episode)
        return self._face_overview(grouping)

    @staticmethod
    def _representative(group: tuple[FaceClusterTrack, ...]) -> FaceClusterTrack:
        return sorted(group, key=lambda track: (-track.quality, str(track.id)))[0]

    def _cluster_overview(
        self,
        grouping: _FaceGrouping,
        group: tuple[FaceClusterTrack, ...],
    ) -> FaceClusterOverview:
        key = next(group_key for group_key, members in grouping.groups if members is group)
        person_ids = {
            grouping.assignments[track.id].person_id
            for track in group
            if track.id in grouping.assignments
            and grouping.assignments[track.id].person_id is not None
        }
        unanimous = len(person_ids) == 1
        person_id = next(iter(person_ids)) if unanimous else None
        confirmed = bool(
            unanimous
            and all(
                track.id in grouping.assignments
                and grouping.assignments[track.id].person_id == person_id
                and grouping.assignments[track.id].confirmed
                for track in group
            )
        )
        info = grouping.auto_info.get(key)
        shown = info if info is not None and info.person_id == person_id else None
        return FaceClusterOverview(
            key=key,
            track_ids=tuple(track.id for track in group),
            representative_track_id=self._representative(group).id,
            person_id=person_id,
            person_name=grouping.people_names.get(person_id) if person_id else None,
            confirmed=confirmed,
            mixed=bool(person_ids)
            and (
                len(person_ids) > 1
                or any(
                    track.id not in grouping.assignments
                    or grouping.assignments[track.id].person_id != person_id
                    for track in group
                )
            ),
            embedding_ready=all(track.embedding is not None for track in group),
            source_keys=tuple(sorted({track.source_key for track in group})),
            assignment_method=shown.method if shown else None,
            auto_score=shown.score if shown else None,
            auto_margin=shown.margin if shown else None,
            mic_lift=shown.mic_lift if shown else None,
            asd_votes=shown.asd_votes if shown else None,
        )

    def _face_overview(self, grouping: _FaceGrouping) -> FaceClustersOverview:
        return FaceClustersOverview(
            clusters=tuple(
                self._cluster_overview(grouping, group) for _key, group in grouping.groups
            ),
            suggestions=grouping.suggestions,
            conflicts=grouping.conflicts,
            excluded_track_ids=grouping.excluded_track_ids,
        )

    async def _face_grouping(self, episode: Episode) -> _FaceGrouping:
        tracks = await self._uow.repo(FaceTrackRepository).list_for_episode(episode.id)
        sources = await self._uow.repo(SourceRepository).list_for_episode(episode.id)
        source_by_id = {source.id: source for source in sources}
        assignment_rows = await self._uow.repo(FaceIdentityMatchRepository).list_for_episode(
            episode.id
        )
        seats = await self._uow.repo(SeatRepository).list_for_show(episode.show_id)
        turns = await self._uow.repo(SpeakerTurnRepository).list_for_episode(episode.id)
        floor, margin, _source = await resolve_face_thresholds(self._uow, None)
        # Precision policy (research: SFace day-one values): the min-pair
        # guard reuses the resolved floor; the average-linkage bar sits a
        # fixed step above it (0.65 floor -> 0.80 avg). Operator merges and
        # below-bar suggestions carry the rest; nothing here is calibrated.
        t_min = float(floor)
        t_avg = min(0.95, t_min + 0.15)

        cluster_tracks: list[FaceClusterTrack] = []
        for track in tracks:
            embedding: tuple[float, ...] | None = None
            if track.embedding is not None and face_provenance_accepted(
                track.embedding_model,
                settings.face_embed_backend,
                track.embedding_dim,
            ):
                embedding = tuple(float(value) for value in track.embedding)
            timestamps: set[float] = set()
            for detection in track.detections or []:
                if isinstance(detection, dict):
                    ts = detection.get("ts")
                    if isinstance(ts, (int, float)) and not isinstance(ts, bool):
                        timestamps.add(round(float(ts), 3))
            source = source_by_id.get(track.source_id)
            cluster_tracks.append(
                FaceClusterTrack(
                    id=track.id,
                    source_id=track.source_id,
                    source_key=source.key if source is not None else "Unknown camera",
                    start_s=float(track.start_s),
                    end_s=float(track.end_s),
                    cx=float(track.cx),
                    cy=float(track.cy),
                    quality=float(track.quality),
                    embedding=embedding,
                    timestamps=frozenset(timestamps),
                    operator_cluster=track.operator_cluster,
                )
            )

        active = [
            item
            for item in cluster_tracks
            if not next(track.excluded for track in tracks if track.id == item.id)
        ]
        clustering = compute_face_clusters(active, t_avg=t_avg, t_min=t_min, margin=float(margin))
        groups = tuple(
            (f"fc{index}", group) for index, group in enumerate(clustering.groups, start=1)
        )

        assignments = {row.face_track_id: row for row in assignment_rows}
        person_ids = {row.person_id for row in assignment_rows if row.person_id}
        person_ids.update(seat.person_id for seat in seats)
        people_names = {
            person.id: person.name
            for person in await self._uow.repo(PersonRepository).list_by_ids(person_ids)
        }
        suggestions = self._face_suggestions(groups, seats, turns, people_names, t_min=t_min)
        events = await self._uow.repo(MatchEventRepository).list_for_episode(episode.id)
        auto_info: dict[str, FaceAutoInfo] = {}
        for event in events:
            if event.action in ("face_merge", "face_split"):
                # Keys are positional: a regrouping renumbers clusters, so
                # provenance recorded under the old keys must not attach.
                auto_info.pop(event.cluster, None)
                if event.from_cluster:
                    auto_info.pop(event.from_cluster, None)
                continue
            if event.action not in ("face_confirm", "face_assign"):
                continue
            payload = event.payload or {}
            if payload.get("provenance") == "auto":
                auto_info[event.cluster] = FaceAutoInfo(
                    person_id=event.person_id,
                    method="auto",
                    score=_float_or_none(payload.get("score")),
                    margin=_float_or_none(payload.get("margin")),
                    mic_lift=_float_or_none(payload.get("mic_lift")),
                    asd_votes=_int_or_none(payload.get("asd_votes")),
                )
            elif payload.get("enrol_exemplar"):
                auto_info[event.cluster] = FaceAutoInfo(person_id=event.person_id, method="enrol")
            else:
                # A manual stamp/withdraw supersedes any earlier provenance.
                auto_info.pop(event.cluster, None)
        return _FaceGrouping(
            groups=groups,
            track_rows={track.id: track for track in tracks},
            assignments=assignments,
            people_names=people_names,
            conflicts=clustering.conflicts,
            excluded_track_ids=tuple(track.id for track in tracks if track.excluded),
            suggestions=suggestions,
            auto_info=auto_info,
        )

    def _face_suggestions(
        self,
        groups: tuple[tuple[str, tuple[FaceClusterTrack, ...]], ...],
        seats: list[Seat],
        turns: list[SpeakerTurn],
        people_names: dict[UUID, str],
        *,
        t_min: float,
    ) -> tuple[FaceClusterSuggestion, ...]:
        """Below-bar merge suggestions with their evidence as reasons."""

        backend = settings.face_embed_backend or "sface"
        band = 0.36 if backend == "sface" else t_min

        seats_by_camera: dict[str, list[Seat]] = defaultdict(list)
        for seat in seats:
            seats_by_camera[seat.camera_key].append(seat)

        def seat_person(track: FaceClusterTrack) -> UUID | None:
            best_person: UUID | None = None
            best_distance = 0.15
            for seat in seats_by_camera.get(track.source_key, []):
                distance = math.hypot(track.cx - float(seat.cx), track.cy - float(seat.cy))
                if distance < best_distance:
                    best_distance = distance
                    best_person = seat.person_id
            return best_person

        def majority_person(
            group: tuple[FaceClusterTrack, ...],
        ) -> UUID | None:
            votes = Counter(person for track in group if (person := seat_person(track)) is not None)
            if not votes:
                return None
            ranked = votes.most_common()
            if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
                return None
            return ranked[0][0]

        mic_seconds: dict[UUID, dict[str, float]] = defaultdict(dict)
        for turn in turns:
            if turn.face_track_id is None or not turn.cluster.startswith("mic:"):
                continue
            if turn.asd_score is None or float(turn.asd_score) < settings.asd_floor:
                continue
            duration = max(
                0.0,
                float(cast(Any, turn.end_s)) - float(cast(Any, turn.start_s)),
            )
            per_mic = mic_seconds[turn.face_track_id]
            mic_key = turn.cluster.removeprefix("mic:")
            per_mic[mic_key] = per_mic.get(mic_key, 0.0) + duration

        def mic_claimant(
            group: tuple[FaceClusterTrack, ...],
        ) -> str | None:
            totals: Counter[str] = Counter()
            for track in group:
                totals.update(mic_seconds.get(track.id, {}))
            total = sum(totals.values())
            if total < 5.0 or not totals:
                return None
            mic, seconds = totals.most_common(1)[0]
            return mic if seconds >= 0.6 * total else None

        suggestions: list[FaceClusterSuggestion] = []
        for left_index, (left_key, left) in enumerate(groups):
            for right_key, right in groups[left_index + 1 :]:
                if any(cannot_link(a, b) for a in left for b in right):
                    continue
                left_labels = {t.operator_cluster for t in left if t.operator_cluster}
                right_labels = {t.operator_cluster for t in right if t.operator_cluster}
                if left_labels and right_labels and left_labels.isdisjoint(right_labels):
                    continue
                scores = pair_scores(left, right)
                avg_cos = scores[0] if scores else None
                min_cos = scores[1] if scores else None
                reasons: list[str] = []
                if avg_cos is not None and avg_cos >= band:
                    reasons.append(f"Embedding similarity {avg_cos:.2f}")
                left_seat = majority_person(left)
                if left_seat is not None and left_seat == majority_person(right):
                    reasons.append(f"Same seat ({people_names.get(left_seat, 'enrolled person')})")
                left_mic = mic_claimant(left)
                if left_mic is not None and left_mic == mic_claimant(right):
                    reasons.append(f"Both speaking on the {left_mic} mic")
                if reasons:
                    suggestions.append(
                        FaceClusterSuggestion(
                            left_key=left_key,
                            right_key=right_key,
                            avg_cos=avg_cos,
                            min_cos=min_cos,
                            reasons=tuple(reasons),
                        )
                    )
        suggestions.sort(
            key=lambda item: (
                -(item.avg_cos if item.avg_cos is not None else -1.0),
                item.left_key,
                item.right_key,
            )
        )
        return tuple(suggestions)


def _missing_evidence(row: MatchOverview) -> list[str]:
    """Why one cluster is not cleared for export, in a stable order."""

    missing: list[str] = []
    if row.match_id is None:
        missing.append("no match")
    elif not row.confirmed:
        missing.append("unconfirmed")
    if row.person_id is None:
        missing.append("no person")
    if not row.face:
        missing.append("no face")
    if not row.voiceprint:
        missing.append("no voiceprint")
    return missing


def missing_evidence(row: MatchOverview) -> list[str]:
    """Public reuse of the clearance rule (see _missing_evidence)."""

    return _missing_evidence(row)


def _float_or_none(raw: Any) -> float | None:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    value = float(raw)
    return value if math.isfinite(value) else None


def _int_or_none(raw: Any) -> int | None:
    if isinstance(raw, bool) or not isinstance(raw, int):
        return None
    return int(raw)
