"""Mapping use cases: cluster overview, human confirmation and enrollment.

``person_match`` is the boundary between a model guess and ground truth. Only a
row with ``confirmed`` set may reach :mod:`app.services.labels`. A confirmed
row always names a person, belongs to the episode's show and may reference a
face track from the same episode; anything else is a domain error, never a raw
database failure.
"""

from __future__ import annotations

import logging
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast
from uuid import UUID, uuid4

import numpy as np
from sqlalchemy.exc import DBAPIError, IntegrityError

from app.checks import expected_embedding_dimension
from app.config import settings
from app.core.exceptions import (
    ConflictError,
    InvalidOperationError,
    NotFoundError,
)
from app.models.episode import Episode
from app.models.face_identity_match import FaceIdentityMatch
from app.models.face_track import FaceTrack
from app.models.faceprint import Faceprint
from app.models.match_event import MatchEvent
from app.models.person import Person
from app.models.person_match import PersonMatch
from app.models.seat import Seat
from app.models.speaker_turn import SpeakerTurn
from app.models.voiceprint import Voiceprint
from app.repositories.episode import EpisodeRepository, SourceRepository
from app.repositories.match_event import MatchEventRepository
from app.repositories.person import (
    FaceprintRepository,
    PersonRepository,
    SeatRepository,
    VoiceprintRepository,
)
from app.repositories.track import (
    FaceIdentityMatchRepository,
    FaceTrackRepository,
    PersonMatchRepository,
    SpeakerTurnRepository,
)
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import BaseService
from app.services.face_clusters import (
    FaceClusterTrack,
    cannot_link,
    compute_face_clusters,
    pair_scores,
)
from app.services.identity import face_provenance_accepted
from app.services.labels import LabelExportResult, LabelService, Progress
from app.services.paths import resolve_workspace_prefix
from app.services.thresholds import resolve_face_thresholds
from app.services.voiceprints import (
    load_voiceprint_entries_from_store,
)
from app.storage import datasets_store
from app.storage.base import ObjectStore

logger = logging.getLogger("dossier.matches")

# A stored Faceprint this close (cosine) to a new sample is the same face; the
# higher-quality vector wins. Not configurable: the dedupe rule is a property of
# the data model, not an operator preference.
FACE_PRINT_DEDUPE_COSINE = 0.90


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


class MatchService(BaseService):
    """Read and write confirmed cluster-to-person mappings."""

    def __init__(
        self,
        uow: UnitOfWork,
        *,
        datasets_dir: Path | None = None,
        store: ObjectStore | None = None,
    ) -> None:
        super().__init__(uow)
        self._datasets_dir = Path(
            settings.datasets_dir if datasets_dir is None else datasets_dir
        )
        self._store = datasets_store(settings, injected=store)

    # ------------------------------------------------------------------ reads

    async def require_episode(self, episode_id: UUID) -> Episode:
        return await self._uow.repository(Episode).require(episode_id)

    async def overview(self, episode_id: UUID) -> list[MatchOverview]:
        """Every cluster from the turns or an existing match, with turn stats."""

        await self.require_episode(episode_id)
        turns = await self._uow.repo(SpeakerTurnRepository).list_for_episode(
            episode_id
        )
        matches = {
            match.cluster: match
            for match in await self._uow.repo(
                PersonMatchRepository
            ).list_for_episode(episode_id)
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

        person_ids = {
            match.person_id
            for match in matches.values()
            if match.person_id is not None
        }
        people = {
            person.id: person
            for person in await self._uow.repo(PersonRepository).list_by_ids(
                person_ids
            )
        }
        # A voiceprint is show-scoped evidence: any episode of the person
        # counts, not only the episode being reviewed.
        voiceprint_person_ids = {
            voiceprint.person_id
            for voiceprint in await self._uow.repo(
                VoiceprintRepository
            ).list_for_persons(person_ids)
        }
        # Face evidence attaches to the person, separately from voice: a
        # confirmed face-cluster assignment to the same person in this
        # episode counts exactly like a legacy face track on the match row.
        # Excluded phantom tracks never count.
        episode_tracks = await self._uow.repo(
            FaceTrackRepository
        ).list_for_episode(episode_id)
        excluded_ids = {track.id for track in episode_tracks if track.excluded}
        face_person_ids = {
            assignment.person_id
            for assignment in await self._uow.repo(
                FaceIdentityMatchRepository
            ).list_for_episode(episode_id)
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
                    face_track_id=(
                        match.face_track_id if match is not None else None
                    ),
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
                    mic_key=cluster.removeprefix("mic:")
                    if cluster.startswith("mic:")
                    else None,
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

    # ------------------------------------------------------------------ writes

    async def upsert(
        self,
        episode_id: UUID,
        cluster: str,
        *,
        person_id: UUID | None = None,
        face_track_id: UUID | None = None,
        confirmed: bool = False,
    ) -> PersonMatch:
        """Create or replace the match row for one cluster.

        Assignments are replaced as a whole: ``person_id=None`` clears the
        person, ``face_track_id=None`` clears the face track, and confirming
        records the human decision (``method="human"``, score and margin 1.0).
        """

        name = cluster.strip()
        if not name:
            raise InvalidOperationError("cluster must not be empty")

        matches = self._uow.repo(PersonMatchRepository)
        try:
            async with self._uow.transaction():
                # Lock first, then read: a concurrent stamp or merge for this
                # episode cannot change the row between our read and write.
                episode = await self._lock_episode(episode_id)
                await self._require_known_cluster(episode_id, name)
                existing = await matches.for_cluster(episode_id, name)

                person = None
                if person_id is not None:
                    person = await self._uow.repository(Person).require(person_id)
                    if person.show_id != episode.show_id:
                        raise InvalidOperationError(
                            "the person belongs to a different show"
                        )

                track = None
                if face_track_id is not None:
                    track = await self._uow.repository(FaceTrack).require(
                        face_track_id
                    )
                    if track.episode_id != episode_id:
                        raise InvalidOperationError(
                            "the face track belongs to a different episode"
                        )

                if confirmed and person is None:
                    raise InvalidOperationError(
                        "a match must name a person before it can be confirmed"
                    )

                before = _match_snapshot(existing)
                match = existing
                if match is None:
                    match = await matches.add(
                        PersonMatch(episode_id=episode_id, cluster=name)
                    )
                match.person_id = person.id if person is not None else None
                match.face_track_id = track.id if track is not None else None
                match.confirmed = bool(confirmed)
                if confirmed:
                    match.method = "human"
                    match.score = 1.0
                    match.margin = 1.0
                await self._uow.session.flush()
                await self._uow.session.refresh(match)
                if (
                    confirmed
                    and settings.face_embed_backend
                    and match.person_id is not None
                    and track is not None
                    and track.embedding is not None
                ):
                    await self._sync_faceprint(
                        person_id=match.person_id,
                        episode_id=episode_id,
                        track=track,
                    )
                await self._record_event(
                    episode_id=episode_id,
                    cluster=match.cluster,
                    action="confirm" if confirmed else "assign",
                    person_id=match.person_id,
                    face_track_id=match.face_track_id,
                    payload={
                        "before": before,
                        "after": _match_snapshot(match),
                    },
                )
        except DBAPIError as exc:
            if not _is_retryable(exc):
                raise
            raise ConflictError(
                f"cluster {name!r} was updated concurrently; retry the operation"
            ) from exc
        return match

    async def merge_clusters(
        self, episode_id: UUID, from_cluster: str, into_cluster: str
    ) -> int:
        """Move every turn from one diarization cluster into another.

        This is the human repair for a split speaker. Both clusters must already
        exist in the episode; a confirmed match whose person differs from the
        target is refused rather than silently overwritten.
        """

        source = from_cluster.strip()
        target = into_cluster.strip()
        if not source or not target:
            raise InvalidOperationError("both clusters are required")
        if source == target:
            raise InvalidOperationError("choose two different clusters")

        turns_repo = self._uow.repo(SpeakerTurnRepository)
        matches_repo = self._uow.repo(PersonMatchRepository)
        moved = 0
        try:
            async with self._uow.transaction():
                await self._lock_episode(episode_id)
                turns = await turns_repo.list_for_episode(episode_id)
                matches = await matches_repo.list_for_episode(episode_id)
                known = {turn.cluster for turn in turns} | {
                    match.cluster for match in matches
                }
                # A duplicate merge that lost the race finds the source gone
                # after waiting for the lock; that is a retryable conflict.
                if source not in known:
                    raise ConflictError(
                        f"cluster {source!r} no longer exists in this episode; "
                        "retry the operation"
                    )
                if target not in known:
                    raise InvalidOperationError(
                        f"cluster {target!r} has no speaker turns in this episode"
                    )

                source_match = next(
                    (match for match in matches if match.cluster == source), None
                )
                target_match = next(
                    (match for match in matches if match.cluster == target), None
                )
                if (
                    source_match is not None
                    and target_match is not None
                    and source_match.person_id is not None
                    and target_match.person_id is not None
                    and source_match.person_id != target_match.person_id
                ):
                    raise InvalidOperationError(
                        "the clusters are already mapped to different people; "
                        "clear one match before merging"
                    )

                before = {
                    "source": _match_snapshot(source_match),
                    "target": _match_snapshot(target_match),
                }
                moved_turn_ids = [
                    turn.id for turn in turns if turn.cluster == source
                ]
                for turn in turns:
                    if turn.cluster == source:
                        turn.cluster = target
                if source_match is not None:
                    if target_match is None:
                        source_match.cluster = target
                        target_match = source_match
                    else:
                        if target_match.person_id is None:
                            target_match.person_id = source_match.person_id
                            target_match.face_track_id = (
                                source_match.face_track_id
                            )
                            target_match.confirmed = source_match.confirmed
                            target_match.method = source_match.method
                            target_match.score = source_match.score
                            target_match.margin = source_match.margin
                        await self._uow.session.delete(source_match)
                await self._uow.session.flush()
                await self._record_event(
                    episode_id=episode_id,
                    cluster=target,
                    action="merge",
                    person_id=(
                        target_match.person_id
                        if target_match is not None
                        else None
                    ),
                    face_track_id=(
                        target_match.face_track_id
                        if target_match is not None
                        else None
                    ),
                    from_cluster=source,
                    payload={
                        "moved_turn_ids": [
                            str(turn_id) for turn_id in moved_turn_ids
                        ],
                        "moved": len(moved_turn_ids),
                        "before": before,
                        "after": _match_snapshot(target_match),
                    },
                )
                moved = len(moved_turn_ids)
        except DBAPIError as exc:
            if not _is_retryable(exc):
                raise
            raise ConflictError(
                f"merge of {source!r} into {target!r} was updated concurrently; "
                "retry the operation"
            ) from exc
        logger.info(
            "merged cluster %s into %s for episode %s (%d turns)",
            source,
            target,
            episode_id,
            moved,
        )
        return moved

    async def unconfirm(self, episode_id: UUID, cluster: str) -> PersonMatch:
        """Keep the assignment as a suggestion but stop exporting it."""

        name = cluster.strip()
        if not name:
            raise InvalidOperationError("cluster must not be empty")
        matches = self._uow.repo(PersonMatchRepository)
        try:
            async with self._uow.transaction():
                await self._lock_episode(episode_id)
                existing = await matches.for_cluster(episode_id, name)
                if existing is None:
                    raise NotFoundError("match", f"{episode_id}/{name}")
                before = _match_snapshot(existing)
                existing.confirmed = False
                await self._uow.session.flush()
                await self._uow.session.refresh(existing)
                await self._record_event(
                    episode_id=episode_id,
                    cluster=name,
                    action="unconfirm",
                    person_id=existing.person_id,
                    face_track_id=existing.face_track_id,
                    payload={
                        "before": before,
                        "after": _match_snapshot(existing),
                    },
                )
        except DBAPIError as exc:
            if not _is_retryable(exc):
                raise
            raise ConflictError(
                f"cluster {name!r} was updated concurrently; retry the operation"
            ) from exc
        return existing

    async def split_cluster(
        self,
        episode_id: UUID,
        cluster: str,
        turn_ids: list[UUID],
        new_cluster: str | None = None,
    ) -> SplitResult:
        """Move selected turns of one cluster into a new cluster.

        Every turn must belong to ``cluster``. The new cluster gets a
        deterministic free name (``<cluster>:s<n>``) unless one is supplied and
        keeps an unconfirmed match with no person or face so the reviewer must
        identify it again.
        """

        source = cluster.strip()
        if not source:
            raise InvalidOperationError("cluster must not be empty")
        requested = new_cluster.strip() if new_cluster is not None else None
        if new_cluster is not None and not requested:
            raise InvalidOperationError("new cluster must not be empty")
        ordered = list(dict.fromkeys(turn_ids))
        if not ordered:
            raise InvalidOperationError("choose at least one turn to split")

        turns_repo = self._uow.repo(SpeakerTurnRepository)
        matches_repo = self._uow.repo(PersonMatchRepository)
        try:
            async with self._uow.transaction():
                await self._lock_episode(episode_id)
                turns = await turns_repo.list_for_episode(episode_id)
                matches = await matches_repo.list_for_episode(episode_id)
                known = {turn.cluster for turn in turns} | {
                    match.cluster for match in matches
                }
                # A merge that won the race removed the source while this split
                # waited for the lock: retry against the new layout.
                if source not in known:
                    raise ConflictError(
                        f"cluster {source!r} no longer exists in this episode; "
                        "retry the operation"
                    )

                by_id = {turn.id: turn for turn in turns}
                selected: list[SpeakerTurn] = []
                for turn_id in ordered:
                    turn = by_id.get(turn_id)
                    if turn is None or turn.cluster != source:
                        raise InvalidOperationError(
                            f"turn {turn_id} does not belong to cluster "
                            f"{source!r}"
                        )
                    selected.append(turn)

                target = requested
                if target is None:
                    index = 1
                    while f"{source}:s{index}" in known:
                        index += 1
                    target = f"{source}:s{index}"
                elif target == source:
                    raise InvalidOperationError(
                        "choose a different cluster name"
                    )
                elif target in known:
                    # Never reuse a cluster that already has turns or a match:
                    # resetting its match would discard a human identification.
                    raise InvalidOperationError(
                        f"cluster {target!r} already exists in this episode"
                    )

                source_match = next(
                    (match for match in matches if match.cluster == source), None
                )
                before = {
                    "source": _match_snapshot(source_match),
                    "target": None,
                }
                selected_ids = {turn.id for turn in selected}
                emptied = not any(
                    turn.cluster == source and turn.id not in selected_ids
                    for turn in turns
                )
                if (
                    emptied
                    and source_match is not None
                    and source_match.confirmed
                ):
                    raise InvalidOperationError(
                        f"cluster {source!r} is confirmed and would be emptied; "
                        "merge it into another cluster instead"
                    )

                for turn in selected:
                    turn.cluster = target
                target_match = await matches_repo.add(
                    PersonMatch(episode_id=episode_id, cluster=target)
                )
                await self._uow.session.flush()
                await self._uow.session.refresh(target_match)
                source_outcome = None
                if source_match is not None:
                    if emptied:
                        await matches_repo.delete(source_match)
                        source_outcome = "deleted"
                    else:
                        source_outcome = "kept"
                await self._record_event(
                    episode_id=episode_id,
                    cluster=target,
                    action="split",
                    from_cluster=source,
                    payload={
                        "moved_turn_ids": [
                            str(turn.id) for turn in selected
                        ],
                        "moved": len(selected),
                        "source_match": source_outcome,
                        "before": before,
                        "after": _match_snapshot(target_match),
                    },
                )
                return SplitResult(cluster=target, moved=len(selected))
        except DBAPIError as exc:
            if not _is_retryable(exc):
                raise
            raise ConflictError(
                f"split of {source!r} was updated concurrently; retry the operation"
            ) from exc

    # ---------------------------------------------------------- face clusters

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

    async def assign_face_cluster(
        self,
        episode_id: UUID,
        cluster_key: str,
        *,
        person_id: UUID | None = None,
        confirmed: bool = False,
    ) -> FaceClusterOverview:
        """Attach one face cluster to a person (or clear it), per track.

        Every member track gets the same assignment row outcome, so the
        attachment travels with the track if the grouping later changes.
        Confirming also syncs a faceprint sample from the cluster's best
        track, exactly like a confirmed voice match with a face track does.
        """

        key = cluster_key.strip()
        if not key:
            raise InvalidOperationError("face cluster key must not be empty")
        assignments = self._uow.repo(FaceIdentityMatchRepository)
        try:
            async with self._uow.transaction():
                episode = await self._lock_episode(episode_id)
                grouping = await self._face_grouping(episode)
                group = self._group_by_key(grouping, key)

                person = None
                if person_id is not None:
                    person = await self._uow.repository(Person).require(person_id)
                    if person.show_id != episode.show_id:
                        raise InvalidOperationError(
                            "the person belongs to a different show"
                        )
                if confirmed and person is None:
                    raise InvalidOperationError(
                        "a face cluster must name a person before it can be confirmed"
                    )

                before = {
                    str(track.id): _face_assignment_snapshot(
                        grouping.assignments.get(track.id)
                    )
                    for track in group
                }
                for track in group:
                    row = grouping.assignments.get(track.id)
                    if row is None:
                        row = await assignments.add(
                            FaceIdentityMatch(
                                episode_id=episode_id, face_track_id=track.id
                            )
                        )
                        grouping.assignments[track.id] = row
                    row.person_id = person.id if person is not None else None
                    row.confirmed = bool(confirmed)
                await self._uow.session.flush()

                representative = grouping.track_rows[
                    self._representative(group).id
                ]
                if (
                    confirmed
                    and person is not None
                    and settings.face_embed_backend
                    and representative.embedding is not None
                ):
                    await self._sync_faceprint(
                        person_id=person.id,
                        episode_id=episode_id,
                        track=representative,
                    )
                await self._record_event(
                    episode_id=episode_id,
                    cluster=key,
                    action="face_confirm" if confirmed else "face_assign",
                    person_id=person.id if person is not None else None,
                    face_track_id=representative.id,
                    payload={
                        "before": before,
                        "after": {
                            "person_id": str(person.id) if person else None,
                            "confirmed": bool(confirmed),
                        },
                    },
                )
                refreshed = await self._face_grouping(episode)
                return self._cluster_overview(
                    refreshed, self._group_by_key(refreshed, key)
                )
        except DBAPIError as exc:
            if not _is_retryable(exc):
                raise
            raise ConflictError(
                f"face cluster {key!r} was updated concurrently; retry the operation"
            ) from exc

    async def merge_face_clusters(
        self, episode_id: UUID, from_key: str, into_key: str
    ) -> FaceClusterOverview:
        """Must-link two face clusters (grouping only; assignments unchanged).

        Refused when the clusters are hard cannot-linked (tracks of one
        source detected in the same frame): an operator merge cannot make
        two co-visible faces one identity.
        """

        source_key = from_key.strip()
        target_key = into_key.strip()
        if not source_key or not target_key:
            raise InvalidOperationError("both face clusters are required")
        if source_key == target_key:
            raise InvalidOperationError("choose two different face clusters")
        try:
            async with self._uow.transaction():
                episode = await self._lock_episode(episode_id)
                grouping = await self._face_grouping(episode)
                source_group = self._group_by_key(grouping, source_key)
                target_group = self._group_by_key(grouping, target_key)
                if any(
                    cannot_link(left, right)
                    for left in source_group
                    for right in target_group
                ):
                    raise InvalidOperationError(
                        "these face clusters share a frame; they cannot be one face"
                    )
                label = next(
                    (
                        track.operator_cluster
                        for track in target_group
                        if track.operator_cluster
                    ),
                    f"op-{uuid4().hex[:12]}",
                )
                for track in (*source_group, *target_group):
                    grouping.track_rows[track.id].operator_cluster = label
                await self._uow.session.flush()
                await self._record_event(
                    episode_id=episode_id,
                    cluster=target_key,
                    action="face_merge",
                    face_track_id=self._representative(target_group).id,
                    from_cluster=source_key,
                    payload={
                        "track_ids": [
                            str(track.id)
                            for track in (*source_group, *target_group)
                        ]
                    },
                )
                refreshed = await self._face_grouping(episode)
                merged = self._group_containing(
                    refreshed, self._representative(target_group).id
                )
                return self._cluster_overview(refreshed, merged)
        except DBAPIError as exc:
            if not _is_retryable(exc):
                raise
            raise ConflictError(
                "the face clusters were updated concurrently; retry the operation"
            ) from exc

    async def split_face_cluster(
        self, episode_id: UUID, cluster_key: str, track_ids: list[UUID]
    ) -> FaceClusterOverview:
        """Split selected tracks out of a face cluster into their own group.

        Both sides receive fresh operator labels, so the split persists as a
        cannot-link between them across re-clusterings.
        """

        key = cluster_key.strip()
        if not key:
            raise InvalidOperationError("face cluster key must not be empty")
        ordered = list(dict.fromkeys(track_ids))
        if not ordered:
            raise InvalidOperationError("choose at least one track to split out")
        try:
            async with self._uow.transaction():
                episode = await self._lock_episode(episode_id)
                grouping = await self._face_grouping(episode)
                group = self._group_by_key(grouping, key)
                group_ids = {track.id for track in group}
                if not set(ordered) < group_ids:
                    raise InvalidOperationError(
                        "choose a proper subset of the cluster's tracks to split out"
                    )
                subset_label = f"op-{uuid4().hex[:12]}"
                remainder_label = f"op-{uuid4().hex[:12]}"
                for track in group:
                    grouping.track_rows[track.id].operator_cluster = (
                        subset_label if track.id in set(ordered) else remainder_label
                    )
                await self._uow.session.flush()
                await self._record_event(
                    episode_id=episode_id,
                    cluster=key,
                    action="face_split",
                    face_track_id=ordered[0],
                    payload={"track_ids": [str(track_id) for track_id in ordered]},
                )
                refreshed = await self._face_grouping(episode)
                subset = self._group_containing(refreshed, ordered[0])
                return self._cluster_overview(refreshed, subset)
        except DBAPIError as exc:
            if not _is_retryable(exc):
                raise
            raise ConflictError(
                "the face cluster was updated concurrently; retry the operation"
            ) from exc

    async def set_face_track_excluded(
        self, episode_id: UUID, face_track_id: UUID, excluded: bool
    ) -> FaceClustersOverview:
        """Exclude (phantom) or re-include one face track in this episode."""

        try:
            async with self._uow.transaction():
                episode = await self._lock_episode(episode_id)
                track = await self._uow.repository(FaceTrack).require(face_track_id)
                if track.episode_id != episode_id:
                    raise InvalidOperationError(
                        "the face track belongs to a different episode"
                    )
                track.excluded = bool(excluded)
                if excluded:
                    row = await self._uow.repo(
                        FaceIdentityMatchRepository
                    ).for_track(face_track_id)
                    if row is not None:
                        await self._uow.session.delete(row)
                await self._uow.session.flush()
                await self._record_event(
                    episode_id=episode_id,
                    cluster=track.cluster,
                    action="face_exclude" if excluded else "face_include",
                    face_track_id=track.id,
                    payload={},
                )
                grouping = await self._face_grouping(episode)
                return self._face_overview(grouping)
        except DBAPIError as exc:
            if not _is_retryable(exc):
                raise
            raise ConflictError(
                "the face track was updated concurrently; retry the operation"
            ) from exc

    def _group_by_key(
        self, grouping: _FaceGrouping, key: str
    ) -> tuple[FaceClusterTrack, ...]:
        for group_key, group in grouping.groups:
            if group_key == key:
                return group
        raise InvalidOperationError(f"face cluster {key!r} does not exist")

    @staticmethod
    def _group_containing(
        grouping: _FaceGrouping, track_id: UUID
    ) -> tuple[FaceClusterTrack, ...]:
        for _key, group in grouping.groups:
            if any(track.id == track_id for track in group):
                return group
        raise InvalidOperationError("face track is not in any face cluster")

    @staticmethod
    def _representative(group: tuple[FaceClusterTrack, ...]) -> FaceClusterTrack:
        return sorted(group, key=lambda track: (-track.quality, str(track.id)))[0]

    def _cluster_overview(
        self,
        grouping: _FaceGrouping,
        group: tuple[FaceClusterTrack, ...],
    ) -> FaceClusterOverview:
        key = next(
            group_key for group_key, members in grouping.groups if members is group
        )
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
        return FaceClusterOverview(
            key=key,
            track_ids=tuple(track.id for track in group),
            representative_track_id=self._representative(group).id,
            person_id=person_id,
            person_name=grouping.people_names.get(person_id) if person_id else None,
            confirmed=confirmed,
            mixed=bool(person_ids) and (
                len(person_ids) > 1
                or any(
                    track.id not in grouping.assignments
                    or grouping.assignments[track.id].person_id != person_id
                    for track in group
                )
            ),
            embedding_ready=all(track.embedding is not None for track in group),
            source_keys=tuple(sorted({track.source_key for track in group})),
        )

    def _face_overview(self, grouping: _FaceGrouping) -> FaceClustersOverview:
        return FaceClustersOverview(
            clusters=tuple(
                self._cluster_overview(grouping, group)
                for _key, group in grouping.groups
            ),
            suggestions=grouping.suggestions,
            conflicts=grouping.conflicts,
            excluded_track_ids=grouping.excluded_track_ids,
        )

    async def _face_grouping(self, episode: Episode) -> _FaceGrouping:
        tracks = await self._uow.repo(FaceTrackRepository).list_for_episode(
            episode.id
        )
        sources = await self._uow.repo(SourceRepository).list_for_episode(episode.id)
        source_by_id = {source.id: source for source in sources}
        assignment_rows = await self._uow.repo(
            FaceIdentityMatchRepository
        ).list_for_episode(episode.id)
        seats = await self._uow.repo(SeatRepository).list_for_show(episode.show_id)
        turns = await self._uow.repo(SpeakerTurnRepository).list_for_episode(
            episode.id
        )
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
            if not next(
                track.excluded for track in tracks if track.id == item.id
            )
        ]
        clustering = compute_face_clusters(
            active, t_avg=t_avg, t_min=t_min, margin=float(margin)
        )
        groups = tuple(
            (f"fc{index}", group)
            for index, group in enumerate(clustering.groups, start=1)
        )

        assignments = {row.face_track_id: row for row in assignment_rows}
        person_ids = {row.person_id for row in assignment_rows if row.person_id}
        person_ids.update(seat.person_id for seat in seats)
        people_names = {
            person.id: person.name
            for person in await self._uow.repo(PersonRepository).list_by_ids(
                person_ids
            )
        }
        suggestions = self._face_suggestions(
            groups, seats, turns, people_names, t_min=t_min
        )
        return _FaceGrouping(
            groups=groups,
            track_rows={track.id: track for track in tracks},
            assignments=assignments,
            people_names=people_names,
            conflicts=clustering.conflicts,
            excluded_track_ids=tuple(
                track.id for track in tracks if track.excluded
            ),
            suggestions=suggestions,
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
                distance = math.hypot(
                    track.cx - float(seat.cx), track.cy - float(seat.cy)
                )
                if distance < best_distance:
                    best_distance = distance
                    best_person = seat.person_id
            return best_person

        def majority_person(
            group: tuple[FaceClusterTrack, ...],
        ) -> UUID | None:
            votes = Counter(
                person
                for track in group
                if (person := seat_person(track)) is not None
            )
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
                left_labels = {
                    t.operator_cluster for t in left if t.operator_cluster
                }
                right_labels = {
                    t.operator_cluster for t in right if t.operator_cluster
                }
                if (
                    left_labels
                    and right_labels
                    and left_labels.isdisjoint(right_labels)
                ):
                    continue
                scores = pair_scores(left, right)
                avg_cos = scores[0] if scores else None
                min_cos = scores[1] if scores else None
                reasons: list[str] = []
                if avg_cos is not None and avg_cos >= band:
                    reasons.append(f"Embedding similarity {avg_cos:.2f}")
                left_seat = majority_person(left)
                if left_seat is not None and left_seat == majority_person(right):
                    reasons.append(
                        f"Same seat ({people_names.get(left_seat, 'enrolled person')})"
                    )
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

    # ------------------------------------------------------------------ enrollment

    async def enroll(
        self,
        person_id: UUID,
        episode_id: UUID,
        cluster: str,
        *,
        progress: Progress | None = None,
    ) -> Voiceprint:
        """Store one unit-normalised voiceprint for ``(person, episode)``.

        The M3c ``analysis/voiceprints.json`` is the source; a missing file, an
        absent cluster or a bad vector is a 422 that names ``embed_voices``.
        The sample-per-episode rule replaces the person's previous row from the
        same episode.
        """

        report = progress or _noop_progress
        episode = await self.require_episode(episode_id)
        person = await self._uow.repository(Person).require(person_id)
        if person.show_id != episode.show_id:
            raise InvalidOperationError("the person belongs to a different show")

        name = cluster.strip()
        if not name:
            raise InvalidOperationError("cluster must not be empty")
        await self._require_known_cluster(episode_id, name)

        entries = await self._voiceprint_entries(episode_id)
        entry = next(
            (item for item in entries if item.get("cluster") == name), None
        )
        if entry is None:
            raise InvalidOperationError(
                f"no voiceprint for cluster {name!r}; run embed_voices first"
            )

        expected_dim = expected_embedding_dimension("voice")
        dimension = entry.get("dim")
        if not isinstance(dimension, int) or dimension != expected_dim:
            raise InvalidOperationError(
                f"voiceprint for cluster {name!r} has dimension {dimension!r}, "
                f"expected {expected_dim}; re-run embed_voices"
            )

        model = entry.get("model")
        if not isinstance(model, str) or model != settings.voice_backend:
            raise InvalidOperationError(
                f"voiceprint for cluster {name!r} was made by {model!r}, not "
                f"the configured voice backend {settings.voice_backend!r}; "
                "re-run embed_voices"
            )

        vector = _normalised_vector(entry.get("vector"), name)
        if len(vector) != expected_dim:
            raise InvalidOperationError(
                f"voiceprint for cluster {name!r} has {len(vector)} dimensions, "
                f"expected {expected_dim}; re-run embed_voices"
            )
        quality = _quality(entry.get("quality"))

        await report(0.5, f"storing voiceprint for {name}")
        voiceprints = self._uow.repo(VoiceprintRepository)
        async with self._uow.transaction():
            await voiceprints.delete_for_episode(person.id, episode.id)
            row = await voiceprints.add(
                Voiceprint(
                    person_id=person.id,
                    model=model,
                    embedding=vector,
                    quality=quality,
                    episode_id=episode.id,
                )
            )
        await report(1.0, "voiceprint enrolled")
        return row

    # ------------------------------------------------------------------ export

    async def export_labels(
        self, episode_id: UUID, *, progress: Progress | None = None
    ) -> LabelExportResult:
        """Coordinate the label export; :class:`LabelService` owns the files.

        Clearance is re-checked here, at execution time, because the queue is
        asynchronous: a withdrawal, unconfirm, merge or person deletion between
        enqueue and execution must not export stale or invalid labels.
        """

        await self.require_cleared(episode_id)
        service = LabelService(self._uow, store=self._store)
        return await service.export(episode_id, progress=progress)

    # ------------------------------------------------------------------ helpers

    async def _lock_episode(self, episode_id: UUID) -> Episode:
        """Take the per-episode write lock before reading match rows."""

        return await self._uow.repo(EpisodeRepository).lock(episode_id)

    async def _sync_faceprint(
        self, *, person_id: UUID, episode_id: UUID, track: FaceTrack
    ) -> Faceprint | None:
        """Keep one face sample per ``(person, model, episode)``.

        A stored sample at cosine similarity >= ``FACE_PRINT_DEDUPE_COSINE`` is
        the same face: it is updated only when the new quality is strictly
        higher, otherwise left untouched. With no such sample the vector is
        appended. Faceprints are internal and never exported.

        Provenance gate (mirrors ``IdentityService`` via
        :func:`app.services.identity.face_provenance_accepted`): a track
        whose stored ``embedding_model`` is set and differs from the
        configured backend, a legacy ``None`` model while the configured
        backend is not ``sface``, or a set ``embedding_dim`` that differs
        from the configured backend's raw width is never enrolled. Skipping
        is logged with the track id only; confirmation itself still stands.
        """

        if not face_provenance_accepted(
            track.embedding_model,
            settings.face_embed_backend,
            getattr(track, "embedding_dim", None),
        ):
            logger.warning(
                "not storing a faceprint for track %s: embedding provenance mismatch",
                track.id,
            )
            return None
        model = str(settings.face_embed_backend or "arcface")
        vector = np.asarray(track.embedding, dtype=np.float32)
        norm = float(np.linalg.norm(vector))
        if norm == 0.0:
            # A broken model artifact must not block a human confirmation.
            logger.warning(
                "not storing a faceprint for track %s: zero embedding", track.id
            )
            return None
        vector = vector / norm
        quality = float(track.quality)

        faceprints = self._uow.repo(FaceprintRepository)
        best: Faceprint | None = None
        best_similarity = -1.0
        for row in await faceprints.list_for_scope(person_id, model, episode_id):
            candidate = np.asarray(row.embedding, dtype=np.float32)
            candidate_norm = float(np.linalg.norm(candidate))
            similarity = (
                float(np.dot(vector, candidate)) / candidate_norm
                if candidate_norm > 0.0
                else 0.0
            )
            if similarity > best_similarity:
                best = row
                best_similarity = similarity
        if best is not None and best_similarity >= FACE_PRINT_DEDUPE_COSINE:
            if quality > float(best.quality):
                best.embedding = vector.tolist()
                best.quality = quality
            return best
        return await faceprints.add(
            Faceprint(
                person_id=person_id,
                model=model,
                embedding=vector.tolist(),
                quality=quality,
                episode_id=episode_id,
            )
        )

    async def _record_event(
        self,
        *,
        episode_id: UUID,
        cluster: str,
        action: str,
        person_id: UUID | None = None,
        face_track_id: UUID | None = None,
        from_cluster: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> MatchEvent:
        """Append one audit row in the caller's transaction.

        The payload only carries ids, cluster names, booleans, scores and moved
        turn ids: never embeddings, voiceprints or face images.
        """

        return await self._uow.repo(MatchEventRepository).add(
            MatchEvent(
                episode_id=episode_id,
                cluster=cluster,
                action=action,
                person_id=person_id,
                face_track_id=face_track_id,
                from_cluster=from_cluster,
                payload=payload or {},
            )
        )

    async def _require_known_cluster(self, episode_id: UUID, cluster: str) -> None:
        turns = await self._uow.repo(SpeakerTurnRepository).list_for_episode(
            episode_id
        )
        matches = await self._uow.repo(PersonMatchRepository).list_for_episode(
            episode_id
        )
        known = {turn.cluster for turn in turns}
        known.update(match.cluster for match in matches)
        if cluster not in known:
            raise InvalidOperationError(
                f"cluster {cluster!r} has no speaker turns in this episode"
            )

    async def _voiceprint_entries(self, episode_id: UUID) -> list[dict[str, Any]]:
        episode = await self.require_episode(episode_id)
        sources = await self._uow.repo(SourceRepository).list_for_episode(
            episode_id
        )
        prefix = await resolve_workspace_prefix(self._store, episode, sources)
        entries = await load_voiceprint_entries_from_store(self._store, prefix)
        if entries is None:
            raise InvalidOperationError(
                "analysis/voiceprints.json is missing; run embed_voices first"
            )
        return entries


def _face_assignment_snapshot(
    row: FaceIdentityMatch | None,
) -> dict[str, Any] | None:
    """A small, non-biometric snapshot of one face assignment row."""

    if row is None:
        return None
    return {
        "person_id": str(row.person_id) if row.person_id is not None else None,
        "confirmed": bool(row.confirmed),
    }


def _match_snapshot(match: PersonMatch | None) -> dict[str, Any] | None:
    """A small, non-biometric snapshot of one match row for the audit payload."""

    if match is None:
        return None
    return {
        "cluster": match.cluster,
        "person_id": str(match.person_id) if match.person_id is not None else None,
        "face_track_id": (
            str(match.face_track_id) if match.face_track_id is not None else None
        ),
        "score": float(match.score),
        "margin": float(match.margin),
        "method": match.method,
        "confirmed": bool(match.confirmed),
    }


_RETRYABLE_SQLSTATES = {"40P01", "40001"}


def _is_retryable(exc: DBAPIError) -> bool:
    """True for unique violations, deadlocks and serialization failures."""

    if isinstance(exc, IntegrityError):
        return True
    return getattr(exc.orig, "sqlstate", None) in _RETRYABLE_SQLSTATES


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


def _normalised_vector(raw: Any, cluster: str) -> list[float]:
    if not isinstance(raw, list) or not raw:
        raise InvalidOperationError(
            f"voiceprint for cluster {cluster!r} has no vector; run "
            "embed_voices first"
        )
    try:
        vector = [float(value) for value in raw]
    except (TypeError, ValueError) as exc:
        raise InvalidOperationError(
            f"voiceprint for cluster {cluster!r} contains a non-numeric value; "
            "re-run embed_voices"
        ) from exc
    norm = math.sqrt(sum(value * value for value in vector))
    if not math.isfinite(norm) or norm == 0.0:
        raise InvalidOperationError(
            f"voiceprint for cluster {cluster!r} is a zero vector; re-run "
            "embed_voices"
        )
    return [value / norm for value in vector]


def _quality(raw: Any) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return 0.0
    return min(1.0, max(0.0, float(raw)))


async def _noop_progress(_value: float, _message: str) -> None:
    return None


__all__ = [
    "FACE_PRINT_DEDUPE_COSINE",
    "FaceClusterOverview",
    "FaceClusterSuggestion",
    "FaceClustersOverview",
    "MatchOverview",
    "MatchService",
    "SplitResult",
]
