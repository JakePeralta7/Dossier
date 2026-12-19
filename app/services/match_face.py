"""Face cluster writes for MatchService: assign, enrol, seed, merge/split/exclude.

Stage collaborator of the MatchService facade (app.services.matches).
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Sequence
from typing import Any, cast
from uuid import UUID, uuid4

from app.config import settings
from app.core.exceptions import (
    InvalidOperationError,
)
from app.models.face_identity_match import FaceIdentityMatch
from app.models.face_track import FaceTrack
from app.models.person import Person
from app.repositories.person import (
    FaceprintRepository,
    PersonRepository,
)
from app.repositories.track import (
    FaceIdentityMatchRepository,
    PersonMatchRepository,
    SpeakerTurnRepository,
)
from app.repositories.unit_of_work import UnitOfWork
from app.services.face_clusters import (
    FaceClusterTrack,
    cannot_link,
)
from app.services.face_scoring import (
    centroid,
    mic_lift,
)
from app.services.identity import face_provenance_accepted
from app.services.match_dtos import (
    EnrollExemplarResult,
    FaceClusterOverview,
    FaceClustersOverview,
    SeedCandidate,
    SeedProposal,
)
from app.services.match_reads import MatchReads
from app.services.match_reads import (
    missing_evidence as missing_evidence,
)
from app.services.match_seats import MatchSeats
from app.services.match_write import MatchWrite, _face_assignment_snapshot

logger = logging.getLogger("dossier.matches")


class MatchFace:
    """Stage collaborator of MatchService."""

    def __init__(
        self,
        uow: UnitOfWork,
        *,
        reads: MatchReads,
        write: MatchWrite,
        seats: MatchSeats,
    ) -> None:
        self._uow = uow
        self._reads = reads
        self._write = write
        self._seats = seats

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
        async with (
            self._write.conflict_on_retryable(
                f"face cluster {key!r} was updated concurrently; retry the operation"
            ),
            self._uow.transaction(),
        ):
            episode = await self._write._lock_episode(episode_id)
            grouping = await self._reads._face_grouping(episode)
            group = self._write._group_by_key(grouping, key)

            person = None
            if person_id is not None:
                person = await self._uow.repository(Person).require(person_id)
                if person.show_id != episode.show_id:
                    raise InvalidOperationError("the person belongs to a different show")
            if confirmed and person is None:
                raise InvalidOperationError(
                    "a face cluster must name a person before it can be confirmed"
                )

            before = {
                str(track.id): _face_assignment_snapshot(grouping.assignments.get(track.id))
                for track in group
            }
            for track in group:
                row = grouping.assignments.get(track.id)
                if row is None:
                    row = await assignments.add(
                        FaceIdentityMatch(episode_id=episode_id, face_track_id=track.id)
                    )
                    grouping.assignments[track.id] = row
                row.person_id = person.id if person is not None else None
                row.confirmed = bool(confirmed)
            await self._uow.session.flush()

            representative = grouping.track_rows[self._reads._representative(group).id]
            if (
                confirmed
                and person is not None
                and settings.face_embed_backend
                and representative.embedding is not None
            ):
                await self._write._sync_faceprint(
                    person_id=person.id,
                    episode_id=episode_id,
                    track=representative,
                )
            await self._write._record_event(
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
            refreshed = await self._reads._face_grouping(episode)
            await self._seats._apply_derived_seats(episode, refreshed)
            result = self._reads._cluster_overview(
                refreshed, self._write._group_by_key(refreshed, key)
            )

        await self._write._refresh_speaker_resolution(episode_id)
        return result

    async def enrol_face_exemplar(
        self, episode_id: UUID, cluster_key: str, *, person_id: UUID
    ) -> EnrollExemplarResult:
        """Enrol one cluster as a person's face exemplar (seed).

        The operator asserts this cluster is the person: every member track
        is confirmed to them and a faceprint is synced from the cluster's
        representative track through the same pooled embedding
        ``embed_faces`` produced and the same dedupe rule a manual confirm
        uses (one sample per person/model/episode; a stored sample at
        cosine >= 0.90 is the same face). Re-enrolling the same
        cluster/person therefore creates no duplicate faceprint. A cluster
        without a provenance-accepted embedding cannot enrol: run
        ``embed_faces`` first. Auto-assigned clusters are never enrolled by
        this path, so a seed can never trivially re-match itself.
        """

        key = cluster_key.strip()
        if not key:
            raise InvalidOperationError("face cluster key must not be empty")
        if not settings.face_embed_backend:
            raise InvalidOperationError(
                "face identity is not enabled; set DOSSIER_FACE_EMBED_BACKEND "
                "and DOSSIER_FACE_EMBED_MODEL_PATH to enrol an exemplar"
            )
        assignments = self._uow.repo(FaceIdentityMatchRepository)
        faceprints = self._uow.repo(FaceprintRepository)
        async with (
            self._write.conflict_on_retryable(
                f"face cluster {key!r} was updated concurrently; retry the operation"
            ),
            self._uow.transaction(),
        ):
            episode = await self._write._lock_episode(episode_id)
            grouping = await self._reads._face_grouping(episode)
            group = self._write._group_by_key(grouping, key)
            person = await self._uow.repository(Person).require(person_id)
            if person.show_id != episode.show_id:
                raise InvalidOperationError("the person belongs to a different show")
            representative = grouping.track_rows[self._reads._representative(group).id]
            if representative.embedding is None or not face_provenance_accepted(
                representative.embedding_model,
                settings.face_embed_backend,
                getattr(representative, "embedding_dim", None),
            ):
                raise InvalidOperationError(
                    f"face cluster {key!r} has no usable face embedding; run embed_faces first"
                )
            before = {
                str(track.id): _face_assignment_snapshot(grouping.assignments.get(track.id))
                for track in group
            }
            model_name = str(settings.face_embed_backend or "arcface")
            existing_ids = {
                row.id for row in await faceprints.list_for_scope(person.id, model_name, episode_id)
            }
            print_row = await self._write._sync_faceprint(
                person_id=person.id, episode_id=episode_id, track=representative
            )
            if print_row is None:
                raise InvalidOperationError(
                    f"face cluster {key!r} has no usable face embedding; run embed_faces first"
                )
            created = print_row.id not in existing_ids
            for track in group:
                row = grouping.assignments.get(track.id)
                if row is None:
                    row = await assignments.add(
                        FaceIdentityMatch(episode_id=episode_id, face_track_id=track.id)
                    )
                    grouping.assignments[track.id] = row
                row.person_id = person.id
                row.confirmed = True
            await self._uow.session.flush()
            await self._write._record_event(
                episode_id=episode_id,
                cluster=key,
                action="face_confirm",
                person_id=person.id,
                face_track_id=representative.id,
                payload={
                    "before": before,
                    "after": {"person_id": str(person.id), "confirmed": True},
                    "enrol_exemplar": True,
                    "faceprint_id": str(print_row.id),
                    "faceprint_created": created,
                    "deduped": not created,
                },
            )
            refreshed = await self._reads._face_grouping(episode)
            await self._seats._apply_derived_seats(episode, refreshed)
            result = EnrollExemplarResult(
                cluster=self._reads._cluster_overview(
                    refreshed, self._write._group_by_key(refreshed, key)
                ),
                faceprint_id=print_row.id,
                faceprint_created=created,
                deduped=not created,
            )

        await self._write._refresh_speaker_resolution(episode_id)
        return result

    async def _mic_cluster_by_person(self, episode_id: UUID) -> dict[UUID, str]:
        matches = await self._uow.repo(PersonMatchRepository).list_for_episode(episode_id)
        by_person: dict[UUID, str] = {}
        for match in matches:
            if match.confirmed and match.person_id is not None and match.cluster.startswith("mic:"):
                by_person.setdefault(match.person_id, match.cluster)
        return by_person

    async def seed_proposals(self, episode_id: UUID) -> list[SeedProposal]:
        """Rank seed clusters per person by per-camera mic-timing lift.

        The proposal is advisory: it ranks clusters by how often their
        per-frame detections fall inside the person's confirmed mic turns,
        normalised against every track on the same camera. On lav-bleed
        episodes every mic is hot most of the time and lifts sit near
        zero, so the ranking carries little information; the operator
        still confirms (or picks another cluster) via enrolment.
        """

        episode = await self._reads.require_episode(episode_id)
        grouping = await self._reads._face_grouping(episode)
        turns = await self._uow.repo(SpeakerTurnRepository).list_for_episode(episode_id)
        mic_by_person = await self._mic_cluster_by_person(episode_id)
        people = await self._uow.repo(PersonRepository).list_by_show(episode.show_id)
        all_tracks = [track for _key, group in grouping.groups for track in group]
        baseline = _samples_by_camera(all_tracks)
        intervals_by_mic: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for turn in turns:
            intervals_by_mic[turn.cluster].append(
                (float(cast(Any, turn.start_s)), float(cast(Any, turn.end_s)))
            )
        overviews = {
            key: self._reads._cluster_overview(grouping, group) for key, group in grouping.groups
        }
        proposals: list[SeedProposal] = []
        for person in people:
            mic_cluster = mic_by_person.get(person.id)
            candidates: list[SeedCandidate] = []
            if mic_cluster is not None:
                intervals = intervals_by_mic.get(mic_cluster, [])
                for key, group in grouping.groups:
                    samples = _samples_by_camera(group)
                    lift = mic_lift(samples, baseline, intervals)
                    total = sum(len(values) for values in samples.values())
                    overview = overviews[key]
                    candidates.append(
                        SeedCandidate(
                            cluster_key=key,
                            mic_lift=round(lift, 4) if lift is not None else None,
                            samples=total,
                            assigned_person_id=overview.person_id,
                            assigned_person_name=overview.person_name,
                        )
                    )
                candidates.sort(
                    key=lambda c: (
                        -(c.mic_lift if c.mic_lift is not None else -1.0),
                        -c.samples,
                        c.cluster_key,
                    )
                )
                candidates = candidates[:3]
            proposals.append(
                SeedProposal(
                    person_id=person.id,
                    person_name=str(person.name),
                    mic_cluster=mic_cluster,
                    candidates=tuple(candidates),
                )
            )
        proposals.sort(key=lambda p: (p.person_name, str(p.person_id)))
        return proposals

    async def _enrolled_centroids(
        self, show_id: UUID
    ) -> dict[UUID, tuple[str, tuple[float, ...] | None]]:
        """Per-person faceprint centroids for the configured embed model."""
        backend = settings.face_embed_backend
        if not backend:
            return {}
        rows = await self._uow.repo(FaceprintRepository).list_for_show(show_id, backend)
        by_person: dict[UUID, tuple[str, list[list[float]]]] = {}
        for person_id, person_name, embedding in rows:
            _name, samples = by_person.setdefault(person_id, (str(person_name), []))
            samples.append(embedding)
        return {
            person_id: (name, centroid(samples)) for person_id, (name, samples) in by_person.items()
        }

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
        async with (
            self._write.conflict_on_retryable(
                "the face clusters were updated concurrently; retry the operation"
            ),
            self._uow.transaction(),
        ):
            episode = await self._write._lock_episode(episode_id)
            grouping = await self._reads._face_grouping(episode)
            source_group = self._write._group_by_key(grouping, source_key)
            target_group = self._write._group_by_key(grouping, target_key)
            if any(cannot_link(left, right) for left in source_group for right in target_group):
                raise InvalidOperationError(
                    "these face clusters share a frame; they cannot be one face"
                )
            label = next(
                (track.operator_cluster for track in target_group if track.operator_cluster),
                f"op-{uuid4().hex[:12]}",
            )
            for track in (*source_group, *target_group):
                grouping.track_rows[track.id].operator_cluster = label
            await self._uow.session.flush()
            await self._write._record_event(
                episode_id=episode_id,
                cluster=target_key,
                action="face_merge",
                face_track_id=self._reads._representative(target_group).id,
                from_cluster=source_key,
                payload={"track_ids": [str(track.id) for track in (*source_group, *target_group)]},
            )
            refreshed = await self._reads._face_grouping(episode)
            merged = self._write._group_containing(
                refreshed, self._reads._representative(target_group).id
            )
            result = self._reads._cluster_overview(refreshed, merged)

        await self._write._refresh_speaker_resolution(episode_id)
        return result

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
        async with (
            self._write.conflict_on_retryable(
                "the face cluster was updated concurrently; retry the operation"
            ),
            self._uow.transaction(),
        ):
            episode = await self._write._lock_episode(episode_id)
            grouping = await self._reads._face_grouping(episode)
            group = self._write._group_by_key(grouping, key)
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
            await self._write._record_event(
                episode_id=episode_id,
                cluster=key,
                action="face_split",
                face_track_id=ordered[0],
                payload={"track_ids": [str(track_id) for track_id in ordered]},
            )
            refreshed = await self._reads._face_grouping(episode)
            subset = self._write._group_containing(refreshed, ordered[0])
            result = self._reads._cluster_overview(refreshed, subset)

        await self._write._refresh_speaker_resolution(episode_id)
        return result

    async def set_face_track_excluded(
        self, episode_id: UUID, face_track_id: UUID, excluded: bool
    ) -> FaceClustersOverview:
        """Exclude (phantom) or re-include one face track in this episode."""

        async with (
            self._write.conflict_on_retryable(
                "the face track was updated concurrently; retry the operation"
            ),
            self._uow.transaction(),
        ):
            episode = await self._write._lock_episode(episode_id)
            track = await self._uow.repository(FaceTrack).require(face_track_id)
            if track.episode_id != episode_id:
                raise InvalidOperationError("the face track belongs to a different episode")
            track.excluded = bool(excluded)
            if excluded:
                row = await self._uow.repo(FaceIdentityMatchRepository).for_track(face_track_id)
                if row is not None:
                    await self._uow.session.delete(row)
            await self._uow.session.flush()
            await self._write._record_event(
                episode_id=episode_id,
                cluster=track.cluster,
                action="face_exclude" if excluded else "face_include",
                face_track_id=track.id,
                payload={},
            )
            grouping = await self._reads._face_grouping(episode)
            await self._seats._apply_derived_seats(episode, grouping)
            result = self._reads._face_overview(grouping)

        await self._write._refresh_speaker_resolution(episode_id)
        return result


def _samples_by_camera(
    tracks: Sequence[FaceClusterTrack],
) -> dict[str, list[float]]:
    """Detection timestamps of tracks grouped by camera source key."""
    by_camera: dict[str, list[float]] = defaultdict(list)
    for track in tracks:
        by_camera[track.source_key].extend(sorted(track.timestamps))
    return by_camera
