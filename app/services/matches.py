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
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast
from uuid import UUID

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
from app.models.face_track import FaceTrack
from app.models.faceprint import Faceprint
from app.models.match_event import MatchEvent
from app.models.person import Person
from app.models.person_match import PersonMatch
from app.models.speaker_turn import SpeakerTurn
from app.models.voiceprint import Voiceprint
from app.repositories.episode import EpisodeRepository, SourceRepository
from app.repositories.match_event import MatchEventRepository
from app.repositories.person import (
    FaceprintRepository,
    PersonRepository,
    VoiceprintRepository,
)
from app.repositories.track import (
    PersonMatchRepository,
    SpeakerTurnRepository,
)
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import BaseService
from app.services.identity import face_provenance_accepted
from app.services.labels import LabelExportResult, LabelService, Progress
from app.services.paths import resolve_workspace_prefix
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


@dataclass(frozen=True, slots=True)
class SplitResult:
    """The cluster a split produced and how many turns moved into it."""

    cluster: str
    moved: int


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
    if row.face_track_id is None:
        missing.append("no face track")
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
    "MatchOverview",
    "MatchService",
    "SplitResult",
]
