"""Shared write helpers for MatchService: episode lock, events, faceprints.

Stage collaborator of the MatchService facade (app.services.matches), which
owns construction and delegates here. ``_record_event`` and
``_sync_faceprint`` are only ever awaited inside the caller's transaction;
``conflict_on_retryable`` is the shared retryable-to-Conflict wrapper the
write stages wrap their lock-in-transaction body in. The face-grouping
loader stays in app.services.match_reads (live ORM rows, see there).
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any
from uuid import UUID

import numpy as np
from sqlalchemy.exc import DBAPIError, IntegrityError

from app.config import settings
from app.core.exceptions import (
    ConflictError,
    InvalidOperationError,
)
from app.models.episode import Episode
from app.models.face_identity_match import FaceIdentityMatch
from app.models.face_track import FaceTrack
from app.models.faceprint import Faceprint
from app.models.match_event import MatchEvent
from app.models.person_match import PersonMatch
from app.repositories.episode import EpisodeRepository, SourceRepository
from app.repositories.match_event import MatchEventRepository
from app.repositories.person import (
    FaceprintRepository,
)
from app.repositories.track import (
    PersonMatchRepository,
    SpeakerTurnRepository,
)
from app.repositories.unit_of_work import UnitOfWork
from app.services.face_clusters import (
    FaceClusterTrack,
)
from app.services.identity import face_provenance_accepted
from app.services.match_reads import MatchReads, _FaceGrouping
from app.services.match_reads import (
    missing_evidence as missing_evidence,
)
from app.services.paths import resolve_workspace_prefix
from app.services.voiceprints import (
    load_voiceprint_entries_from_store,
)
from app.storage.base import ObjectStore

logger = logging.getLogger("dossier.matches")

# A stored Faceprint this close (cosine) to a new sample is the same face; the
# higher-quality vector wins. Not configurable: the dedupe rule is a property of
# the data model, not an operator preference.
FACE_PRINT_DEDUPE_COSINE = 0.90


class MatchWrite:
    """Stage collaborator of MatchService."""

    def __init__(
        self,
        uow: UnitOfWork,
        *,
        store: ObjectStore,
        reads: MatchReads,
        audit_recomputer: Callable[[UUID], Awaitable[None]] | None = None,
        resolution_recomputer: Callable[[UUID], Awaitable[None]] | None = None,
    ) -> None:
        self._uow = uow
        self._store = store
        self._reads = reads
        self._audit_recomputer = audit_recomputer
        self._resolution_recomputer = resolution_recomputer

    @asynccontextmanager
    async def conflict_on_retryable(self, message: str) -> AsyncIterator[None]:
        """Retryable DB errors become Conflict; anything else propagates."""

        try:
            yield
        except DBAPIError as exc:
            if not _is_retryable(exc):
                raise
            raise ConflictError(message) from exc

    async def _refresh_speaker_audit(self, episode_id: UUID) -> None:
        # Post-commit speaker-audit recompute after any attribution
        # change. The hook does audio work (per-mic VAD) outside the
        # confirmation transaction; when no hook is wired (direct
        # service construction in tests/tasks) rows simply stay until
        # the next diarize or wired confirmation. A failure here must
        # not fail the confirmation that already committed: log it and
        # let the next trigger recompute idempotently.
        if self._audit_recomputer is None:
            return
        try:
            await self._audit_recomputer(episode_id)
        except Exception:
            logger.exception("speaker audit recompute failed for episode %s", episode_id)

    async def _refresh_speaker_resolution(self, episode_id: UUID) -> None:
        # Post-commit resolution recompute after any attribution change
        # (voice matches move the mic step; face assignments move the
        # face-voice/ASD steps). Same boundary as the audit hook: a
        # failure logs and leaves the previous materialised attribution
        # in place for the next trigger to recompute idempotently.
        if self._resolution_recomputer is None:
            return
        try:
            await self._resolution_recomputer(episode_id)
        except Exception:
            logger.exception("speaker resolution recompute failed for episode %s", episode_id)

    async def _refresh_attribution(self, episode_id: UUID) -> None:
        await self._refresh_speaker_audit(episode_id)
        await self._refresh_speaker_resolution(episode_id)

    def _group_by_key(self, grouping: _FaceGrouping, key: str) -> tuple[FaceClusterTrack, ...]:
        for group_key, group in grouping.groups:
            if group_key == key:
                return group
        raise InvalidOperationError(f"face cluster {key!r} does not exist")

    @staticmethod
    def _group_containing(grouping: _FaceGrouping, track_id: UUID) -> tuple[FaceClusterTrack, ...]:
        for _key, group in grouping.groups:
            if any(track.id == track_id for track in group):
                return group
        raise InvalidOperationError("face track is not in any face cluster")

    async def _lock_episode(self, episode_id: UUID) -> Episode:
        """Take the per-episode write lock before reading match rows."""

        return await self._uow.repo(EpisodeRepository).lock(episode_id)

    async def _carryover_template(self, episode: Episode) -> Episode | None:
        """The latest earlier episode of this show by creation order, if any.

        Ordering is ``(created_at, id)`` -- the rollup order -- so episodes
        stamped inside one transaction still have a deterministic predecessor.
        The episode itself is excluded: a template is always a prior episode.
        """

        episodes = await self._uow.repo(EpisodeRepository).list_all_for_rollup(episode.show_id)
        own_key = (episode.created_at, episode.id)
        priors = [item for item in episodes if (item.created_at, item.id) < own_key]
        return priors[-1] if priors else None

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
            logger.warning("not storing a faceprint for track %s: zero embedding", track.id)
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
                float(np.dot(vector, candidate)) / candidate_norm if candidate_norm > 0.0 else 0.0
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
        turns = await self._uow.repo(SpeakerTurnRepository).list_for_episode(episode_id)
        matches = await self._uow.repo(PersonMatchRepository).list_for_episode(episode_id)
        known = {turn.cluster for turn in turns}
        known.update(match.cluster for match in matches)
        if cluster not in known:
            raise InvalidOperationError(f"cluster {cluster!r} has no speaker turns in this episode")

    async def _voiceprint_entries(self, episode_id: UUID) -> list[dict[str, Any]]:
        episode = await self._reads.require_episode(episode_id)
        sources = await self._uow.repo(SourceRepository).list_for_episode(episode_id)
        prefix = await resolve_workspace_prefix(self._store, episode, sources)
        entries = await load_voiceprint_entries_from_store(self._store, prefix)
        if entries is None:
            raise InvalidOperationError(
                "analysis/voiceprints.json is missing; run embed_voices first"
            )
        return entries


_RETRYABLE_SQLSTATES = {"40P01", "40001"}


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
        "face_track_id": (str(match.face_track_id) if match.face_track_id is not None else None),
        "score": float(match.score),
        "margin": float(match.margin),
        "method": match.method,
        "confirmed": bool(match.confirmed),
    }


def _is_retryable(exc: DBAPIError) -> bool:
    """True for unique violations, deadlocks and serialization failures."""

    if isinstance(exc, IntegrityError):
        return True
    return getattr(exc.orig, "sqlstate", None) in _RETRYABLE_SQLSTATES
