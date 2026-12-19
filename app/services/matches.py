"""Mapping use cases: cluster overview, human confirmation and enrollment.

``person_match`` is the boundary between a model guess and ground truth. Only a
row with ``confirmed`` set may reach :mod:`app.services.labels`. A confirmed
row always names a person, belongs to the episode's show and may reference a
face track from the same episode; anything else is a domain error, never a raw
database failure.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from uuid import UUID

from app.config import settings
from app.models.episode import Episode
from app.models.person_match import PersonMatch
from app.models.voiceprint import Voiceprint
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import BaseService
from app.services.labels import LabelExportResult, LabelService, Progress
from app.services.match_auto import MatchAuto
from app.services.match_dtos import (
    AutoAssignFit,
    AutoAssignRun,
    CarryoverConfirmResult,
    CarryoverPreview,
    CarryoverSelection,
    DeriveSeatsResult,
    EnrollExemplarResult,
    FaceClusterOverview,
    FaceClustersOverview,
    FaceClusterSuggestion,
    MatchOverview,
    SeedProposal,
    SplitResult,
)
from app.services.match_enroll import MatchEnroll
from app.services.match_face import MatchFace
from app.services.match_mic import MatchMic
from app.services.match_reads import MatchReads
from app.services.match_reads import (
    missing_evidence as missing_evidence,
)
from app.services.match_seats import MatchSeats
from app.services.match_write import FACE_PRINT_DEDUPE_COSINE, MatchWrite
from app.storage import datasets_store
from app.storage.base import ObjectStore

logger = logging.getLogger("dossier.matches")


class MatchService(BaseService):
    """Read and write confirmed cluster-to-person mappings."""

    def __init__(
        self,
        uow: UnitOfWork,
        *,
        datasets_dir: Path | None = None,
        store: ObjectStore | None = None,
        audit_recomputer: Callable[[UUID], Awaitable[None]] | None = None,
        resolution_recomputer: Callable[[UUID], Awaitable[None]] | None = None,
    ) -> None:
        super().__init__(uow)
        self._audit_recomputer = audit_recomputer
        self._resolution_recomputer = resolution_recomputer
        self._datasets_dir = Path(settings.datasets_dir if datasets_dir is None else datasets_dir)
        self._store = datasets_store(settings, injected=store)
        self._reads = MatchReads(uow)
        self._write = MatchWrite(
            uow,
            store=self._store,
            reads=self._reads,
            audit_recomputer=audit_recomputer,
            resolution_recomputer=resolution_recomputer,
        )
        self._seats = MatchSeats(uow, reads=self._reads, write=self._write)
        self._face = MatchFace(uow, reads=self._reads, write=self._write, seats=self._seats)
        self._mic = MatchMic(uow, reads=self._reads, write=self._write)
        self._auto = MatchAuto(
            uow, reads=self._reads, write=self._write, seats=self._seats, face=self._face
        )
        self._enroll_stage = MatchEnroll(
            uow,
            reads=self._reads,
            require_known_cluster=self._write._require_known_cluster,
            voiceprint_entries=self._write._voiceprint_entries,
        )

    async def require_episode(self, episode_id: UUID) -> Episode:
        return await self._reads.require_episode(episode_id)

    async def overview(self, episode_id: UUID) -> list[MatchOverview]:
        return await self._reads.overview(episode_id)

    async def unresolved(self, episode_id: UUID) -> list[str]:
        return await self._reads.unresolved(episode_id)

    async def require_cleared(self, episode_id: UUID) -> None:
        await self._reads.require_cleared(episode_id)

    async def preview_carryover(self, episode_id: UUID) -> CarryoverPreview:
        return await self._mic.preview_carryover(episode_id)

    async def confirm_carryover(
        self,
        episode_id: UUID,
        selections: Sequence[CarryoverSelection],
        *,
        attested: bool,
    ) -> CarryoverConfirmResult:
        return await self._mic.confirm_carryover(episode_id, selections, attested=attested)

    async def upsert(
        self,
        episode_id: UUID,
        cluster: str,
        *,
        person_id: UUID | None = None,
        face_track_id: UUID | None = None,
        confirmed: bool = False,
    ) -> PersonMatch:
        return await self._mic.upsert(
            episode_id,
            cluster,
            person_id=person_id,
            face_track_id=face_track_id,
            confirmed=confirmed,
        )

    async def merge_clusters(self, episode_id: UUID, from_cluster: str, into_cluster: str) -> int:
        return await self._mic.merge_clusters(episode_id, from_cluster, into_cluster)

    async def unconfirm(self, episode_id: UUID, cluster: str) -> PersonMatch:
        return await self._mic.unconfirm(episode_id, cluster)

    async def split_cluster(
        self,
        episode_id: UUID,
        cluster: str,
        turn_ids: list[UUID],
        new_cluster: str | None = None,
    ) -> SplitResult:
        return await self._mic.split_cluster(episode_id, cluster, turn_ids, new_cluster)

    async def face_clusters(self, episode_id: UUID) -> FaceClustersOverview:
        return await self._reads.face_clusters(episode_id)

    async def assign_face_cluster(
        self,
        episode_id: UUID,
        cluster_key: str,
        *,
        person_id: UUID | None = None,
        confirmed: bool = False,
    ) -> FaceClusterOverview:
        return await self._face.assign_face_cluster(
            episode_id, cluster_key, person_id=person_id, confirmed=confirmed
        )

    async def enrol_face_exemplar(
        self, episode_id: UUID, cluster_key: str, *, person_id: UUID
    ) -> EnrollExemplarResult:
        return await self._face.enrol_face_exemplar(episode_id, cluster_key, person_id=person_id)

    async def seed_proposals(self, episode_id: UUID) -> list[SeedProposal]:
        return await self._face.seed_proposals(episode_id)

    async def fit_auto_assign_thresholds(self, episode_id: UUID) -> AutoAssignFit:
        return await self._auto.fit_auto_assign_thresholds(episode_id)

    async def auto_assign_faces(self, episode_id: UUID) -> AutoAssignRun:
        return await self._auto.auto_assign_faces(episode_id)

    async def derive_seats(self, episode_id: UUID) -> DeriveSeatsResult:
        return await self._seats.derive_seats(episode_id)

    async def merge_face_clusters(
        self, episode_id: UUID, from_key: str, into_key: str
    ) -> FaceClusterOverview:
        return await self._face.merge_face_clusters(episode_id, from_key, into_key)

    async def split_face_cluster(
        self, episode_id: UUID, cluster_key: str, track_ids: list[UUID]
    ) -> FaceClusterOverview:
        return await self._face.split_face_cluster(episode_id, cluster_key, track_ids)

    async def set_face_track_excluded(
        self, episode_id: UUID, face_track_id: UUID, excluded: bool
    ) -> FaceClustersOverview:
        return await self._face.set_face_track_excluded(episode_id, face_track_id, excluded)

    async def enroll(
        self,
        person_id: UUID,
        episode_id: UUID,
        cluster: str,
        *,
        progress: Progress | None = None,
    ) -> Voiceprint:
        return await self._enroll_stage.enroll(person_id, episode_id, cluster, progress=progress)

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


__all__ = [
    "FACE_PRINT_DEDUPE_COSINE",
    "FaceClusterOverview",
    "FaceClusterSuggestion",
    "FaceClustersOverview",
    "MatchOverview",
    "MatchService",
    "SplitResult",
]
