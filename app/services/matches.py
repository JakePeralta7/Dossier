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
from typing import Any
from uuid import UUID

from app.config import settings
from app.models.episode import Episode
from app.models.face_track import FaceTrack
from app.models.faceprint import Faceprint
from app.models.match_event import MatchEvent
from app.models.person_match import PersonMatch
from app.models.seat import Seat
from app.models.speaker_turn import SpeakerTurn
from app.models.voiceprint import Voiceprint
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import BaseService
from app.services.face_clusters import (
    FaceClusterTrack,
)
from app.services.labels import LabelExportResult, LabelService, Progress
from app.services.match_auto import MatchAuto
from app.services.match_dtos import (
    AutoAssignFit,
    AutoAssignRun,
    CarryoverConfirmResult,
    CarryoverPreview,
    CarryoverSelection,
    DerivedSeat,
    DerivedSeatRemoved,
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
from app.services.match_reads import MatchReads, _FaceGrouping
from app.services.match_reads import (
    missing_evidence as missing_evidence,
)
from app.services.match_seats import MatchSeats
from app.services.match_write import MatchWrite
from app.storage import datasets_store
from app.storage.base import ObjectStore

logger = logging.getLogger("dossier.matches")

# A stored Faceprint this close (cosine) to a new sample is the same face; the
# higher-quality vector wins. Not configurable: the dedupe rule is a property of
# the data model, not an operator preference.
FACE_PRINT_DEDUPE_COSINE = 0.90

# Seat-cascade episode enumeration: page size mirrors the repository
# default; the cap (100 pages = 10,000 episodes) bounds the loop
# provably and fails loudly instead of truncating the desired set.
_SHOW_EPISODE_PAGE_SIZE = 100
_SHOW_EPISODE_MAX_PAGES = 100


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
        self._write = MatchWrite(self)
        self._mic = MatchMic(self)
        self._face = MatchFace(self)
        self._auto = MatchAuto(self)
        self._seats = MatchSeats(self)
        self._enroll_stage = MatchEnroll(
            uow,
            reads=self._reads,
            require_known_cluster=self._write._require_known_cluster,
            voiceprint_entries=self._write._voiceprint_entries,
        )

    # -- patched-constant seams -------------------------------------------
    @property
    def _face_print_dedupe_cosine(self) -> float:
        return FACE_PRINT_DEDUPE_COSINE

    @property
    def _show_episode_page_size(self) -> int:
        return _SHOW_EPISODE_PAGE_SIZE

    @property
    def _show_episode_max_pages(self) -> int:
        return _SHOW_EPISODE_MAX_PAGES

    async def _refresh_speaker_audit(self, episode_id: UUID) -> None:
        return await self._write._refresh_speaker_audit(episode_id)

    async def _refresh_speaker_resolution(self, episode_id: UUID) -> None:
        return await self._write._refresh_speaker_resolution(episode_id)

    async def _refresh_attribution(self, episode_id: UUID) -> None:
        return await self._write._refresh_attribution(episode_id)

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

    async def _mic_cluster_by_person(self, episode_id: UUID) -> dict[UUID, str]:
        return await self._face._mic_cluster_by_person(episode_id)

    async def seed_proposals(self, episode_id: UUID) -> list[SeedProposal]:
        return await self._face.seed_proposals(episode_id)

    async def _enrolled_centroids(
        self, show_id: UUID
    ) -> dict[UUID, tuple[str, tuple[float, ...] | None]]:
        return await self._face._enrolled_centroids(show_id)

    async def fit_auto_assign_thresholds(self, episode_id: UUID) -> AutoAssignFit:
        return await self._auto.fit_auto_assign_thresholds(episode_id)

    async def auto_assign_faces(self, episode_id: UUID) -> AutoAssignRun:
        return await self._auto.auto_assign_faces(episode_id)

    def _desired_seats_from_grouping(
        self, grouping: _FaceGrouping
    ) -> dict[tuple[UUID, str], tuple[float, float, float, int]]:
        return self._seats._desired_seats_from_grouping(grouping)

    async def _all_show_episodes(self, show_id: UUID) -> list[Episode]:
        return await self._seats._all_show_episodes(show_id)

    async def _apply_derived_seats(
        self, episode: Episode, grouping: _FaceGrouping
    ) -> tuple[tuple[DerivedSeat, ...], tuple[DerivedSeatRemoved, ...]]:
        return await self._seats._apply_derived_seats(episode, grouping)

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

    def _group_by_key(self, grouping: _FaceGrouping, key: str) -> tuple[FaceClusterTrack, ...]:
        return self._write._group_by_key(grouping, key)

    @staticmethod
    def _group_containing(grouping: _FaceGrouping, track_id: UUID) -> tuple[FaceClusterTrack, ...]:
        return MatchWrite._group_containing(grouping, track_id)

    @staticmethod
    def _representative(group: tuple[FaceClusterTrack, ...]) -> FaceClusterTrack:
        return MatchReads._representative(group)

    def _cluster_overview(
        self,
        grouping: _FaceGrouping,
        group: tuple[FaceClusterTrack, ...],
    ) -> FaceClusterOverview:
        return self._reads._cluster_overview(grouping, group)

    def _face_overview(self, grouping: _FaceGrouping) -> FaceClustersOverview:
        return self._reads._face_overview(grouping)

    async def _face_grouping(self, episode: Episode) -> _FaceGrouping:
        return await self._reads._face_grouping(episode)

    def _face_suggestions(
        self,
        groups: tuple[tuple[str, tuple[FaceClusterTrack, ...]], ...],
        seats: list[Seat],
        turns: list[SpeakerTurn],
        people_names: dict[UUID, str],
        *,
        t_min: float,
    ) -> tuple[FaceClusterSuggestion, ...]:
        return self._reads._face_suggestions(groups, seats, turns, people_names, t_min=t_min)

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

    async def _lock_episode(self, episode_id: UUID) -> Episode:
        return await self._write._lock_episode(episode_id)

    async def _carryover_template(self, episode: Episode) -> Episode | None:
        return await self._write._carryover_template(episode)

    async def _sync_faceprint(
        self, *, person_id: UUID, episode_id: UUID, track: FaceTrack
    ) -> Faceprint | None:
        return await self._write._sync_faceprint(
            person_id=person_id, episode_id=episode_id, track=track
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
        return await self._write._record_event(
            episode_id=episode_id,
            cluster=cluster,
            action=action,
            person_id=person_id,
            face_track_id=face_track_id,
            from_cluster=from_cluster,
            payload=payload,
        )

    async def _require_known_cluster(self, episode_id: UUID, cluster: str) -> None:
        return await self._write._require_known_cluster(episode_id, cluster)

    async def _voiceprint_entries(self, episode_id: UUID) -> list[dict[str, Any]]:
        return await self._write._voiceprint_entries(episode_id)


__all__ = [
    "FACE_PRINT_DEDUPE_COSINE",
    "FaceClusterOverview",
    "FaceClusterSuggestion",
    "FaceClustersOverview",
    "MatchOverview",
    "MatchService",
    "SplitResult",
]
