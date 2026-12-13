"""Face track, speaker turn and person match queries."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from uuid import UUID

from sqlalchemy import delete, select, text

from app.models.face_identity_match import FaceIdentityMatch
from app.models.face_track import FaceTrack
from app.models.person import Person
from app.models.person_match import PersonMatch
from app.models.speaker_audit import EpisodeSpeakerAudit
from app.models.speaker_evidence import TurnSpeakerEvidence
from app.models.speaker_turn import SpeakerTurn
from app.repositories.base import BaseRepository
from app.repositories.registry import register_repository


@register_repository(FaceTrack)
class FaceTrackRepository(BaseRepository[FaceTrack]):
    model = FaceTrack

    def _order_by(self) -> Sequence[Any]:
        return (FaceTrack.start_s, FaceTrack.id)

    async def list_for_episode(self, episode_id: UUID) -> list[FaceTrack]:
        stmt = (
            self._select()
            .where(FaceTrack.episode_id == episode_id)
            .order_by(*self._order_by())
        )
        return list((await self._session.scalars(stmt)).all())

    async def delete_for_sources(
        self, episode_id: UUID, source_ids: Sequence[UUID]
    ) -> None:
        """Drop the previous tracks for the sources a detection run covers."""

        if not source_ids:
            return
        await self._session.execute(
            delete(FaceTrack).where(
                FaceTrack.episode_id == episode_id,
                FaceTrack.source_id.in_(list(source_ids)),
            )
        )

    async def nearest(
        self, episode_id: UUID, query: Sequence[float], *, limit: int = 40
    ) -> list[FaceTrack]:
        # pgvector applies the filter after the HNSW scan; iterative scans keep
        # a narrow filter from returning fewer than ``limit`` neighbours.
        await self._session.execute(text("SET LOCAL hnsw.ef_search = 100"))
        await self._session.execute(
            text("SET LOCAL hnsw.iterative_scan = strict_order")
        )
        stmt = (
            self._select()
            .where(
                FaceTrack.episode_id == episode_id,
                FaceTrack.embedding.is_not(None),
            )
            .order_by(FaceTrack.embedding.cosine_distance(list(query)))
            .limit(limit)
        )
        return list((await self._session.scalars(stmt)).all())


@register_repository(SpeakerTurn)
class SpeakerTurnRepository(BaseRepository[SpeakerTurn]):
    model = SpeakerTurn

    def _order_by(self) -> Sequence[Any]:
        return (SpeakerTurn.start_s, SpeakerTurn.id)

    async def list_for_episode(self, episode_id: UUID) -> list[SpeakerTurn]:
        stmt = (
            self._select()
            .where(SpeakerTurn.episode_id == episode_id)
            .order_by(*self._order_by())
        )
        return list((await self._session.scalars(stmt)).all())

    async def delete_for_episode(self, episode_id: UUID) -> None:
        await self._session.execute(
            delete(SpeakerTurn).where(SpeakerTurn.episode_id == episode_id)
        )


@register_repository(FaceIdentityMatch)
class FaceIdentityMatchRepository(BaseRepository[FaceIdentityMatch]):
    model = FaceIdentityMatch

    def _order_by(self) -> Sequence[Any]:
        return (FaceIdentityMatch.face_track_id, FaceIdentityMatch.id)

    async def list_for_episode(self, episode_id: UUID) -> list[FaceIdentityMatch]:
        stmt = (
            self._select()
            .where(FaceIdentityMatch.episode_id == episode_id)
            .order_by(*self._order_by())
        )
        return list((await self._session.scalars(stmt)).all())

    async def for_track(self, face_track_id: UUID) -> FaceIdentityMatch | None:
        stmt = self._select().where(
            FaceIdentityMatch.face_track_id == face_track_id
        )
        return await self._session.scalar(stmt)


@register_repository(PersonMatch)
class PersonMatchRepository(BaseRepository[PersonMatch]):
    model = PersonMatch

    def _order_by(self) -> Sequence[Any]:
        return (PersonMatch.cluster, PersonMatch.id)

    async def list_for_episode(self, episode_id: UUID) -> list[PersonMatch]:
        stmt = (
            self._select()
            .where(PersonMatch.episode_id == episode_id)
            .order_by(*self._order_by())
        )
        return list((await self._session.scalars(stmt)).all())

    async def for_cluster(
        self, episode_id: UUID, cluster: str
    ) -> PersonMatch | None:
        stmt = self._select().where(
            PersonMatch.episode_id == episode_id,
            PersonMatch.cluster == cluster,
        )
        return await self._session.scalar(stmt)


@register_repository(EpisodeSpeakerAudit)
class EpisodeSpeakerAuditRepository(BaseRepository[EpisodeSpeakerAudit]):
    model = EpisodeSpeakerAudit

    def _order_by(self) -> Sequence[Any]:
        return (EpisodeSpeakerAudit.person_id, EpisodeSpeakerAudit.id)

    async def list_for_episode(self, episode_id: UUID) -> list[EpisodeSpeakerAudit]:
        stmt = (
            self._select()
            .where(EpisodeSpeakerAudit.episode_id == episode_id)
            .order_by(*self._order_by())
        )
        return list((await self._session.scalars(stmt)).all())

    async def delete_for_episode(self, episode_id: UUID) -> None:
        await self._session.execute(
            delete(EpisodeSpeakerAudit).where(
                EpisodeSpeakerAudit.episode_id == episode_id
            )
        )

    async def list_for_episode_detailed(
        self, episode_id: UUID
    ) -> list[tuple[EpisodeSpeakerAudit, str]]:
        """Audit rows with person names, ordered by name for display."""

        stmt = (
            select(EpisodeSpeakerAudit, Person.name)
            .join(Person, Person.id == EpisodeSpeakerAudit.person_id)
            .where(EpisodeSpeakerAudit.episode_id == episode_id)
            .order_by(Person.name, EpisodeSpeakerAudit.id)
        )
        rows = (await self._session.execute(stmt)).all()
        return [(row[0], row[1]) for row in rows]


@register_repository(TurnSpeakerEvidence)
class TurnSpeakerEvidenceRepository(BaseRepository[TurnSpeakerEvidence]):
    model = TurnSpeakerEvidence

    def _order_by(self) -> Sequence[Any]:
        return (TurnSpeakerEvidence.resolved_at, TurnSpeakerEvidence.id)

    async def list_for_episode(self, episode_id: UUID) -> list[TurnSpeakerEvidence]:
        stmt = (
            self._select()
            .where(TurnSpeakerEvidence.episode_id == episode_id)
            .order_by(*self._order_by())
        )
        return list((await self._session.scalars(stmt)).all())

    async def list_for_turns(
        self, turn_ids: Sequence[UUID]
    ) -> list[TurnSpeakerEvidence]:
        if not turn_ids:
            return []
        stmt = (
            self._select()
            .where(TurnSpeakerEvidence.turn_id.in_(list(turn_ids)))
            .order_by(*self._order_by())
        )
        return list((await self._session.scalars(stmt)).all())

    async def manual_for_turns(
        self, turn_ids: Sequence[UUID]
    ) -> dict[UUID, TurnSpeakerEvidence]:
        """The operator-owned manual row per turn (at most one exists)."""

        rows = await self.list_for_turns(turn_ids)
        return {row.turn_id: row for row in rows if row.kind == "manual"}

    async def delete_auto_for_episode(self, episode_id: UUID) -> None:
        """Drop every non-manual evidence row for an episode.

        Re-resolution regenerates the auto trail from scratch; manual
        operator rows survive by construction.
        """

        await self._session.execute(
            delete(TurnSpeakerEvidence).where(
                TurnSpeakerEvidence.episode_id == episode_id,
                TurnSpeakerEvidence.kind != "manual",
            )
        )

    async def delete_manual_for_turn(self, turn_id: UUID) -> None:
        await self._session.execute(
            delete(TurnSpeakerEvidence).where(
                TurnSpeakerEvidence.turn_id == turn_id,
                TurnSpeakerEvidence.kind == "manual",
            )
        )