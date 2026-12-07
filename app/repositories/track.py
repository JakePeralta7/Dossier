"""Face track, speaker turn and person match queries."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from uuid import UUID

from sqlalchemy import text

from app.models.face_track import FaceTrack
from app.models.person_match import PersonMatch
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
