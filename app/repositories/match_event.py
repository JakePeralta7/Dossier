"""Match audit event queries."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from uuid import UUID

from app.models.match_event import MatchEvent
from app.repositories.base import BaseRepository
from app.repositories.registry import register_repository


@register_repository(MatchEvent)
class MatchEventRepository(BaseRepository[MatchEvent]):
    model = MatchEvent

    def _order_by(self) -> Sequence[Any]:
        return (MatchEvent.created_at, MatchEvent.id)

    async def list_for_episode(self, episode_id: UUID) -> list[MatchEvent]:
        stmt = (
            self._select()
            .where(MatchEvent.episode_id == episode_id)
            .order_by(*self._order_by())
        )
        return list((await self._session.scalars(stmt)).all())
