"""Label queries."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from uuid import UUID

from app.models.label import Label
from app.repositories.base import BaseRepository
from app.repositories.registry import register_repository


@register_repository(Label)
class LabelRepository(BaseRepository[Label]):
    model = Label

    def _order_by(self) -> Sequence[Any]:
        return (Label.start_s, Label.id)

    async def list_for_episode(self, episode_id: UUID) -> list[Label]:
        stmt = (
            self._select()
            .where(Label.episode_id == episode_id)
            .order_by(*self._order_by())
        )
        return list((await self._session.scalars(stmt)).all())
