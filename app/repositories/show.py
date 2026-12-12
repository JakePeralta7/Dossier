"""Show queries."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from uuid import UUID

from sqlalchemy.orm import selectinload

from app.models.person import Person
from app.models.show import Show
from app.repositories.base import BaseRepository
from app.repositories.registry import register_repository


@register_repository(Show)
class ShowRepository(BaseRepository[Show]):
    model = Show

    def _order_by(self) -> Sequence[Any]:
        return (Show.name, Show.id)

    async def with_people(self, show_id: UUID) -> Show | None:
        stmt = (
            self._select()
            .options(selectinload(Show.people).selectinload(Person.mics))
            .where(Show.id == show_id)
        )
        return await self._session.scalar(stmt)
