"""Season queries."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from uuid import UUID

from sqlalchemy import func, select

from app.core.exceptions import NotFoundError
from app.models.episode import Episode
from app.models.season import Season
from app.repositories.base import BaseRepository
from app.repositories.registry import register_repository


@register_repository(Season)
class SeasonRepository(BaseRepository[Season]):
    model = Season

    def _order_by(self) -> Sequence[Any]:
        return (Season.created_at, Season.id)

    async def list_for_show(self, show_id: UUID) -> list[tuple[Season, int]]:
        """Seasons of one show ordered by creation, each with its episode count."""

        stmt = (
            select(Season, func.count(Episode.id).label("episode_count"))
            .outerjoin(Episode, Episode.season_id == Season.id)
            .where(Season.show_id == show_id)
            .group_by(Season.id)
            .order_by(*self._order_by())
        )
        rows = (await self._session.execute(stmt)).all()
        return [(season, int(count)) for season, count in rows]

    async def get_for_show(self, show_id: UUID, season_id: UUID) -> Season | None:
        stmt = self._select().where(
            Season.id == season_id, Season.show_id == show_id
        )
        return await self._session.scalar(stmt)

    async def require_for_show(self, show_id: UUID, season_id: UUID) -> Season:
        """The season within its show, or the nested-route 404.

        A season that exists under another show is indistinguishable from a
        missing one here: nested routes never leak cross-show existence.
        """

        season = await self.get_for_show(show_id, season_id)
        if season is None:
            raise NotFoundError("season", season_id)
        return season

    async def count_episodes(self, season_id: UUID) -> int:
        stmt = (
            select(func.count())
            .select_from(Episode)
            .where(Episode.season_id == season_id)
        )
        return int((await self._session.scalar(stmt)) or 0)
