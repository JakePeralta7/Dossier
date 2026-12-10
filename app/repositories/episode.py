"""Episode and source queries."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import selectinload

from app.core.exceptions import NotFoundError
from app.models.episode import Episode
from app.models.source import Source
from app.repositories.base import BaseRepository
from app.repositories.registry import register_repository


@register_repository(Episode)
class EpisodeRepository(BaseRepository[Episode]):
    model = Episode

    def _order_by(self) -> Sequence[Any]:
        return (Episode.created_at.desc(), Episode.id.desc())

    def _for_show(self, show_id: UUID) -> Any:
        return self._select().where(Episode.show_id == show_id)

    async def list_for_show(
        self, show_id: UUID, *, limit: int = 100, offset: int = 0
    ) -> list[Episode]:
        stmt = (
            self._for_show(show_id)
            .order_by(*self._order_by())
            .limit(limit)
            .offset(offset)
        )
        return list((await self._session.scalars(stmt)).all())

    async def count_for_show(self, show_id: UUID) -> int:
        stmt = (
            select(func.count())
            .select_from(Episode)
            .where(Episode.show_id == show_id)
        )
        return int((await self._session.scalar(stmt)) or 0)

    async def list_workspaces(self) -> list[str]:
        """Every non-empty workspace path, relative to ``datasets_dir``.

        The GC sweeps read this to find revision manifests and edit temp files;
        an episode without a workspace contributes nothing.
        """

        stmt = (
            select(Episode.workspace)
            .where(Episode.workspace != "")
            .order_by(Episode.workspace)
        )
        return [str(value) for value in (await self._session.scalars(stmt)).all()]

    async def get_by_source_hash(
        self, show_id: UUID, source_hash: str
    ) -> Episode | None:
        stmt = self._select().where(
            Episode.show_id == show_id, Episode.source_hash == source_hash
        )
        return await self._session.scalar(stmt)

    async def lock(self, episode_id: UUID) -> Episode:
        """Select the episode row ``FOR UPDATE``.

        Identity writes (stamp, unconfirm, merge, split) take this lock first
        so their read-then-write sequences for one episode serialize.
        """

        stmt = self._select().where(Episode.id == episode_id).with_for_update()
        episode = await self._session.scalar(stmt)
        if episode is None:
            raise NotFoundError(Episode.__name__, episode_id)
        return episode

    async def with_sources(self, episode_id: UUID) -> Episode | None:
        stmt = (
            self._select()
            .options(selectinload(Episode.sources))
            .where(Episode.id == episode_id)
        )
        return await self._session.scalar(stmt)


@register_repository(Source)
class SourceRepository(BaseRepository[Source]):
    model = Source

    def _order_by(self) -> Sequence[Any]:
        return (Source.kind, Source.key, Source.id)

    async def list_for_episode(self, episode_id: UUID) -> list[Source]:
        stmt = (
            self._select()
            .where(Source.episode_id == episode_id)
            .order_by(*self._order_by())
        )
        return list((await self._session.scalars(stmt)).all())
