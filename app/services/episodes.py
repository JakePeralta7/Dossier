"""Episode use cases. Ingest itself arrives in M2."""

from __future__ import annotations

from uuid import UUID

from app.core.enums import EpisodeStatus
from app.core.exceptions import InvalidOperationError, NotFoundError
from app.models.episode import Episode
from app.models.show import Show
from app.repositories.episode import EpisodeRepository
from app.services.base import BaseService, PageResult

_VALID_STATUSES = {status.value for status in EpisodeStatus}


class EpisodeService(BaseService):
    async def create(self, show_id: UUID, title: str = "") -> Episode:
        await self._uow.repository(Show).require(show_id)
        episodes = self._uow.repository(Episode)
        async with self._uow.transaction():
            episode = await episodes.add(Episode(show_id=show_id, title=title))
        return episode

    async def list_for_show(
        self, show_id: UUID, *, limit: int = 100, offset: int = 0
    ) -> PageResult[Episode]:
        await self._uow.repository(Show).require(show_id)
        episodes = self._uow.repo(EpisodeRepository)
        return PageResult(
            items=await episodes.list_for_show(show_id, limit=limit, offset=offset),
            total=await episodes.count_for_show(show_id),
        )

    async def detail(self, episode_id: UUID) -> Episode:
        episode = await self._uow.repo(EpisodeRepository).with_sources(episode_id)
        if episode is None:
            raise NotFoundError("episode", episode_id)
        return episode

    async def by_source_hash(self, show_id: UUID, source_hash: str) -> Episode:
        episode = await self._uow.repo(EpisodeRepository).get_by_source_hash(
            show_id, source_hash
        )
        if episode is None:
            raise NotFoundError("episode", source_hash)
        return episode

    async def update(
        self,
        episode_id: UUID,
        *,
        status: str | None = None,
        duration_s: float | None = None,
    ) -> Episode:
        if status is not None and status not in _VALID_STATUSES:
            raise InvalidOperationError(f"unknown episode status {status!r}")
        episodes = self._uow.repository(Episode)
        async with self._uow.transaction():
            episode = await episodes.require(episode_id)
            if status is not None:
                episode.status = status
            if duration_s is not None:
                episode.duration_s = duration_s  # type: ignore[assignment]
            await self._uow.session.flush()
            await self._uow.session.refresh(episode)
        return episode
