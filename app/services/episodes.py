"""Episode use cases, including the M2 synchronous ingest entry point."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import UUID

from app.core.enums import EpisodeStatus
from app.core.exceptions import InvalidOperationError, NotFoundError
from app.media.storage import UploadItem
from app.models.episode import Episode
from app.models.show import Show
from app.repositories.episode import EpisodeRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import BaseService, PageResult
from app.services.ingest import IngestService

if TYPE_CHECKING:
    from app.storage.base import ObjectStore

_VALID_STATUSES = {status.value for status in EpisodeStatus}


class EpisodeService(BaseService):
    def __init__(self, uow: UnitOfWork, *, store: ObjectStore | None = None) -> None:
        super().__init__(uow)
        # Threaded to IngestService children (an injected store wins in tests).
        self._store = store

    async def create(
        self,
        show_id: UUID,
        title: str = "",
        *,
        source_path: str | Path | None = None,
        storage_root: str | None = None,
    ) -> Episode:
        await self._uow.repository(Show).require(show_id)
        if storage_root:
            if not source_path:
                raise InvalidOperationError(
                    "source_path is required when storage_root is set"
                )
            return await IngestService(self._uow, store=self._store).create_reference(
                show_id,
                title,
                root_name=storage_root,
                source_path=source_path,
            )
        if source_path:
            raise InvalidOperationError(
                "source_path requires storage_root; upload the files or "
                "choose a media root instead"
            )

        episodes = self._uow.repository(Episode)
        async with self._uow.transaction():
            episode = await episodes.add(Episode(show_id=show_id, title=title))
        return await self.detail(episode.id)

    async def create_from_upload(
        self,
        show_id: UUID,
        title: str,
        uploads: Sequence[UploadItem],
    ) -> Episode:
        return await IngestService(self._uow, store=self._store).create_from_upload(
            show_id, title, uploads
        )

    async def ingest(
        self,
        episode_id: UUID,
        *,
        source_path: str | Path | None = None,
    ) -> Episode:
        return await IngestService(self._uow, store=self._store).ingest(
            episode_id, source_path=source_path
        )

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
                episode.duration_s = duration_s
            await self._uow.session.flush()
            await self._uow.session.refresh(episode)
        return episode
