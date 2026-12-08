"""Authorise and resolve a stored source for playback.

The router never builds a filesystem path itself: it asks this service for a
handle, and the service proves that the source belongs to the episode and that
its stored path still resolves inside ``settings.datasets_dir``.
"""

from __future__ import annotations

import mimetypes
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from app.config import settings
from app.core.exceptions import InvalidOperationError, NotFoundError
from app.media.roots import resolve_source_path
from app.models.episode import Episode
from app.models.source import Source
from app.repositories.episode import SourceRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import BaseService
from app.services.paths import audio_cache_file, require_workspace


@dataclass(frozen=True, slots=True)
class MediaHandle:
    """A source row plus the concrete file the API may stream."""

    source: Source
    path: Path
    size: int
    content_type: str


class MediaService(BaseService):
    def __init__(self, uow: UnitOfWork, *, datasets_dir: Path | None = None) -> None:
        super().__init__(uow)
        self._datasets_dir = Path(
            settings.datasets_dir if datasets_dir is None else datasets_dir
        )

    async def resolve(self, episode_id: UUID, source_id: UUID) -> MediaHandle:
        episode = await self._uow.repository(Episode).get(episode_id)
        if episode is None:
            raise NotFoundError("episode", episode_id)

        source = await self._uow.repository(Source).get(source_id)
        if source is None or source.episode_id != episode_id:
            # A source that exists under another episode is not visible here.
            raise NotFoundError("source", source_id)

        path: Path | None = None
        if source.stream_index is not None:
            try:
                sources = await self._uow.repo(
                    SourceRepository
                ).list_for_episode(episode_id)
                root = require_workspace(self._datasets_dir, episode, sources)
                cache = audio_cache_file(root, source.id)
                if cache.is_file():
                    path = cache
            except InvalidOperationError:
                path = None

        if path is None:
            try:
                path = resolve_source_path(
                    self._datasets_dir, source.root, source.path
                )
            except (ValueError, InvalidOperationError) as exc:
                raise InvalidOperationError(
                    f"source path is outside its media root: {source.path}"
                ) from exc
        if not path.is_file():
            raise NotFoundError("source", source_id)

        return MediaHandle(
            source=source,
            path=path,
            size=path.stat().st_size,
            content_type=mimetypes.guess_type(path.name)[0]
            or "application/octet-stream",
        )


__all__ = ["MediaHandle", "MediaService"]
