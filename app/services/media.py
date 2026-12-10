"""Authorise and resolve a stored source for playback.

The router never builds a filesystem path itself: it asks this service for a
handle, and the service proves that the source belongs to the episode and that
its stored path still resolves inside ``settings.datasets_dir``.

On the object store (``storage_backend_datasets=s3``, Phase 3) the embedded
speaker FLAC cache lives in the bucket (Phase 2): a source with a stream
index prefers its bucket cache object - gated by its ``<file>.flac.json``
sidecar (HEAD size must agree, mirroring the tracks service's bucket-validity
pre-check; downloaded bytes are digest-verified on the decode paths).

Tier 2 (Phase 4) moves managed masters into the bucket too: a source
with a bucket master streams that object - FLAC cache object still
preferred for stream-indexed sources, the bucket master as the fallback,
and a pre-cutover local file only when the bucket has no master.
Reference masters converted into the bucket carry ``root == ""`` and
stream like any managed master; unconverted reference sources keep
their media-root filesystem path end to end (their derived bucket key
misses). The API never materializes masters; it streams throughout.
"""

from __future__ import annotations

import json
import mimetypes
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import BinaryIO
from uuid import UUID

import anyio

from app.config import settings
from app.core.exceptions import InvalidOperationError, NotFoundError, StorageNotFoundError
from app.media.roots import resolve_source_path
from app.models.episode import Episode
from app.models.source import Source
from app.repositories.episode import SourceRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import BaseService
from app.services.paths import (
    audio_cache_file,
    audio_cache_key,
    audio_cache_sidecar_key,
    require_workspace,
    resolve_workspace_prefix,
)
from app.services.workcache import managed_source_key
from app.storage import datasets_store_or_none
from app.storage.base import ObjectStore


@dataclass(frozen=True, slots=True)
class MediaHandle:
    """A source row plus the concrete bytes the API may stream.

    Discriminated like the resource handles: local mode carries a filesystem
    ``path``; object-store mode carries ``key`` + ``store`` for the bucket
    FLAC object resolved at authorize time.
    """

    source: Source
    path: Path | None
    size: int
    content_type: str
    key: str | None = None
    store: ObjectStore | None = field(default=None, repr=False, compare=False)
    last_modified: datetime | None = None


class MediaService(BaseService):
    def __init__(
        self,
        uow: UnitOfWork,
        *,
        datasets_dir: Path | None = None,
        store: ObjectStore | None = None,
    ) -> None:
        super().__init__(uow)
        self._datasets_dir = Path(
            settings.datasets_dir if datasets_dir is None else datasets_dir
        )
        # None keeps today's local cache/master resolution byte-identical; an
        # injected store (or the s3 datasets switch) prefers the bucket FLAC.
        self._store = datasets_store_or_none(settings, injected=store)

    async def resolve(self, episode_id: UUID, source_id: UUID) -> MediaHandle:
        episode = await self._uow.repository(Episode).get(episode_id)
        if episode is None:
            raise NotFoundError("episode", episode_id)

        source = await self._uow.repository(Source).get(source_id)
        if source is None or source.episode_id != episode_id:
            # A source that exists under another episode is not visible here.
            raise NotFoundError("source", source_id)

        if source.stream_index is not None:
            handle = await self._bucket_cache_handle(episode, source)
            if handle is not None:
                return handle
            if self._store is None:
                try:
                    sources = await self._uow.repo(
                        SourceRepository
                    ).list_for_episode(episode_id)
                    root = require_workspace(self._datasets_dir, episode, sources)
                    cache = audio_cache_file(root, source.id)
                    if cache.is_file():
                        return MediaHandle(
                            source=source,
                            path=cache,
                            size=cache.stat().st_size,
                            content_type=_content_type(cache.name),
                        )
                except InvalidOperationError:
                    pass

        # Tier 2: a master streams from the bucket when it lives there
        # (converted reference masters included); unconverted reference
        # roots and pre-cutover local files keep the filesystem
        # resolution below.
        handle = await self._bucket_master_handle(source)
        if handle is not None:
            return handle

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
            content_type=_content_type(path.name),
        )

    async def _bucket_master_handle(self, source: Source) -> MediaHandle | None:
        """The bucket master handle for a source, else None.

        ``None`` (local mode, or no bucket object - the usual outcome for
        an unconverted reference source) leaves the familiar filesystem
        resolution in charge - including the legacy local copy of a
        pre-cutover managed master.
        """

        store = self._store
        if store is None:
            return None
        key = managed_source_key(source.path)
        if key is None:
            return None
        try:
            head = await store.head(key)
        except StorageNotFoundError:
            head = None
        if head is None:
            return None
        return MediaHandle(
            source=source,
            path=None,
            size=head.size_bytes,
            content_type=_content_type(source.path),
            key=key,
            store=store,
            last_modified=head.last_modified,
        )

    async def _bucket_cache_handle(
        self, episode: Episode, source: Source
    ) -> MediaHandle | None:
        """The bucket FLAC handle when its sidecar pair is valid, else None."""

        store = self._store
        if store is None:
            return None
        sources = await self._uow.repo(SourceRepository).list_for_episode(episode.id)
        try:
            prefix = await resolve_workspace_prefix(store, episode, sources)
        except InvalidOperationError:
            return None
        sidecar = await _read_flac_sidecar(store, prefix, source.id)
        if sidecar is None:
            return None
        key = audio_cache_key(prefix, source.id)
        try:
            head = await store.head(key)
        except StorageNotFoundError:
            head = None
        if head is None or head.size_bytes != sidecar["size_bytes"]:
            return None
        return MediaHandle(
            source=source,
            path=None,
            size=head.size_bytes,
            content_type=_content_type(f"{source.id}.flac"),
            key=key,
            store=store,
            last_modified=head.last_modified,
        )


def _content_type(name: str) -> str:
    return mimetypes.guess_type(name)[0] or "application/octet-stream"


async def _read_flac_sidecar(
    store: ObjectStore, prefix: str, source_id: UUID
) -> dict[str, int | str] | None:
    """Parse the FLAC sidecar; missing or malformed reads as stale (None).

    Mirrors ``TrackService._put_flac``'s ``{sha256, size_bytes}`` sidecar:
    playback gates on HEAD size agreement (the cheap pre-check); the decode
    paths additionally digest-verify the bytes they use.
    """

    try:
        streamed = await store.get_stream(audio_cache_sidecar_key(prefix, source_id))
    except StorageNotFoundError:
        return None
    try:
        raw = await anyio.to_thread.run_sync(partial(_read_all, streamed.stream))
    finally:
        with anyio.CancelScope(shield=True), suppress(Exception):
            await anyio.to_thread.run_sync(streamed.stream.close)
    try:
        payload = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    sha256 = payload.get("sha256")
    size = payload.get("size_bytes")
    if (
        not isinstance(sha256, str)
        or not sha256
        or not isinstance(size, int)
        or isinstance(size, bool)
        or size < 0
    ):
        return None
    return {"sha256": sha256, "size_bytes": size}


def _read_all(stream: BinaryIO) -> bytes:
    chunks: list[bytes] = []
    while chunk := stream.read(1024 * 1024):
        chunks.append(chunk)
    return b"".join(chunks)


__all__ = ["MediaHandle", "MediaService"]
