"""Persist-mode ingest for IngestService: source rows in one transaction.

Stage collaborator of the IngestService facade (app.services.ingest).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import UUID

from app.core.enums import EpisodeStatus
from app.core.exceptions import (
    InvalidMediaError,
    InvalidOperationError,
)
from app.media.bundle import (
    Bundle,
    BundleError,
    BundlePathError,
    discover_async,
)
from app.media.probe import MediaError
from app.media.storage import (
    sha256_file_async,
)
from app.models.episode import Episode
from app.models.source import Source
from app.repositories.episode import SourceRepository
from app.services.ingest_store import _StoredSource

if TYPE_CHECKING:
    from app.services.ingest import IngestService

logger = logging.getLogger("dossier.ingest")


class IngestPersist:
    """Persist stage collaborator of IngestService."""

    def __init__(self, host: IngestService) -> None:
        self._host = host
        self._uow = host._uow

    async def _persist(
        self,
        episode_id: UUID,
        stored: Sequence[_StoredSource],
        base_relative: str,
        bundle: Bundle,
        source_hash: str,
        *,
        workspace: str,
    ) -> None:
        async with self._uow.transaction():
            episode = await self._uow.repository(Episode).require(episode_id)
            existing_sources = await self._uow.repo(SourceRepository).list_for_episode(episode_id)
            for row in existing_sources:
                await self._uow.session.delete(row)
            await self._uow.session.flush()
            for entry in _dedupe(stored):
                self._uow.session.add(
                    self._host._source_row(
                        episode_id,
                        entry,
                        f"{base_relative}/{entry.relative}",
                        entry.source.kind,
                    )
                )
            episode.status = EpisodeStatus.READY.value
            episode.duration_s = bundle.duration_s
            episode.source_hash = source_hash
            episode.workspace = workspace
            await self._uow.session.flush()

    async def _discover(self, root: Path, known_sha256: Mapping[Path, str] | None = None) -> Bundle:
        try:
            return await discover_async(root, known_sha256=known_sha256)
        except BundlePathError as exc:
            raise InvalidOperationError(str(exc)) from exc
        except (BundleError, MediaError) as exc:
            raise InvalidMediaError(str(exc)) from exc

    async def _program_hash(
        self, bundle: Bundle, known_sha256: Mapping[Path, str] | None = None
    ) -> str:
        source = bundle.hash_source
        if source is None:
            raise InvalidMediaError("the bundle has no media file to hash")
        if known_sha256:
            digest = known_sha256.get(source.path)
            if digest is not None:
                return digest
        try:
            return await sha256_file_async(source.path)
        except OSError as exc:
            raise InvalidMediaError(f"could not read {source.path.name}: {exc}") from exc

    @staticmethod
    def _source_row(
        episode_id: UUID,
        entry: _StoredSource,
        relative: str,
        kind: str,
    ) -> Source:
        source = entry.source
        return Source(
            episode_id=episode_id,
            kind=kind,
            key=source.key,
            path=relative,
            role=source.role,
            stream_index=source.stream_index,
            sha256=entry.sha256,
            width=source.width or None,
            height=source.height or None,
            fps=source.fps or None,
            sample_rate=source.sample_rate or None,
            channels=source.channels or None,
        )


def _dedupe(stored: Sequence[_StoredSource]) -> list[_StoredSource]:
    """Keep one row per file or embedded stream.

    Non-stream sources dedupe by ``(kind, sha256)`` as before. Embedded streams
    share a file hash, so their identity is the stream index and speaker key.
    """

    seen: set[tuple[object, ...]] = set()
    unique: list[_StoredSource] = []
    for entry in stored:
        if entry.sha256:
            # Identical copied files collapse even when their names differ.
            key: tuple[object, ...] = (entry.source.kind, entry.sha256)
        else:
            # Stream rows deliberately carry no hash; their identity is the
            # speaker key or the stream index, never an empty string.
            key = (
                entry.source.kind,
                entry.source.key,
                entry.source.stream_index,
            )
        if key in seen:
            continue
        seen.add(key)
        unique.append(entry)
    return unique
