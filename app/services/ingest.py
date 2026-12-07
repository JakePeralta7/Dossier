"""Synchronous ingest: discover, probe, hash, store and persist an episode.

M2 calls this from an HTTP request; M3 will call the same service from a queue
task. It is deliberately transport-neutral: no FastAPI, no HTTP errors, no
``select()``.

Long file I/O runs on worker threads and never inside a database transaction.
The order is deliberate:

1. discover and probe the bundle (no database),
2. hash the program source and let the partial unique index dedupe,
3. commit a pending row, then move it to ``ingesting``,
4. copy/move files and write ``episode.toml`` (no transaction),
5. commit sources, duration, hash and ``status = ready``.
"""

from __future__ import annotations

import logging
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from uuid import UUID

import anyio
from sqlalchemy.exc import IntegrityError

from app.config import settings
from app.core.enums import EpisodeStatus
from app.core.exceptions import (
    DomainError,
    InvalidMediaError,
    InvalidOperationError,
    NotFoundError,
)
from app.media.bundle import (
    KIND_ANGLE,
    KIND_MIC,
    KIND_MIXED,
    SPEC_NAME,
    Bundle,
    BundleError,
    BundlePathError,
    BundleSource,
    discover_async,
)
from app.media.probe import MediaError
from app.media.storage import (
    UploadItem,
    ensure_episode_dir,
    relative_to,
    resolve_under,
    sha256_file,
    sha256_file_async,
    slugify,
    stage_uploads,
    store_file,
    write_episode_toml,
)
from app.models.episode import Episode
from app.models.show import Show
from app.models.source import Source
from app.repositories.episode import EpisodeRepository, SourceRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import BaseService

logger = logging.getLogger("dossier.ingest")

_ACTIVE_STATUSES = frozenset(
    {EpisodeStatus.PENDING.value, EpisodeStatus.FAILED.value}
)
_EPISODE_FOLDERS = {KIND_ANGLE: "angles", KIND_MIC: "audio", KIND_MIXED: "audio"}


@dataclass(frozen=True, slots=True)
class _StoredSource:
    source: BundleSource
    relative: str
    sha256: str


class IngestService(BaseService):
    """Turn a bundle directory into an ``episode`` plus ``source`` rows."""

    def __init__(
        self,
        uow: UnitOfWork,
        *,
        datasets_dir: Path | None = None,
        upload_dir: Path | None = None,
    ) -> None:
        super().__init__(uow)
        self._datasets_dir = Path(
            settings.datasets_dir if datasets_dir is None else datasets_dir
        )
        self._upload_dir = Path(
            settings.upload_dir if upload_dir is None else upload_dir
        )

    # ------------------------------------------------------------------ entry points

    async def create(
        self,
        show_id: UUID,
        title: str = "",
        *,
        source_path: str | Path,
    ) -> Episode:
        """Ingest a server-side bundle path (which must live under datasets)."""

        show = await self._uow.repository(Show).require(show_id)
        root = self._server_path(source_path)
        bundle = await self._discover(root)
        return await self._create_episode(show, title, bundle, move=False)

    async def create_from_upload(
        self,
        show_id: UUID,
        title: str,
        uploads: Sequence[UploadItem],
    ) -> Episode:
        """Stage multipart files under ``upload_dir``, ingest, then clean up."""

        show = await self._uow.repository(Show).require(show_id)
        try:
            temp_root, root = await anyio.to_thread.run_sync(
                partial(stage_uploads, uploads, self._upload_dir)
            )
        except (OSError, ValueError) as exc:
            raise InvalidOperationError(str(exc)) from exc

        try:
            bundle = await self._discover(root)
            return await self._create_episode(show, title, bundle, move=True)
        finally:
            await anyio.to_thread.run_sync(shutil.rmtree, temp_root, True)

    async def ingest(
        self,
        episode_id: UUID,
        *,
        source_path: str | Path | None = None,
    ) -> Episode:
        """Re-run ingest for a pending/failed episode.

        With a ``source_path`` the bundle is re-read and stored into a fresh
        episode directory. Without one, an episode that already has sources is
        re-probed in place; a failed episode with no sources needs a path.
        """

        episodes = self._uow.repository(Episode)
        episode = await episodes.require(episode_id)
        if episode.status not in _ACTIVE_STATUSES:
            raise InvalidOperationError(
                f"episode {episode_id} is {episode.status!r}; only pending or failed "
                "episodes can be re-ingested"
            )

        if source_path is not None:
            root = self._server_path(source_path)
            bundle = await self._discover(root)
            return await self._run_into_new_directory(episode, bundle, move=False)

        sources = await self._uow.repo(SourceRepository).list_for_episode(episode_id)
        episode_root = self._episode_root(sources)
        if episode_root is None:
            raise InvalidOperationError(
                "source_path is required: this episode has no stored sources to re-read"
            )
        bundle = await self._discover(episode_root)
        return await self._reingest_in_place(episode, bundle, episode_root)

    # ------------------------------------------------------------------ orchestration

    async def _create_episode(
        self,
        show: Show,
        title: str,
        bundle: Bundle,
        *,
        move: bool,
    ) -> Episode:
        source_hash = await self._program_hash(bundle)
        existing = await self._uow.repo(EpisodeRepository).get_by_source_hash(
            show.id, source_hash
        )
        if existing is not None:
            return await self._detail(existing.id)

        episode_title = (title or "").strip() or bundle.suggested_title
        async with self._uow.transaction():
            episode = await self._uow.repository(Episode).add(
                Episode(
                    show_id=show.id,
                    title=episode_title,
                    status=EpisodeStatus.PENDING.value,
                )
            )
        return await self._run_into_new_directory(
            episode, bundle, move=move, show=show, title=episode_title
        )

    async def _run_into_new_directory(
        self,
        episode: Episode,
        bundle: Bundle,
        *,
        move: bool,
        show: Show | None = None,
        title: str | None = None,
    ) -> Episode:
        show = show or await self._uow.repository(Show).require(episode.show_id)
        episode_title = title or episode.title or bundle.suggested_title
        source_hash = await self._program_hash(bundle)

        other = await self._uow.repo(EpisodeRepository).get_by_source_hash(
            show.id, source_hash
        )
        if other is not None and other.id != episode.id:
            # A concurrent or earlier ingest already owns this program source.
            await self._mark_failed(episode.id)
            return await self._detail(other.id)

        await self._set_status(episode.id, EpisodeStatus.INGESTING)
        episode_dir: Path | None = None
        try:
            episode_dir = await anyio.to_thread.run_sync(
                ensure_episode_dir, self._datasets_dir, show.name, episode_title
            )
            stored = await anyio.to_thread.run_sync(
                partial(
                    _materialize,
                    bundle,
                    episode_dir,
                    title=episode_title,
                    language=bundle.language or show.language,
                    move=move,
                )
            )
            base_relative = await anyio.to_thread.run_sync(
                relative_to, self._datasets_dir, episode_dir
            )
            await self._persist(episode.id, stored, base_relative, bundle, source_hash)
        except IntegrityError:
            await self._uow.rollback()
            await self._cleanup(episode.id, episode_dir)
            other = await self._uow.repo(EpisodeRepository).get_by_source_hash(
                show.id, source_hash
            )
            if other is not None:
                return await self._detail(other.id)
            raise InvalidOperationError(
                "this source is already attached to another episode"
            ) from None
        except DomainError:
            await self._cleanup(episode.id, episode_dir)
            raise
        except (OSError, BundleError, MediaError, ValueError) as exc:
            await self._cleanup(episode.id, episode_dir)
            raise InvalidMediaError(str(exc)) from exc
        except BaseException:
            await self._cleanup(episode.id, episode_dir)
            raise

        return await self._detail(episode.id)

    async def _reingest_in_place(
        self, episode: Episode, bundle: Bundle, root: Path
    ) -> Episode:
        source_hash = await self._program_hash(bundle)
        existing = await self._uow.repo(EpisodeRepository).get_by_source_hash(
            episode.show_id, source_hash
        )
        if existing is not None and existing.id != episode.id:
            raise InvalidOperationError(
                "another episode in this show already uses this source"
            )

        try:
            stored = await anyio.to_thread.run_sync(
                partial(_hash_in_place, bundle, root)
            )
            base_relative = await anyio.to_thread.run_sync(
                relative_to, self._datasets_dir, root
            )
            await self._set_status(episode.id, EpisodeStatus.INGESTING)
            async with self._uow.transaction():
                current = await self._uow.repository(Episode).require(episode.id)
                existing_sources = list(
                    await self._uow.repo(SourceRepository).list_for_episode(episode.id)
                )
                for row in existing_sources:
                    await self._uow.session.delete(row)
                await self._uow.session.flush()
                for entry in _dedupe(stored):
                    self._uow.session.add(
                        self._source_row(
                            episode.id,
                            entry,
                            f"{base_relative}/{entry.relative}",
                            entry.source.kind,
                        )
                    )
                current.status = EpisodeStatus.READY.value
                current.duration_s = bundle.duration_s  # type: ignore[assignment]
                current.source_hash = source_hash
                await self._uow.session.flush()
        except DomainError:
            await self._mark_failed(episode.id)
            raise
        except (OSError, BundleError, MediaError, ValueError) as exc:
            await self._mark_failed(episode.id)
            raise InvalidMediaError(str(exc)) from exc
        except BaseException:
            await self._mark_failed(episode.id)
            raise
        return await self._detail(episode.id)

    async def _persist(
        self,
        episode_id: UUID,
        stored: Sequence[_StoredSource],
        base_relative: str,
        bundle: Bundle,
        source_hash: str,
    ) -> None:
        async with self._uow.transaction():
            episode = await self._uow.repository(Episode).require(episode_id)
            for entry in _dedupe(stored):
                relative = f"{base_relative}/{entry.relative}"
                self._uow.session.add(
                    self._source_row(
                        episode_id, entry, relative, entry.source.kind
                    )
                )
            episode.status = EpisodeStatus.READY.value
            episode.duration_s = bundle.duration_s  # type: ignore[assignment]
            episode.source_hash = source_hash
            await self._uow.session.flush()

    # ------------------------------------------------------------------ helpers

    def _server_path(self, source_path: str | Path) -> Path:
        base = self._datasets_dir.resolve()
        candidate = Path(str(source_path)).expanduser()
        resolved = (candidate if candidate.is_absolute() else base / candidate).resolve()
        if not resolved.is_relative_to(base):
            raise InvalidOperationError(
                "source_path must point inside the configured datasets directory"
            )
        if not resolved.exists():
            raise InvalidMediaError(f"source path does not exist: {source_path}")
        return resolved

    async def _discover(self, root: Path) -> Bundle:
        try:
            return await discover_async(root)
        except BundlePathError as exc:
            raise InvalidOperationError(str(exc)) from exc
        except (BundleError, MediaError) as exc:
            raise InvalidMediaError(str(exc)) from exc

    async def _program_hash(self, bundle: Bundle) -> str:
        source = bundle.hash_source
        if source is None:
            raise InvalidMediaError("the bundle has no media file to hash")
        try:
            return await sha256_file_async(source.path)
        except OSError as exc:
            raise InvalidMediaError(f"could not read {source.path.name}: {exc}") from exc

    async def _set_status(self, episode_id: UUID, status: EpisodeStatus) -> None:
        async with self._uow.transaction():
            episode = await self._uow.repository(Episode).require(episode_id)
            episode.status = status.value

    async def _mark_failed(self, episode_id: UUID) -> None:
        try:
            await self._set_status(episode_id, EpisodeStatus.FAILED)
        except Exception:  # noqa: BLE001 - never mask the original failure
            logger.exception("could not mark episode %s failed", episode_id)

    async def _cleanup(self, episode_id: UUID, episode_dir: Path | None) -> None:
        if episode_dir is not None:
            await anyio.to_thread.run_sync(shutil.rmtree, episode_dir, True)
        await self._mark_failed(episode_id)

    async def _detail(self, episode_id: UUID) -> Episode:
        episode = await self._uow.repo(EpisodeRepository).with_sources(episode_id)
        if episode is None:
            raise NotFoundError("episode", episode_id)
        return episode

    def _episode_root(self, sources: Sequence[Source]) -> Path | None:
        base = self._datasets_dir.resolve()
        for source in sources:
            try:
                path = resolve_under(base, source.path)
            except ValueError:
                continue
            for parent in (path.parent, *path.parents):
                if not parent.is_relative_to(base):
                    break
                if (parent / SPEC_NAME).is_file():
                    return parent
        return None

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
            sha256=entry.sha256,
            width=source.width or None,
            height=source.height or None,
            fps=source.fps or None,
            sample_rate=source.sample_rate or None,
            channels=source.channels or None,
        )


# --------------------------------------------------------------------------- file work


def _materialize(
    bundle: Bundle,
    episode_dir: Path,
    *,
    title: str,
    language: str,
    move: bool,
) -> tuple[_StoredSource, ...]:
    angle_paths: dict[Path, str] = {}
    digests: dict[str, str] = {}
    stored: list[_StoredSource] = []
    used: set[str] = set()

    for source in bundle.sources:
        relative: str | None = None
        if source.kind == KIND_MIXED:
            relative = angle_paths.get(source.path)
        if relative is None:
            folder = _EPISODE_FOLDERS[source.kind]
            filename = _unique_filename(source.key, source.path.suffix, folder, used)
            relative = f"{folder}/{filename}"
            store_file(source.path, episode_dir / relative, move=move)
        if source.kind == KIND_ANGLE:
            angle_paths[source.path] = relative

        digest = digests.get(relative)
        if digest is None:
            digest = sha256_file(episode_dir / relative)
            digests[relative] = digest
        stored.append(
            _StoredSource(source=source, relative=relative, sha256=digest)
        )

    _write_manifest(
        bundle, episode_dir, stored, title=title, language=language
    )
    return tuple(stored)


def _hash_in_place(bundle: Bundle, root: Path) -> tuple[_StoredSource, ...]:
    digests: dict[str, str] = {}
    stored: list[_StoredSource] = []
    for source in bundle.sources:
        relative = source.relative_path
        digest = digests.get(relative)
        if digest is None:
            digest = sha256_file(root / relative)
            digests[relative] = digest
        stored.append(
            _StoredSource(source=source, relative=relative, sha256=digest)
        )
    return tuple(stored)


def _write_manifest(
    bundle: Bundle,
    episode_dir: Path,
    stored: Sequence[_StoredSource],
    *,
    title: str,
    language: str,
) -> None:
    angles = [
        (entry.source.key, entry.relative, entry.source.role or "angle")
        for entry in stored
        if entry.source.kind == KIND_ANGLE
    ]
    audio = [
        (entry.source.key, entry.relative, 0.0)
        for entry in stored
        if entry.source.kind in (KIND_MIC, KIND_MIXED)
    ]
    write_episode_toml(
        episode_dir,
        kind=bundle.kind,
        language=language,
        title=title,
        angles=angles,
        audio=audio,
    )


def _unique_filename(key: str, suffix: str, folder: str, used: set[str]) -> str:
    stem = slugify(key, fallback="source", max_length=60)
    extension = (suffix or ".bin").lower()
    name = f"{stem}{extension}"
    index = 2
    while f"{folder}/{name}" in used:
        name = f"{stem}-{index}{extension}"
        index += 1
    used.add(f"{folder}/{name}")
    return name


def _dedupe(stored: Sequence[_StoredSource]) -> list[_StoredSource]:
    """Keep one row per (kind, sha) so the partial unique index cannot fire."""

    seen: set[tuple[str, str]] = set()
    unique: list[_StoredSource] = []
    for entry in stored:
        key = (entry.source.kind, entry.sha256)
        if key in seen:
            continue
        seen.add(key)
        unique.append(entry)
    return unique


__all__ = ["IngestService"]
