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

import io
import logging
import shutil
from collections.abc import Sequence
from contextlib import suppress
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
    Bundle,
    BundleError,
    BundlePathError,
    BundleSource,
    discover_async,
)
from app.media.probe import MediaError
from app.media.roots import require_media_root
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
from app.services.paths import (
    episode_toml_key,
    find_episode_root,
    workspace_prefix_for,
)
from app.storage import datasets_store_or_none
from app.storage.base import ObjectStore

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
        store: ObjectStore | None = None,
    ) -> None:
        super().__init__(uow)
        self._datasets_dir = Path(
            settings.datasets_dir if datasets_dir is None else datasets_dir
        )
        self._upload_dir = Path(
            settings.upload_dir if upload_dir is None else upload_dir
        )
        # Phase 2: managed ingest still copies masters locally (Tier 2 moves
        # them), but episode.toml is also PUT as an object so workspace
        # resolution and training discovery see the same bundle in both modes.
        self._store = datasets_store_or_none(settings, injected=store)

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

    async def create_reference(
        self,
        show_id: UUID,
        title: str = "",
        *,
        root_name: str,
        source_path: str | Path,
    ) -> Episode:
        """Register a bundle on a read-only media root without copying it.

        The database row stores the root name and a path relative to it, while
        the local workspace holds analysis, labels and the extracted speaker
        audio. The external files are never written to.
        """

        show = await self._uow.repository(Show).require(show_id)
        root = require_media_root(root_name)
        relative = _safe_relative(source_path)
        bundle_root = resolve_under(root.path, relative)
        if not bundle_root.exists():
            raise InvalidMediaError(f"source path does not exist: {relative}")
        bundle = await self._discover(bundle_root)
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
                    storage="reference",
                    media_root=root_name,
                    media_path=relative.as_posix(),
                )
            )
        return await self._run_reference(
            episode,
            bundle,
            root.path,
            show=show,
            title=episode_title,
            source_hash=source_hash,
        )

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
                partial(
                    stage_uploads,
                    uploads,
                    self._upload_dir,
                    max_files=settings.upload_max_files,
                    max_bytes=settings.upload_max_bytes,
                )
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
        refresh_reference = (
            episode.storage == "reference" and episode.status == "ready"
        )
        if episode.status not in _ACTIVE_STATUSES and not refresh_reference:
            raise InvalidOperationError(
                f"episode {episode_id} is {episode.status!r}; only pending or failed "
                "episodes can be re-ingested"
            )

        if episode.storage == "reference":
            if not episode.media_root or not episode.media_path:
                raise InvalidOperationError(
                    "this reference episode has no stored media root"
                )
            media_root = require_media_root(episode.media_root)
            relative = (
                _safe_relative(source_path)
                if source_path is not None
                else Path(episode.media_path)
            )
            bundle_root = resolve_under(media_root.path, relative)
            if not bundle_root.exists():
                raise InvalidMediaError(
                    f"source path does not exist: {relative.as_posix()}"
                )
            bundle = await self._discover(bundle_root)
            return await self._run_reference(
                episode,
                bundle,
                media_root.path,
                title=episode.title,
                source_hash=await self._program_hash(bundle),
                media_path=relative.as_posix(),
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
        episode_key = episode.id

        other = await self._uow.repo(EpisodeRepository).get_by_source_hash(
            show.id, source_hash
        )
        if other is not None and other.id != episode_key:
            # A concurrent or earlier ingest already owns this program source.
            await self._mark_failed(episode_key)
            return await self._detail(other.id)

        await self._set_status(episode_key, EpisodeStatus.INGESTING)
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
            if self._store is not None:
                toml_bytes = await anyio.to_thread.run_sync(
                    partial((episode_dir / "episode.toml").read_bytes)
                )
                await self._store.put_stream(
                    episode_toml_key(workspace_prefix_for(base_relative)),
                    io.BytesIO(toml_bytes),
                    size_hint=len(toml_bytes),
                )
            await self._persist(
                episode_key,
                stored,
                base_relative,
                bundle,
                source_hash,
                workspace=base_relative,
            )
        except IntegrityError:
            # The surrounding transaction()/savepoint already rolled back; a
            # second raw rollback would destroy an outer unit's savepoint.
            await self._cleanup(episode_key, episode_dir)
            other = await self._uow.repo(EpisodeRepository).get_by_source_hash(
                show.id, source_hash
            )
            if other is not None:
                return await self._detail(other.id)
            raise InvalidOperationError(
                "this source is already attached to another episode"
            ) from None
        except DomainError:
            await self._cleanup(episode_key, episode_dir)
            raise
        except (OSError, BundleError, MediaError, ValueError) as exc:
            await self._cleanup(episode_key, episode_dir)
            raise InvalidMediaError(str(exc)) from exc
        except BaseException:
            await self._cleanup(episode_key, episode_dir)
            raise

        return await self._detail(episode_key)

    async def _run_reference(
        self,
        episode: Episode,
        bundle: Bundle,
        root_path: Path,
        *,
        show: Show | None = None,
        title: str | None = None,
        source_hash: str,
        media_path: str | None = None,
    ) -> Episode:
        """Persist a reference episode and its local workspace."""

        show = show or await self._uow.repository(Show).require(episode.show_id)
        episode_title = title or episode.title or bundle.suggested_title
        media_path = media_path or episode.media_path
        episode_key = episode.id
        other = await self._uow.repo(EpisodeRepository).get_by_source_hash(
            show.id, source_hash
        )
        if other is not None and other.id != episode_key:
            await self._mark_failed(episode_key)
            return await self._detail(other.id)

        await self._set_status(episode_key, EpisodeStatus.INGESTING)
        episode_dir: Path | None = None
        try:
            episode_dir = await anyio.to_thread.run_sync(
                _reuse_or_create_workspace,
                self._datasets_dir,
                show.name,
                episode_title,
                episode.workspace,
            )
            workspace = await anyio.to_thread.run_sync(
                relative_to, self._datasets_dir, episode_dir
            )
            stored = await anyio.to_thread.run_sync(
                partial(
                    _reference_stored,
                    bundle,
                    root_path,
                    source_hash,
                )
            )
            await self._persist(
                episode_key,
                stored,
                workspace,
                bundle,
                source_hash,
                workspace=workspace,
                root=episode.media_root,
                media_path=media_path,
            )
        except DomainError:
            await self._cleanup(episode_key, episode_dir)
            raise
        except (OSError, BundleError, MediaError, ValueError) as exc:
            await self._cleanup(episode_key, episode_dir)
            raise InvalidMediaError(str(exc)) from exc
        except BaseException:
            await self._cleanup(episode_key, episode_dir)
            raise

        return await self._detail(episode_key)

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
                current.duration_s = bundle.duration_s
                current.source_hash = source_hash
                current.workspace = base_relative
                current.storage = "managed"
                current.media_root = ""
                current.media_path = ""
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
        *,
        workspace: str,
        root: str = "",
        media_path: str | None = None,
    ) -> None:
        async with self._uow.transaction():
            episode = await self._uow.repository(Episode).require(episode_id)
            existing_sources = await self._uow.repo(
                SourceRepository
            ).list_for_episode(episode_id)
            for row in existing_sources:
                await self._uow.session.delete(row)
            await self._uow.session.flush()
            for entry in _dedupe(stored):
                relative = (
                    entry.relative
                    if media_path is not None
                    else f"{base_relative}/{entry.relative}"
                )
                self._uow.session.add(
                    self._source_row(
                        episode_id,
                        entry,
                        relative,
                        entry.source.kind,
                        root=root,
                    )
                )
            episode.status = EpisodeStatus.READY.value
            episode.duration_s = bundle.duration_s
            episode.source_hash = source_hash
            episode.workspace = workspace
            episode.storage = "reference" if media_path is not None else "managed"
            episode.media_root = root
            episode.media_path = media_path or ""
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
        if self._store is not None and episode_dir is not None:
            # Remove the episode.toml object with the local tree it mirrors,
            # so a failed ingest cannot satisfy the s3 ancestor fallback.
            with anyio.CancelScope(shield=True), suppress(Exception):
                relative = await anyio.to_thread.run_sync(
                    partial(relative_to, self._datasets_dir, episode_dir)
                )
                await self._store.delete(
                    episode_toml_key(workspace_prefix_for(relative))
                )
        try:
            # An IntegrityError or a driver-level failure can leave the session
            # unusable; reset it before writing the failed status. Inside a
            # caller's transaction()/savepoint this refuses to bypass it.
            await self._uow.rollback_if_idle()
        except Exception:  # noqa: BLE001 - cleanup must still try to mark failed
            logger.warning("could not roll back the failed ingest session", exc_info=True)
        await self._mark_failed(episode_id)

    async def _detail(self, episode_id: UUID) -> Episode:
        episode = await self._uow.repo(EpisodeRepository).with_sources(episode_id)
        if episode is None:
            raise NotFoundError("episode", episode_id)
        return episode

    def _episode_root(self, sources: Sequence[Source]) -> Path | None:
        return find_episode_root(self._datasets_dir, sources)

    @staticmethod
    def _source_row(
        episode_id: UUID,
        entry: _StoredSource,
        relative: str,
        kind: str,
        *,
        root: str = "",
    ) -> Source:
        source = entry.source
        return Source(
            episode_id=episode_id,
            kind=kind,
            key=source.key,
            path=relative,
            root=root,
            role=source.role,
            stream_index=source.stream_index,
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
    stored_paths: dict[Path, str] = {}
    digests: dict[str, str] = {}
    stored: list[_StoredSource] = []
    used: set[str] = set()

    for source in bundle.sources:
        relative = stored_paths.get(source.path)
        if relative is None:
            folder = _EPISODE_FOLDERS[source.kind]
            filename = _unique_filename(source.key, source.path.suffix, folder, used)
            relative = f"{folder}/{filename}"
            store_file(source.path, episode_dir / relative, move=move)
            stored_paths[source.path] = relative

        digest = digests.get(relative)
        if digest is None:
            digest = sha256_file(episode_dir / relative)
            digests[relative] = digest
        # Embedded streams share one container; keep the file hash on the angle
        # row and leave the stream rows empty so the source unique index does not
        # collapse the speakers into one row.
        sha = "" if source.stream_index is not None else digest
        stored.append(_StoredSource(source=source, relative=relative, sha256=sha))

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
        sha = "" if source.stream_index is not None else digest
        stored.append(_StoredSource(source=source, relative=relative, sha256=sha))
    return tuple(stored)


def _reuse_or_create_workspace(
    datasets_dir: Path, show_name: str, title: str, workspace: str
) -> Path:
    """Keep a reference episode's workspace across refreshes.

    The directory holds the speaker audio cache and thumbnails; reusing it
    avoids leaking another numbered directory on every re-ingest.
    """

    if workspace:
        try:
            existing = resolve_under(datasets_dir, workspace)
        except ValueError:
            existing = None
        if existing is not None and existing.is_dir():
            return existing
    return ensure_episode_dir(datasets_dir, show_name, title)


def _reference_stored(
    bundle: Bundle, root_path: Path, source_hash: str
) -> tuple[_StoredSource, ...]:
    hash_path = bundle.hash_source.path.resolve() if bundle.hash_source else None
    stored: list[_StoredSource] = []
    for source in bundle.sources:
        relative = relative_to(root_path, source.path)
        sha = ""
        if source.stream_index is None and source.path.resolve() == hash_path:
            sha = source_hash
        stored.append(_StoredSource(source=source, relative=relative, sha256=sha))
    return tuple(stored)


def _safe_relative(value: str | Path) -> Path:
    raw = str(value).replace("\\", "/").strip()
    candidate = Path(raw)
    if candidate.is_absolute() or any(part in {"", ".", ".."} for part in candidate.parts):
        raise InvalidOperationError(
            f"media path must be relative to its root: {value!r}"
        )
    return candidate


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
        (
            entry.source.key,
            entry.relative,
            0.0,
            entry.source.stream_index,
        )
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
            # Reference files deliberately carry no hash; their identity is the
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


__all__ = ["IngestService"]
