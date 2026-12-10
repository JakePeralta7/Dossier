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

On the object store (``storage_backend_datasets=s3``, Phase 4) step 4 PUTs
each file to the bucket instead of copying it (hash captured during the PUT
stream); the persist order is unchanged and ``episode.toml`` is PUT as an
object beside its local mirror. Local mode is byte-identical. A bundle on a
media root follows the same rule on the object store: its masters are PUT
from the read-only root and register managed (import-then-register); only
local mode registers it as a reference episode.
"""

from __future__ import annotations

import io
import logging
import shutil
import tempfile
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
    resolve_workspace_prefix,
    workspace_prefix_for,
    workspace_relative,
)
from app.services.workcache import (
    managed_source_key,
    pinned_source_paths,
    working_set_cache,
)
from app.storage import datasets_store_or_none, put_stream_file
from app.storage.base import ObjectStore
from app.storage.cache import CacheRequest, WorkingSetCache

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
        cache: WorkingSetCache | None = None,
    ) -> None:
        super().__init__(uow)
        self._datasets_dir = Path(
            settings.datasets_dir if datasets_dir is None else datasets_dir
        )
        self._upload_dir = Path(
            settings.upload_dir if upload_dir is None else upload_dir
        )
        # Phase 4: with a datasets store, managed masters are PUT to the
        # bucket (never copied locally) and episode.toml is PUT as an object
        # beside a local mirror copy, so workspace resolution and training
        # discovery see the same bundle in both modes. Without a store the
        # established local copy path below is byte-identical.
        self._store = datasets_store_or_none(settings, injected=store)
        self._cache = working_set_cache(self._store, cache)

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
        """Register a bundle found on a read-only media root.

        In local mode the database row stores the root name and a path
        relative to it (a reference episode), while the local workspace
        holds analysis, labels and the extracted speaker audio. On the
        object store the masters are instead imported into the bucket and
        register managed (see :meth:`_run_reference_into_store`). The
        external files are never written to either way.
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
        if self._store is not None and self._cache is not None:
            # Bucket-backed managed masters: materialize the bundle (spec
            # included) into the cache and re-discover there. A pre-cutover
            # episode with no bucket objects keeps the local walk below.
            prefix = await resolve_workspace_prefix(self._store, episode, sources)
            bucketed = False
            for stored_path in {source.path for source in sources}:
                key = managed_source_key(stored_path)
                if key is not None and await self._store.head(key) is not None:
                    bucketed = True
                    break
            if bucketed:
                cache = self._cache
                async with (
                    pinned_source_paths(
                        self._store, cache, self._datasets_dir, sources
                    ),
                    cache.pinned(
                        [CacheRequest(self._store, episode_toml_key(prefix))]
                    ),
                ):
                    bundle_root = cache.path_for(prefix)
                    bundle = await self._discover(bundle_root)
                    return await self._reingest_in_place(
                        episode,
                        bundle,
                        bundle_root,
                        base_relative=workspace_relative(prefix),
                    )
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

        if self._store is not None:
            return await self._run_into_store(
                episode_key,
                bundle,
                show=show,
                episode_title=episode_title,
                source_hash=source_hash,
            )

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

    async def _run_into_store(
        self,
        episode_key: UUID,
        bundle: Bundle,
        *,
        show: Show,
        episode_title: str,
        source_hash: str,
    ) -> Episode:
        """PUT a managed bundle's masters to the bucket, then persist (Phase 4).

        Staging/discovery/probe/hash already happened on the local staged
        tree; only the materialize step changes: one streaming PUT per file
        to ``datasets/<workspace>/…`` mirroring today's managed layout, with
        each file's SHA-256 captured during the PUT stream (no post-copy
        re-read). The DB persist order is unchanged - objects land first,
        rows second - so a failure mid-PUT leaves no DB-visible episode.
        ``episode.toml`` is PUT as an object and mirrored locally for
        training discovery parity, exactly as Phase 2 left it.
        """

        store = self._store
        assert store is not None  # narrowed by _run_into_new_directory
        workspace = _store_workspace(show.name, episode_title, episode_key)
        prefix = workspace_prefix_for(workspace)
        local_dir = self._datasets_dir.joinpath(*workspace.split("/"))
        await self._set_status(episode_key, EpisodeStatus.INGESTING)
        try:
            stored: list[_StoredSource] = []
            digests: dict[str, str] = {}
            stored_paths: dict[Path, str] = {}
            used: set[str] = set()
            for source in bundle.sources:
                relative = stored_paths.get(source.path)
                if relative is None:
                    folder = _EPISODE_FOLDERS[source.kind]
                    filename = _unique_filename(
                        source.key, source.path.suffix, folder, used
                    )
                    relative = f"{folder}/{filename}"
                    result = await put_stream_file(
                        store, f"{prefix}/{relative}", source.path
                    )
                    digests[relative] = result.sha256
                    stored_paths[source.path] = relative
                sha = "" if source.stream_index is not None else digests[relative]
                stored.append(
                    _StoredSource(source=source, relative=relative, sha256=sha)
                )

            toml_bytes = await anyio.to_thread.run_sync(
                partial(
                    _render_manifest_bytes,
                    bundle,
                    stored,
                    title=episode_title,
                    language=bundle.language or show.language,
                )
            )
            await store.put_stream(
                episode_toml_key(prefix),
                io.BytesIO(toml_bytes),
                size_hint=len(toml_bytes),
            )
            await anyio.to_thread.run_sync(
                partial(_write_bytes_file, local_dir / "episode.toml", toml_bytes)
            )
            await self._persist(
                episode_key,
                stored,
                workspace,
                bundle,
                source_hash,
                workspace=workspace,
            )
        except IntegrityError:
            await self._cleanup_store(episode_key, prefix, local_dir)
            other = await self._uow.repo(EpisodeRepository).get_by_source_hash(
                show.id, source_hash
            )
            if other is not None:
                return await self._detail(other.id)
            raise InvalidOperationError(
                "this source is already attached to another episode"
            ) from None
        except DomainError:
            await self._cleanup_store(episode_key, prefix, local_dir)
            raise
        except (OSError, BundleError, MediaError, ValueError) as exc:
            await self._cleanup_store(episode_key, prefix, local_dir)
            raise InvalidMediaError(str(exc)) from exc
        except BaseException:
            await self._cleanup_store(episode_key, prefix, local_dir)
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

        if self._store is not None:
            # Object-store mode: import-then-register-managed. The masters
            # are PUT from the (read-only) media root into the bucket under
            # the episode workspace and the rows register managed, exactly
            # like a managed bundle; the media root was only the import
            # source. Local mode keeps the reference registration below.
            return await self._run_reference_into_store(
                episode_key,
                episode,
                bundle,
                show=show,
                episode_title=episode_title,
                source_hash=source_hash,
            )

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

    async def _run_reference_into_store(
        self,
        episode_key: UUID,
        episode: Episode,
        bundle: Bundle,
        *,
        show: Show,
        episode_title: str,
        source_hash: str,
    ) -> Episode:
        """PUT a media-root bundle's masters to the bucket, then persist.

        The store twin of :meth:`_run_reference`: discovery/probe/hash
        already happened on the media root (read-only, never written);
        each distinct file is stream-PUT to ``datasets/<workspace>/…``
        mirroring the managed layout, with its SHA-256 captured during
        the PUT stream, ``episode.toml`` is PUT as an object beside its
        local mirror, and the rows register managed. A failure mid-PUT
        leaves no DB-visible sources: only the objects this run wrote
        are deleted (a refresh shares its workspace prefix with
        labels/analysis objects that are not this run's to delete), the
        local workspace is removed and the episode marked failed, as in
        :meth:`_run_reference`'s local-mode cleanup. The bundle's
        absolute source paths point at the media root, which is only
        ever read.
        """

        store = self._store
        assert store is not None  # narrowed by _run_reference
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
        prefix = workspace_prefix_for(workspace)
        written: list[str] = []
        await self._set_status(episode_key, EpisodeStatus.INGESTING)
        try:
            stored: list[_StoredSource] = []
            digests: dict[str, str] = {}
            stored_paths: dict[Path, str] = {}
            used: set[str] = set()
            for source in bundle.sources:
                relative = stored_paths.get(source.path)
                if relative is None:
                    folder = _EPISODE_FOLDERS[source.kind]
                    filename = _unique_filename(
                        source.key, source.path.suffix, folder, used
                    )
                    relative = f"{folder}/{filename}"
                    result = await put_stream_file(
                        store, f"{prefix}/{relative}", source.path
                    )
                    written.append(f"{prefix}/{relative}")
                    digests[relative] = result.sha256
                    stored_paths[source.path] = relative
                sha = "" if source.stream_index is not None else digests[relative]
                stored.append(
                    _StoredSource(source=source, relative=relative, sha256=sha)
                )

            toml_bytes = await anyio.to_thread.run_sync(
                partial(
                    _render_manifest_bytes,
                    bundle,
                    stored,
                    title=episode_title,
                    language=bundle.language or show.language,
                )
            )
            await store.put_stream(
                episode_toml_key(prefix),
                io.BytesIO(toml_bytes),
                size_hint=len(toml_bytes),
            )
            written.append(episode_toml_key(prefix))
            await anyio.to_thread.run_sync(
                partial(_write_bytes_file, episode_dir / "episode.toml", toml_bytes)
            )
            await self._persist(
                episode_key,
                stored,
                workspace,
                bundle,
                source_hash,
                workspace=workspace,
            )
        except IntegrityError:
            await self._cleanup_written(episode_key, written, episode_dir)
            other = await self._uow.repo(EpisodeRepository).get_by_source_hash(
                show.id, source_hash
            )
            if other is not None:
                return await self._detail(other.id)
            raise InvalidOperationError(
                "this source is already attached to another episode"
            ) from None
        except DomainError:
            await self._cleanup_written(episode_key, written, episode_dir)
            raise
        except (OSError, BundleError, MediaError, ValueError) as exc:
            await self._cleanup_written(episode_key, written, episode_dir)
            raise InvalidMediaError(str(exc)) from exc
        except BaseException:
            await self._cleanup_written(episode_key, written, episode_dir)
            raise
        return await self._detail(episode_key)

    async def _cleanup_written(
        self, episode_id: UUID, written: Sequence[str], episode_dir: Path
    ) -> None:
        """Undo one reference-store run: its objects, its workspace, failed.

        Only the keys this run wrote are deleted - never a prefix sweep,
        because a refresh shares the workspace prefix with labels and
        analysis objects that predate the run.
        """

        if self._store is not None:
            with anyio.CancelScope(shield=True), suppress(Exception):
                for key in written:
                    await self._store.delete(key)
        with anyio.CancelScope(shield=True), suppress(Exception):
            await anyio.to_thread.run_sync(shutil.rmtree, episode_dir, True)
        try:
            await self._uow.rollback_if_idle()
        except Exception:  # noqa: BLE001 - cleanup must still try to mark failed
            logger.warning("could not roll back the failed ingest session", exc_info=True)
        await self._mark_failed(episode_id)

    async def _reingest_in_place(
        self,
        episode: Episode,
        bundle: Bundle,
        root: Path,
        *,
        base_relative: str | None = None,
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
            if base_relative is None:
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

    async def _cleanup_store(
        self, episode_id: UUID, prefix: str, local_dir: Path
    ) -> None:
        """List-and-delete a failed PUT prefix, remove the local mirror.

        Exhausts the prefix listing before deleting (a listing failure
        deletes nothing further and never masks the original error); the
        episode is then marked failed exactly like the local path. Orphaned
        objects from a crash between PUT and this cleanup are reaped by the
        datasets-prefix GC phase.
        """

        store = self._store
        if store is not None:
            with anyio.CancelScope(shield=True), suppress(Exception):
                keys: list[str] = []
                async for entry in store.list_objects(f"{prefix}/"):
                    if not entry.is_prefix:
                        keys.append(entry.key)
                for key in keys:
                    await store.delete(key)
        with anyio.CancelScope(shield=True), suppress(Exception):
            await anyio.to_thread.run_sync(shutil.rmtree, local_dir, True)
        try:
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


def _store_workspace(show_name: str, episode_title: str, episode_id: UUID) -> str:
    """The bucket workspace for one managed episode: slug + episode UUID.

    Slug-collision arbitration without a mkdir loop: the pending episode row
    already exists before any PUT, so its UUID makes the prefix unique per
    episode - same-slug concurrent ingests (different rows) can never
    interleave into one prefix. Re-ingesting the same failed row reuses its
    prefix, so its PUTs are idempotent overwrites of the same keys.
    """

    show_slug = slugify(show_name, fallback="show")
    episode_slug = slugify(episode_title, fallback="episode")
    return f"shows/{show_slug}/{episode_slug}-{episode_id.hex}"


def _render_manifest_bytes(
    bundle: Bundle,
    stored: Sequence[_StoredSource],
    *,
    title: str,
    language: str,
) -> bytes:
    """The ``episode.toml`` bytes for a store-mode ingest (via a temp dir)."""

    with tempfile.TemporaryDirectory(prefix="dossier-manifest-") as temporary:
        directory = Path(temporary)
        _write_manifest(bundle, directory, stored, title=title, language=language)
        return (directory / "episode.toml").read_bytes()


def _write_bytes_file(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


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
