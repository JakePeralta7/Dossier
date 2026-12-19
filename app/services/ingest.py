"""Synchronous ingest: discover, probe, hash, store and persist an episode.

M2 calls this from an HTTP request; M3 will call the same service from a queue
task. It is deliberately transport-neutral: no FastAPI, no HTTP errors, no
``select()``.

Long file I/O runs on worker threads and never inside a database transaction.
The order is deliberate:

1. discover and probe the bundle (no database),
2. hash the program source (captured during staging) and let the
   partial unique index dedupe,
3. commit a pending row, then move it to ``ingesting``,
4. copy/move files and write ``episode.toml`` (no transaction),
5. commit sources, duration, hash and ``status = ready``.

Step 4 PUTs each file to the bucket (hash captured during the PUT
stream); the persist order is unchanged and ``episode.toml`` is PUT as an
object beside its local mirror.
"""

from __future__ import annotations

import io
import logging
import shutil
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from uuid import UUID

import anyio

from app.config import settings
from app.core.enums import EpisodeStatus, SourceKind
from app.core.exceptions import (
    DomainError,
    InvalidMediaError,
    InvalidOperationError,
    NotFoundError,
    StorageNotFoundError,
)
from app.media.bundle import (
    SPEC_NAME,
    Bundle,
    BundleError,
)
from app.media.probe import MediaError
from app.media.storage import (
    UploadItem,
    relative_to,
    stage_uploads_with_digests,
)
from app.models.episode import Episode
from app.models.show import Show
from app.models.source import Source
from app.repositories.episode import EpisodeRepository, SourceRepository
from app.repositories.job import JobRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import BaseService
from app.services.ingest_persist import IngestPersist
from app.services.ingest_persist import _dedupe as _dedupe
from app.services.ingest_store import IngestStore
from app.services.ingest_store import _hash_in_place as _hash_in_place
from app.services.ingest_store import _render_manifest_bytes as _render_manifest_bytes
from app.services.ingest_store import _staged_known_digests as _staged_known_digests
from app.services.ingest_store import _StoredSource as _StoredSource
from app.services.ingest_store import _unlink_if_present as _unlink_if_present
from app.services.ingest_store import _write_bytes_file as _write_bytes_file
from app.services.paths import (
    episode_toml_key,
    resolve_workspace_prefix,
    workspace_relative,
)
from app.services.seasons import SeasonService
from app.services.workcache import (
    pinned_source_paths,
    working_set_cache,
)
from app.storage import datasets_store
from app.storage.base import ObjectStore
from app.storage.cache import CacheRequest, WorkingSetCache

logger = logging.getLogger("dossier.ingest")

_ACTIVE_STATUSES = frozenset({EpisodeStatus.PENDING.value, EpisodeStatus.FAILED.value})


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
        self._datasets_dir = Path(settings.datasets_dir if datasets_dir is None else datasets_dir)
        self._upload_dir = Path(settings.upload_dir if upload_dir is None else upload_dir)
        # Phase 4: with a datasets store, managed masters are PUT to the
        # bucket (never copied locally) and episode.toml is PUT as an object
        # beside a local mirror copy, so workspace resolution and training
        # discovery see the same bundle in both modes. Without a store the
        # established local copy path below is byte-identical.
        self._store = datasets_store(settings, injected=store)
        self._cache = working_set_cache(self._store, cache)
        self._store_impl = IngestStore(self)
        self._persist_impl = IngestPersist(self)

    @property
    def _write_bytes_file(self) -> Callable[[Path, bytes], None]:
        """Patch seam: resolve this module's _write_bytes_file at call time."""
        return _write_bytes_file

    async def create_from_upload(
        self,
        show_id: UUID,
        title: str,
        uploads: Sequence[UploadItem],
        *,
        season_id: UUID,
    ) -> tuple[Episode, bool]:
        """Stage multipart files under ``upload_dir``, ingest, then clean up.

        Returns ``(episode, already_existed)``: when the uploaded program
        file's hash matches an existing episode of the show, the existing
        episode is returned unchanged with the flag set and nothing from
        the new upload is imported.
        """

        show = await self._uow.repository(Show).require(show_id)
        # Validate the season before staging anything: a bad target must
        # never leave staged files or a half-created episode behind.
        await SeasonService(self._uow).require_for_show(show_id, season_id)
        try:
            temp_root, root, staged_digests = await anyio.to_thread.run_sync(
                partial(
                    stage_uploads_with_digests,
                    uploads,
                    self._upload_dir,
                    max_files=settings.upload_max_files,
                    max_bytes=settings.upload_max_bytes,
                )
            )
        except (OSError, ValueError) as exc:
            raise InvalidOperationError(str(exc)) from exc

        try:
            # Staging hashed every file during its copy pass; discovery and
            # the program-hash dedupe check reuse those digests instead of
            # re-reading the staged bundle (one saved read per file, two
            # for the program source, which was hashed twice before).
            known_sha256 = await anyio.to_thread.run_sync(
                partial(_staged_known_digests, temp_root, staged_digests)
            )
            bundle = await self._discover(root, known_sha256)
            return await self._create_episode(
                show,
                title,
                bundle,
                move=True,
                season_id=season_id,
                known_sha256=known_sha256,
            )
        finally:
            await anyio.to_thread.run_sync(shutil.rmtree, temp_root, True)

    async def ingest(self, episode_id: UUID, *, rebuild: bool = False) -> Episode:
        """Re-run ingest for a pending/failed episode.

        The episode is re-probed in place from the bucket when it already
        has sources; a failed episode with no sources needs a fresh upload
        instead. ``rebuild`` lifts the pending/failed restriction so a ready
        episode can re-derive its sources after a discovery fix; it is
        refused while the episode has queued or running jobs, because those
        may be reading the sources about to be replaced. Operator labels do
        not block a rebuild: angle rows keep their ids, so labels attached
        to them survive it.
        """

        episodes = self._uow.repository(Episode)
        episode = await episodes.require(episode_id)
        if episode.status == EpisodeStatus.INGESTING.value:
            raise InvalidOperationError(f"episode {episode_id} is already ingesting")
        if rebuild:
            await self._refuse_unsafe_rebuild(episode_id)
        elif episode.status not in _ACTIVE_STATUSES:
            raise InvalidOperationError(
                f"episode {episode_id} is {episode.status!r}; only pending or failed "
                "episodes can be re-ingested"
            )

        sources = await self._uow.repo(SourceRepository).list_for_episode(episode_id)
        prefix = await resolve_workspace_prefix(self._store, episode, sources)
        cache = self._cache
        # A rebuild re-derives the layout, so the stored manifest (which pins
        # the old one) is not read; the stale local copy is removed below.
        pins = [] if rebuild else [CacheRequest(self._store, episode_toml_key(prefix))]
        try:
            async with (
                pinned_source_paths(self._store, cache, sources),
                cache.pinned(pins),
            ):
                bundle_root = cache.path_for(prefix)
                if rebuild:
                    await anyio.to_thread.run_sync(
                        partial(_unlink_if_present, bundle_root / SPEC_NAME)
                    )
                bundle = await self._discover(bundle_root)
                return await self._reingest_in_place(
                    episode,
                    bundle,
                    bundle_root,
                    base_relative=workspace_relative(prefix),
                    prefix=prefix,
                )
        except StorageNotFoundError:
            # A missing bucket object (source or episode.toml) is a domain
            # failure at this boundary - the stored bundle cannot be
            # re-ingested - not a raw storage 500. Fixed message only.
            raise InvalidOperationError(
                "episode source is missing from object storage; "
                "re-ingest it from the original source files"
            ) from None

    async def _refuse_unsafe_rebuild(self, episode_id: UUID) -> None:
        """A ready episode may rebuild sources only when nothing is running."""

        active = await self._uow.repo(JobRepository).active_for_episode(episode_id)
        if active:
            kinds = ", ".join(sorted({job.kind for job in active}))
            raise InvalidOperationError(
                f"episode {episode_id} has queued or running jobs ({kinds}); "
                "wait for them to finish before rebuilding its sources"
            )

    async def _create_episode(
        self,
        show: Show,
        title: str,
        bundle: Bundle,
        *,
        move: bool,
        season_id: UUID,
        known_sha256: Mapping[Path, str] | None = None,
    ) -> tuple[Episode, bool]:
        source_hash = await self._program_hash(bundle, known_sha256)
        existing = await self._uow.repo(EpisodeRepository).get_by_source_hash(show.id, source_hash)
        if existing is not None:
            return await self._detail(existing.id), True

        episode_title = (title or "").strip() or bundle.suggested_title
        async with self._uow.transaction():
            episode = await self._uow.repository(Episode).add(
                Episode(
                    show_id=show.id,
                    season_id=season_id,
                    title=episode_title,
                    status=EpisodeStatus.PENDING.value,
                )
            )
        return await self._run_into_new_directory(
            episode,
            bundle,
            move=move,
            show=show,
            title=episode_title,
            known_source_hash=source_hash,
        )

    async def _run_into_new_directory(
        self,
        episode: Episode,
        bundle: Bundle,
        *,
        move: bool,
        show: Show | None = None,
        title: str | None = None,
        known_source_hash: str | None = None,
    ) -> tuple[Episode, bool]:
        show = show or await self._uow.repository(Show).require(episode.show_id)
        episode_title = title or episode.title or bundle.suggested_title
        source_hash = known_source_hash or await self._program_hash(bundle)
        episode_key = episode.id

        other = await self._uow.repo(EpisodeRepository).get_by_source_hash(show.id, source_hash)
        if other is not None and other.id != episode_key:
            # A concurrent or earlier ingest already owns this program source.
            await self._mark_failed(episode_key)
            return await self._detail(other.id), True

        return await self._run_into_store(
            episode_key,
            bundle,
            show=show,
            episode_title=episode_title,
            source_hash=source_hash,
        )

    async def _run_into_store(
        self,
        episode_key: UUID,
        bundle: Bundle,
        *,
        show: Show,
        episode_title: str,
        source_hash: str,
    ) -> tuple[Episode, bool]:
        return await self._store_impl._run_into_store(
            episode_key, bundle, show=show, episode_title=episode_title, source_hash=source_hash
        )

    async def _reingest_in_place(
        self,
        episode: Episode,
        bundle: Bundle,
        root: Path,
        *,
        base_relative: str | None = None,
        prefix: str | None = None,
    ) -> Episode:
        source_hash = await self._program_hash(bundle)
        existing = await self._uow.repo(EpisodeRepository).get_by_source_hash(
            episode.show_id, source_hash
        )
        if existing is not None and existing.id != episode.id:
            raise InvalidOperationError("another episode in this show already uses this source")

        original_status = episode.status
        bucket_manifest_failed = False
        try:
            stored = await anyio.to_thread.run_sync(partial(_hash_in_place, bundle, root))
            if base_relative is None:
                base_relative = await anyio.to_thread.run_sync(
                    relative_to, self._datasets_dir, root
                )
            await self._set_status(episode.id, EpisodeStatus.INGESTING)
            # Manifest first, mirroring _run_into_store: PUT episode.toml
            # (bucket + local mirror) before the DB transaction, so a PUT
            # failure leaves the stored sources and the manifest describing
            # the same layout. The two writes are separate failure phases:
            # a failure before the bucket PUT completes happened before any
            # DB-visible (or bucket-visible) change, so the prior status is
            # restored on abort below; a local-mirror failure after a
            # successful PUT leaves the bucket describing the new layout
            # while DB rows are still the old ones, so it must mark the
            # episode failed loudly instead of restoring ``ready``.
            # Pre-existing objects are kept either way.
            if prefix is not None:
                try:
                    show = await self._uow.repository(Show).require(episode.show_id)
                    toml_bytes = await anyio.to_thread.run_sync(
                        partial(
                            _render_manifest_bytes,
                            bundle,
                            stored,
                            title=episode.title,
                            language=bundle.language or show.language,
                        )
                    )
                    await self._store.put_stream(
                        episode_toml_key(prefix),
                        io.BytesIO(toml_bytes),
                        size_hint=len(toml_bytes),
                    )
                except BaseException:
                    bucket_manifest_failed = True
                    raise
                await anyio.to_thread.run_sync(
                    partial(_write_bytes_file, root / SPEC_NAME, toml_bytes)
                )
            async with self._uow.transaction():
                current = await self._uow.repository(Episode).require(episode.id)
                existing_sources = list(
                    await self._uow.repo(SourceRepository).list_for_episode(episode.id)
                )
                # Angle rows are kept: face tracks point at them, so keeping the
                # row id preserves face analysis, matches and labels across a
                # source rebuild. Only the audio-stream rows (and any derived
                # mix) are re-derived.
                preserved_angles = {
                    row.id for row in existing_sources if row.kind == SourceKind.ANGLE
                }
                for row in existing_sources:
                    if row.id not in preserved_angles:
                        await self._uow.session.delete(row)
                await self._uow.session.flush()
                for entry in _dedupe(stored):
                    if entry.source.kind == SourceKind.ANGLE:
                        continue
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
                await self._uow.session.flush()
        except DomainError:
            await self._abort_reingest(
                episode.id, original_status, restore_status=bucket_manifest_failed
            )
            raise
        except (OSError, BundleError, MediaError, ValueError) as exc:
            await self._abort_reingest(
                episode.id, original_status, restore_status=bucket_manifest_failed
            )
            raise InvalidMediaError(str(exc)) from exc
        except BaseException:
            await self._abort_reingest(
                episode.id, original_status, restore_status=bucket_manifest_failed
            )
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
    ) -> None:
        return await self._persist_impl._persist(
            episode_id, stored, base_relative, bundle, source_hash, workspace=workspace
        )

    async def _discover(self, root: Path, known_sha256: Mapping[Path, str] | None = None) -> Bundle:
        return await self._persist_impl._discover(root, known_sha256)

    async def _program_hash(
        self, bundle: Bundle, known_sha256: Mapping[Path, str] | None = None
    ) -> str:
        return await self._persist_impl._program_hash(bundle, known_sha256)

    async def _set_status(self, episode_id: UUID, status: EpisodeStatus) -> None:
        async with self._uow.transaction():
            episode = await self._uow.repository(Episode).require(episode_id)
            episode.status = status.value

    async def _mark_failed(self, episode_id: UUID) -> None:
        try:
            await self._set_status(episode_id, EpisodeStatus.FAILED)
        except Exception:  # noqa: BLE001 - never mask the original failure
            logger.exception("could not mark episode %s failed", episode_id)

    async def _abort_reingest(
        self, episode_id: UUID, original_status: str, *, restore_status: bool
    ) -> None:
        """Fail a re-ingest without masking the original error.

        A bucket-manifest-write failure precedes any successful PUT and
        the DB transaction, so the episode's prior status is restored and
        nothing DB-visible changes. Any later failure — including a
        local-mirror failure after a successful bucket PUT, where the
        bucket already describes the new layout while DB rows are still
        the old ones — marks the episode failed, as before.
        """

        if not restore_status:
            await self._mark_failed(episode_id)
            return
        try:
            await self._set_status(episode_id, EpisodeStatus(original_status))
        except Exception:  # noqa: BLE001 - never mask the original failure
            logger.exception("could not restore episode %s status", episode_id)

    async def _cleanup_store(self, episode_id: UUID, prefix: str, local_dir: Path) -> None:
        return await self._store_impl._cleanup_store(episode_id, prefix, local_dir)

    async def _detail(self, episode_id: UUID) -> Episode:
        episode = await self._uow.repo(EpisodeRepository).with_sources(episode_id)
        if episode is None:
            raise NotFoundError("episode", episode_id)
        return episode

    @staticmethod
    def _source_row(
        episode_id: UUID,
        entry: _StoredSource,
        relative: str,
        kind: str,
    ) -> Source:
        return IngestPersist._source_row(episode_id, entry, relative, kind)


__all__ = ["IngestService"]
