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
import tempfile
from collections.abc import Mapping, Sequence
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
    StorageNotFoundError,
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
    relative_to,
    sha256_file,
    sha256_file_async,
    slugify,
    stage_uploads_with_digests,
    write_episode_toml,
)
from app.models.episode import Episode
from app.models.show import Show
from app.models.source import Source
from app.repositories.episode import EpisodeRepository, SourceRepository
from app.repositories.job import JobRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import BaseService
from app.services.paths import (
    episode_toml_key,
    resolve_workspace_prefix,
    workspace_prefix_for,
    workspace_relative,
)
from app.services.seasons import SeasonService
from app.services.workcache import (
    pinned_source_paths,
    working_set_cache,
)
from app.storage import datasets_store, put_stream_file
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
        self._store = datasets_store(settings, injected=store)
        self._cache = working_set_cache(self._store, cache)

    # ------------------------------------------------------------------ entry points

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
                show, title, bundle, move=True, season_id=season_id,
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
            raise InvalidOperationError(
                f"episode {episode_id} is already ingesting"
            )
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

    # ------------------------------------------------------------------ orchestration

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
        existing = await self._uow.repo(EpisodeRepository).get_by_source_hash(
            show.id, source_hash
        )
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
            episode, bundle, move=move, show=show, title=episode_title,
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

        other = await self._uow.repo(EpisodeRepository).get_by_source_hash(
            show.id, source_hash
        )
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

        # Capture before any await/rollback: the IntegrityError handler
        # below runs after rollback expires ORM state, where touching
        # show.id would raise MissingGreenlet instead of deduping.
        show_id = show.id
        store = self._store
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
                show_id, source_hash
            )
            if other is not None:
                return await self._detail(other.id), True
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
        return await self._detail(episode_key), False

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
            raise InvalidOperationError(
                "another episode in this show already uses this source"
            )

        original_status = episode.status
        bucket_manifest_failed = False
        try:
            stored = await anyio.to_thread.run_sync(
                partial(_hash_in_place, bundle, root)
            )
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
                    row.id for row in existing_sources if row.kind == "angle"
                }
                for row in existing_sources:
                    if row.id not in preserved_angles:
                        await self._uow.session.delete(row)
                await self._uow.session.flush()
                for entry in _dedupe(stored):
                    if entry.source.kind == "angle":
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
        async with self._uow.transaction():
            episode = await self._uow.repository(Episode).require(episode_id)
            existing_sources = await self._uow.repo(
                SourceRepository
            ).list_for_episode(episode_id)
            for row in existing_sources:
                await self._uow.session.delete(row)
            await self._uow.session.flush()
            for entry in _dedupe(stored):
                self._uow.session.add(
                    self._source_row(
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

    # ------------------------------------------------------------------ helpers

    async def _discover(
        self, root: Path, known_sha256: Mapping[Path, str] | None = None
    ) -> Bundle:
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


# --------------------------------------------------------------------------- file work


def _staged_known_digests(
    temp_root: Path, digests: Mapping[str, str]
) -> dict[Path, str]:
    """Map staged digests (by upload-relative path) to staged file paths.

    Both the staged path and its resolved form are keyed so bundle sources
    (which discovery resolves) hit without further filesystem access here.
    """

    known: dict[Path, str] = {}
    for relative, digest in digests.items():
        staged = temp_root / relative
        known[staged] = digest
        known[staged.resolve()] = digest
    return known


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


def _unlink_if_present(path: Path) -> None:
    path.unlink(missing_ok=True)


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


__all__ = ["IngestService"]
