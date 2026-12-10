"""Import reference-episode masters into the datasets bucket (Phase 2).

A *reference* episode keeps its masters on a read-only media root
(``source.root`` names the root, ``source.path`` is relative to it). This
service copies each such master into the object store at the managed key
it would have had as a managed episode - ``datasets/<episode.workspace>/
angles|audio/<file>``, the layout ingest writes for managed bundles - and
then flips the row(s) naming that file to managed (``root == ""``, the
workspace-relative path, the verified SHA-256 where the row carries one).
The episode row flips to ``managed`` (and forgets its media root) once its
last reference source converts, so the bucketed masters are GC-eligible
under the datasets sweep like any managed episode's.

Conversion is per file and fail-closed: the copy is verified (HEAD size
and SHA-256 - against the row digest when one exists, against the bytes
just hashed otherwise) before any row changes, an existing bucket object
with different content fails the file without touching it, and any
copy/verify/flip failure leaves every row of that file untouched (the
failure is recorded per file and the run continues). Re-runs are
idempotent: a file whose managed object already verifies is skipped and
only flipped. Media roots are only ever read.

The operator tool ``tools/import_reference_masters.py`` drives this
service; it is deliberately not an HTTP surface.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path, PurePosixPath
from typing import BinaryIO
from uuid import UUID

import anyio

from app.config import settings
from app.core.exceptions import (
    InvalidOperationError,
    NotFoundError,
    StorageError,
)
from app.media.roots import resolve_root_path
from app.media.storage import sha256_file_async, slugify
from app.models.episode import Episode
from app.repositories.episode import EpisodeRepository, SourceRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import BaseService
from app.services.workcache import managed_source_key
from app.storage import datasets_store, put_stream_file
from app.storage.base import CHUNK_SIZE, ObjectStore

_FOLDERS = {"angle": "angles", "mic": "audio", "mixed": "audio"}

# Fixed, secret-free failure reasons (relative paths only, never host paths).
_REASON_MISSING = "source file missing"
_REASON_MEDIA_ROOT = "media root unavailable"
_REASON_SHA = "sha256 mismatch"
_REASON_DIFFERS = "existing object differs"
_REASON_STORAGE = "object storage operation failed"
_REASON_LOCAL_READ = "local read failed"
_REASON_STREAM = "stream read failed"
_REASON_NO_WORKSPACE = "episode has no workspace"
_REASON_CHANGED = "source changed during import"
_REASON_FLIP = "row flip failed"
_REASON_KIND = "unknown source kind"
_REASON_KEY = "managed key invalid"


@dataclass(slots=True)
class ReferenceImportResult:
    """Counts for one conversion run (an episode, or the whole fleet)."""

    episodes_scanned: int = 0
    episodes_flipped: int = 0
    sources_scanned: int = 0
    files_scanned: int = 0
    files_copied: int = 0
    files_skipped_verified: int = 0
    files_failed: int = 0
    rows_flipped: int = 0
    bytes_copied: int = 0
    files_planned_copy: int = 0
    files_planned_skip: int = 0
    failures: list[tuple[str, str]] = field(default_factory=list)

    def record_failure(self, label: str, reason: str) -> None:
        self.files_failed += 1
        self.failures.append((label, reason))


@dataclass(frozen=True, slots=True)
class _SourceSnap:
    """Plain snapshot of one reference row, safe across the copy phase."""

    id: UUID
    kind: str
    key: str
    root: str
    path: str
    stream_index: int | None
    sha256: str


class ReferenceImportService(BaseService):
    """Copy reference masters into the bucket and flip their rows."""

    def __init__(
        self,
        uow: UnitOfWork,
        *,
        datasets_dir: Path | None = None,
        store: ObjectStore | None = None,
    ) -> None:
        super().__init__(uow)
        # datasets_dir is accepted for symmetry with the other services; the
        # conversion itself never resolves managed paths through it (bucket
        # keys are workspace-relative), but callers pass one place.
        self._datasets_dir = Path(
            settings.datasets_dir if datasets_dir is None else datasets_dir
        )
        self._store = datasets_store(settings, injected=store)

    async def convert_all(self, *, dry_run: bool = False) -> ReferenceImportResult:
        """Convert every episode that still has reference sources."""

        episodes = await self._uow.repo(
            EpisodeRepository
        ).list_all_with_sources()
        episode_ids = [
            episode.id
            for episode in episodes
            if any(source.root for source in episode.sources)
        ]
        await self._uow.end_read_transaction()
        result = ReferenceImportResult()
        for episode_id in episode_ids:
            self._absorb(
                result, await self.convert_episode(episode_id, dry_run=dry_run)
            )
        return result

    async def convert_episode(
        self, episode_id: UUID, *, dry_run: bool = False
    ) -> ReferenceImportResult:
        """Convert one episode's reference masters (per file, fail-closed)."""

        episode = await self._uow.repository(Episode).get(episode_id)
        if episode is None:
            raise NotFoundError("episode", episode_id)
        sources = await self._uow.repo(SourceRepository).list_for_episode(episode_id)
        workspace = (episode.workspace or "").strip().strip("/")
        snaps = [
            _SourceSnap(
                id=source.id,
                kind=source.kind,
                key=source.key,
                root=source.root,
                path=source.path,
                stream_index=source.stream_index,
                sha256=source.sha256 or "",
            )
            for source in sources
        ]
        # Long file I/O must not hold the read transaction's connection.
        await self._uow.end_read_transaction()

        result = ReferenceImportResult(episodes_scanned=1)
        reference = [snap for snap in snaps if snap.root]
        result.sources_scanned = len(reference)
        # Seed the name allocator with already-managed rows so a re-run
        # after a partial conversion assigns the same names it assigned
        # before (a flipped file keeps its name; the rest slot around it).
        used = {snap.path for snap in snaps if not snap.root}
        for group in _file_groups(reference):
            await self._convert_group(
                episode_id,
                workspace,
                group,
                used,
                result,
                dry_run=dry_run,
            )
        return result

    # ------------------------------------------------------------------ files

    async def _convert_group(
        self,
        episode_id: UUID,
        workspace: str,
        group: Sequence[_SourceSnap],
        used: set[str],
        result: ReferenceImportResult,
        *,
        dry_run: bool,
    ) -> None:
        store = self._store
        first = group[0]
        label = first.path
        result.files_scanned += 1
        if not workspace:
            result.record_failure(label, _REASON_NO_WORKSPACE)
            return
        folder = _FOLDERS.get(first.kind)
        if folder is None:
            result.record_failure(label, _REASON_KIND)
            return
        filename = _unique_filename(
            first.key, PurePosixPath(first.path).suffix, folder, workspace, used
        )
        new_path = f"{workspace}/{folder}/{filename}"
        key = managed_source_key(new_path)
        if key is None:
            result.record_failure(label, _REASON_KEY)
            return
        expected_sha = next((snap.sha256 for snap in group if snap.sha256), "")

        try:
            local_path = resolve_root_path(first.root, first.path)
        except InvalidOperationError:
            result.record_failure(label, _REASON_MEDIA_ROOT)
            return
        try:
            local_size = await anyio.to_thread.run_sync(
                partial(_file_size, local_path)
            )
        except _MissingFile:
            result.record_failure(label, _REASON_MISSING)
            return
        except OSError:
            result.record_failure(label, _REASON_LOCAL_READ)
            return

        try:
            local_sha = await sha256_file_async(local_path)
        except OSError:
            result.record_failure(label, _REASON_LOCAL_READ)
            return

        if dry_run:
            await self._plan_group(store, key, local_size, local_sha, label, result)
            return

        if expected_sha and local_sha != expected_sha:
            result.record_failure(label, _REASON_SHA)
            return

        try:
            head = await store.head(key)
            if head is not None:
                if head.size_bytes != local_size:
                    result.record_failure(label, _REASON_DIFFERS)
                    return
                if await _stored_sha256(store, key) != local_sha:
                    result.record_failure(label, _REASON_DIFFERS)
                    return
                result.files_skipped_verified += 1
            else:
                put = await put_stream_file(store, key, local_path)
                if (
                    put.sha256 != local_sha
                    or put.size_bytes != local_size
                    or put.key != key
                ):
                    result.record_failure(label, _REASON_SHA)
                    return
                verified = await store.head(key)
                if verified is None or verified.size_bytes != local_size:
                    result.record_failure(label, _REASON_STORAGE)
                    return
                result.files_copied += 1
                result.bytes_copied += local_size
        except StorageError:
            result.record_failure(label, _REASON_STORAGE)
            return
        except OSError:
            result.record_failure(label, _REASON_LOCAL_READ)
            return
        except Exception:  # noqa: BLE001 - one bad file never stops the run
            result.record_failure(label, _REASON_STREAM)
            return

        try:
            flipped = await self._flip_group(
                episode_id, group, new_path, local_sha, result
            )
        except Exception:  # noqa: BLE001 - one bad file never stops the run
            # The copied object stays in the bucket for a later
            # verified-skip run, and no counter was advanced (increments
            # happen only after the commit inside _flip_group). Roll the
            # session back when idle so flushed-but-uncommitted flip
            # writes from a failed commit can never be persisted by the
            # next file's transaction. The recorded reason is fixed
            # text, never the provider/DB error (secret-bearing).
            with suppress(Exception):
                await self._uow.rollback_if_idle()
            result.record_failure(label, _REASON_FLIP)
            return
        if not flipped:
            result.record_failure(label, _REASON_CHANGED)

    async def _plan_group(
        self,
        store: ObjectStore,
        key: str,
        local_size: int,
        local_sha: str,
        label: str,
        result: ReferenceImportResult,
    ) -> None:
        """Dry-run accounting: reads only, never writes, never flips.

        A same-size HEAD is *not* a verified skip: planned-skip requires
        the stored object's bytes to re-hash to the local digest (a
        read-only GET), exactly like the real run's adoption check. A
        same-size impostor is a planned mismatch failure, not a skip.
        """

        try:
            head = await store.head(key)
        except StorageError:
            result.record_failure(label, _REASON_STORAGE)
            return
        except Exception:  # noqa: BLE001 - one bad file never stops the run
            result.record_failure(label, _REASON_STREAM)
            return
        if head is None:
            result.files_planned_copy += 1
            return
        if head.size_bytes != local_size:
            result.record_failure(label, _REASON_DIFFERS)
            return
        try:
            stored_sha = await _stored_sha256(store, key)
        except StorageError:
            result.record_failure(label, _REASON_STORAGE)
            return
        except Exception:  # noqa: BLE001 - one bad file never stops the run
            result.record_failure(label, _REASON_STREAM)
            return
        if stored_sha == local_sha:
            result.files_planned_skip += 1
        else:
            result.record_failure(label, _REASON_DIFFERS)

    async def _flip_group(
        self,
        episode_id: UUID,
        group: Sequence[_SourceSnap],
        new_path: str,
        computed_sha: str,
        result: ReferenceImportResult,
    ) -> bool:
        """Flip one file's rows under the episode lock; False if they moved."""

        async with self._uow.transaction():
            episode = await self._uow.repo(EpisodeRepository).lock(episode_id)
            rows = await self._uow.repo(SourceRepository).list_for_episode(
                episode_id
            )
            by_id = {row.id: row for row in rows}
            for snap in group:
                row = by_id.get(snap.id)
                if row is None or row.root != snap.root or row.path != snap.path:
                    return False
            for snap in group:
                row = by_id[snap.id]
                row.root = ""
                row.path = new_path
                if row.stream_index is None:
                    row.sha256 = computed_sha
            flipped_episode = all(row.root == "" for row in rows)
            if flipped_episode:
                episode.storage = "managed"
                episode.media_root = ""
                episode.media_path = ""
            await self._uow.session.flush()
        # Counters advance only after the transaction commits: a failed
        # commit/flush raises out of the block above and must not report
        # rows as flipped.
        result.rows_flipped += len(group)
        if flipped_episode:
            result.episodes_flipped += 1
        return True

    @staticmethod
    def _absorb(
        target: ReferenceImportResult, source: ReferenceImportResult
    ) -> None:
        target.episodes_scanned += source.episodes_scanned
        target.episodes_flipped += source.episodes_flipped
        target.sources_scanned += source.sources_scanned
        target.files_scanned += source.files_scanned
        target.files_copied += source.files_copied
        target.files_skipped_verified += source.files_skipped_verified
        target.files_failed += source.files_failed
        target.rows_flipped += source.rows_flipped
        target.bytes_copied += source.bytes_copied
        target.files_planned_copy += source.files_planned_copy
        target.files_planned_skip += source.files_planned_skip
        target.failures.extend(source.failures)


class _MissingFile(Exception):
    """The reference source file is not a readable regular file."""


def _file_groups(snaps: Sequence[_SourceSnap]) -> list[list[_SourceSnap]]:
    """Group rows by the file they name, preserving repository order.

    Embedded-stream rows share their container file with the angle row, so
    one group is one copy even when several rows flip with it. Repository
    order is (kind, key, id), which puts an angle row first for a shared
    container - the same first-writer folder ingest uses for managed
    bundles.
    """

    groups: dict[tuple[str, str], list[_SourceSnap]] = {}
    order: list[tuple[str, str]] = []
    for snap in snaps:
        identity = (snap.root, snap.path)
        if identity not in groups:
            groups[identity] = []
            order.append(identity)
        groups[identity].append(snap)
    return [groups[identity] for identity in order]


def _unique_filename(
    key: str, suffix: str, folder: str, workspace: str, used: set[str]
) -> str:
    """The managed filename for one file, unique within the episode.

    Mirrors ingest's managed layout (slug of the source key plus suffix,
    ``-2``/``-3`` on collisions); ``used`` holds full managed paths and is
    updated in place.
    """

    stem = slugify(key, fallback="source", max_length=60)
    extension = (suffix or ".bin").lower()
    name = f"{stem}{extension}"
    index = 2
    while f"{workspace}/{folder}/{name}" in used:
        name = f"{stem}-{index}{extension}"
        index += 1
    used.add(f"{workspace}/{folder}/{name}")
    return name


def _file_size(path: Path) -> int:
    if not path.is_file():
        raise _MissingFile
    return path.stat().st_size


def _hash_stream(stream: BinaryIO) -> str:
    digest = hashlib.sha256()
    while chunk := stream.read(CHUNK_SIZE):
        digest.update(chunk)
    return digest.hexdigest()


async def _stored_sha256(store: ObjectStore, key: str) -> str:
    """SHA-256 of a stored object, read through its sync stream in a thread."""

    streamed = await store.get_stream(key)
    try:
        return await anyio.to_thread.run_sync(partial(_hash_stream, streamed.stream))
    finally:
        with anyio.CancelScope(shield=True), suppress(Exception):
            await anyio.to_thread.run_sync(streamed.stream.close)


__all__ = ["ReferenceImportResult", "ReferenceImportService"]
