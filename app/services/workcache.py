"""Resolve stored sources to local files through the working-set cache.

This is the subprocess seam of Phase 4: services that hand media to
FilmCraft, ffmpeg, ffprobe or OpenCV ask here for a real local path. In
local mode (no object store) the answer is exactly :func:`source_file`'s
path. In object-store mode a source whose bucket object exists at its
managed key is materialized into the working-set cache and pinned for the
job's duration; a source with no bucket object falls back to its local
file - the pre-cutover layout the Phase 2/3 suites (and a deployment
mid-copy) still have. Converted reference masters carry ``root == ""``
with their workspace-relative path, so they pin exactly like managed
masters; an unconverted reference source derives its key from its
root-relative path, which the conversion writes under the episode
workspace prefix instead - so its lookup misses and it keeps resolving
on its read-only media-root filesystem.

Validity is the cache's HEAD + SHA rule (see :mod:`app.storage.cache`): the
expected digest is the row's recorded SHA-256 (shared by every row naming
the same file), so a corrupt or replaced cache entry is refetched, never
trusted by existence. Pins are released in shielded ``finally`` blocks by
the context managers here, including on cancellation.

Production services share one process-wide cache instance per
``(root, cap)`` (:func:`working_set_cache` singleton): queue handlers build
a fresh service per job, so per-job instances would defeat in-process pin
summing and preflight accounting between concurrent jobs.
"""

from __future__ import annotations

import threading
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Protocol
from uuid import UUID

import anyio

from app.config import settings
from app.core.exceptions import StorageError
from app.services.paths import DATASETS_KEY_PREFIX, source_file
from app.storage.base import ObjectStore, validate_object_key
from app.storage.cache import CacheRequest, WorkingSetCache


class CacheSourceLike(Protocol):
    """Anything carrying a media root, a stored path and its row digest."""

    @property
    def id(self) -> UUID: ...

    @property
    def root(self) -> str: ...

    @property
    def path(self) -> str: ...


class CacheResourceLike(Protocol):
    """Anything carrying a resource row's blob path and digest."""

    @property
    def id(self) -> UUID: ...

    @property
    def storage_path(self) -> str: ...

    @property
    def sha256(self) -> str: ...

    @property
    def archived(self) -> bool: ...


# Process-wide singleton keyed by (resolved root, byte cap): queue handlers
# construct a fresh service per job, so pins/preflight accounting must live
# on one shared instance per (root, cap) or concurrent jobs in this process
# cannot see each other's pins. Injected instances (tests) bypass it.
_cache_registry: dict[tuple[str, int], WorkingSetCache] = {}
_cache_registry_lock = threading.Lock()


def working_set_cache(
    store: ObjectStore | None,
    injected: WorkingSetCache | None = None,
    *,
    cache_dir: Path | None = None,
    max_bytes: int | None = None,
) -> WorkingSetCache | None:
    """The cache for ``store``: injected wins, else the process singleton.

    ``None`` when there is no object store (local mode never touches the
    cache) - callers then keep their established filesystem paths.
    """

    if injected is not None:
        return injected
    if store is None:
        return None
    root = settings.storage_cache_dir if cache_dir is None else cache_dir
    cap = settings.storage_cache_max_bytes if max_bytes is None else max_bytes
    key = (str(Path(root).resolve()), cap)
    with _cache_registry_lock:
        existing = _cache_registry.get(key)
        if existing is None:
            existing = WorkingSetCache(Path(root), max_bytes=cap)
            _cache_registry[key] = existing
        return existing


def managed_source_key(source_path: str) -> str | None:
    """The datasets bucket key for one managed ``source.path``, or None."""

    try:
        return validate_object_key(f"{DATASETS_KEY_PREFIX}/{source_path}")
    except StorageError:
        return None


def _sha_by_path(sources: Sequence[CacheSourceLike]) -> dict[str, str]:
    """First non-empty row digest per stored path (stream rows carry "")."""

    digests: dict[str, str] = {}
    for source in sources:
        digest = str(getattr(source, "sha256", "") or "")
        if digest and source.path not in digests:
            digests[source.path] = digest
    return digests


async def _classify(
    store: ObjectStore,
    sources: Sequence[CacheSourceLike],
    digest_sources: Sequence[CacheSourceLike] | None = None,
) -> tuple[list[CacheRequest], dict[str, str]]:
    """Bucket requests for managed objects that exist; paths that are local.

    ``digest_sources`` (default: ``sources``) supplies sibling row digests
    for files whose own row carries none (embedded-stream rows): pinning a
    stream source alone must still verify the file SHA-256 recorded on its
    angle/mixed sibling row.
    """

    digests = _sha_by_path(sources if digest_sources is None else digest_sources)
    requests: list[CacheRequest] = []
    bucket_paths: dict[str, str] = {}  # stored path -> bucket key
    local_paths: set[str] = set()
    for source in sources:
        if source.path in bucket_paths or source.path in local_paths:
            continue
        key = managed_source_key(source.path)
        if key is not None and await store.head(key) is not None:
            bucket_paths[source.path] = key
            requests.append(
                CacheRequest(
                    store,
                    key,
                    expect_sha256=digests.get(source.path) or None,
                )
            )
        else:
            local_paths.add(source.path)
    return requests, {**bucket_paths, **{path: path for path in local_paths}}


async def pin_sources(
    store: ObjectStore | None,
    cache: WorkingSetCache | None,
    datasets_dir: Path,
    sources: Sequence[CacheSourceLike],
    *,
    digest_sources: Sequence[CacheSourceLike] | None = None,
) -> tuple[dict[UUID, Path], list[Path]]:
    """Resolve every source, pinning the bucket-backed ones in the cache.

    Returns ``(paths by source id, pinned cache paths)``; the caller owns
    one ``cache.unpin(pinned)`` (plus eviction) when the paths are done.
    Local-mode and legacy-local resolutions pin nothing. ``digest_sources``
    supplies sibling digests when ``sources`` is a pin subset (see
    :func:`_classify`).
    """

    if store is None or cache is None:
        return {source.id: source_file(datasets_dir, source) for source in sources}, []
    requests, kinds = await _classify(store, sources, digest_sources)
    resolved: dict[UUID, Path] = {}
    pinned: list[Path] = []
    if requests:
        materialized = await cache.pin_and_materialize(requests)
        by_stored: dict[str, Path] = {}
        for request, path in zip(requests, materialized, strict=True):
            stored = request.key.removeprefix(f"{DATASETS_KEY_PREFIX}/")
            by_stored[stored] = path
            if path not in pinned:
                pinned.append(path)
    else:
        by_stored = {}
    for source in sources:
        if source.path in by_stored:
            resolved[source.id] = by_stored[source.path]
        elif kinds.get(source.path) == source.path and source.path not in by_stored:
            resolved[source.id] = source_file(datasets_dir, source)
        else:  # pragma: no cover - _classify accounted for every path
            resolved[source.id] = source_file(datasets_dir, source)
    return resolved, pinned


@asynccontextmanager
async def pinned_source_paths(
    store: ObjectStore | None,
    cache: WorkingSetCache | None,
    datasets_dir: Path,
    sources: Sequence[CacheSourceLike],
    *,
    digest_sources: Sequence[CacheSourceLike] | None = None,
) -> AsyncIterator[dict[UUID, Path]]:
    """``pin_sources`` scoped to a ``with`` block, unpinned shielded."""

    paths, pinned = await pin_sources(
        store, cache, datasets_dir, sources, digest_sources=digest_sources
    )
    try:
        yield paths
    finally:
        if pinned and cache is not None:
            cache.unpin(pinned)
            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(cache.evict)


@asynccontextmanager
async def pinned_source_path(
    store: ObjectStore | None,
    cache: WorkingSetCache | None,
    datasets_dir: Path,
    sources: Sequence[CacheSourceLike],
    source_id: UUID,
    *,
    digest_sources: Sequence[CacheSourceLike] | None = None,
) -> AsyncIterator[Path]:
    """One source's pinned local path (``sources`` supplies sibling digests)."""

    async with pinned_source_paths(
        store, cache, datasets_dir, sources, digest_sources=digest_sources
    ) as paths:
        yield paths[source_id]


async def pin_resources(
    store: ObjectStore | None,
    cache: WorkingSetCache | None,
    resources_dir: Path,
    records: Sequence[CacheResourceLike],
) -> tuple[dict[UUID, Path], list[Path]]:
    """Resolve resource blobs like :func:`pin_sources` (bucket or local).

    Bucket blobs land at ``resources/<storage_path>`` below the cache root;
    a record with no bucket object keeps its local resources-dir path when
    that file exists, and is omitted otherwise (selection then warns, or
    flags a missing end card, exactly as for an absent local blob).
    """

    if store is None or cache is None:
        return {}, []
    requests: list[CacheRequest] = []
    by_id_key: dict[UUID, str] = {}
    resolved: dict[UUID, Path] = {}
    for record in records:
        if record.archived:
            continue
        try:
            validate_object_key(record.storage_path)
        except StorageError:
            continue
        if await store.head(record.storage_path) is not None:
            by_id_key[record.id] = record.storage_path
            requests.append(
                CacheRequest(
                    store,
                    record.storage_path,
                    expect_sha256=record.sha256 or None,
                    cache_relpath=f"resources/{record.storage_path}",
                )
            )
        else:
            local = resources_dir.joinpath(*record.storage_path.split("/"))
            if local.is_file():
                resolved[record.id] = local
    if requests:
        materialized = await cache.pin_and_materialize(requests)
        pinned: list[Path] = []
        seen_keys: set[str] = set()
        for record in records:
            key = by_id_key.get(record.id)
            if key is None:
                continue
            index = next(
                i for i, request in enumerate(requests) if request.key == key
            )
            path = materialized[index]
            resolved[record.id] = path
            if key not in seen_keys:
                seen_keys.add(key)
                pinned.append(path)
        return resolved, pinned
    return resolved, []


@asynccontextmanager
async def pinned_resources(
    store: ObjectStore | None,
    cache: WorkingSetCache | None,
    resources_dir: Path,
    records: Sequence[CacheResourceLike],
) -> AsyncIterator[dict[UUID, Path]]:
    """``pin_resources`` scoped to a ``with`` block, unpinned shielded."""

    paths, pinned = await pin_resources(store, cache, resources_dir, records)
    try:
        yield paths
    finally:
        if pinned and cache is not None:
            cache.unpin(pinned)
            with anyio.CancelScope(shield=True), suppress(Exception):
                await anyio.to_thread.run_sync(cache.evict)


__all__ = [
    "CacheResourceLike",
    "CacheSourceLike",
    "managed_source_key",
    "pin_resources",
    "pin_sources",
    "pinned_resources",
    "pinned_source_path",
    "pinned_source_paths",
    "working_set_cache",
]
