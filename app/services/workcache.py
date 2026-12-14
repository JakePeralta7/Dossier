"""Resolve stored sources to local files through the working-set cache.

This is the subprocess seam: services that hand media to FilmCraft, ffmpeg,
ffprobe or OpenCV ask here for a real local path. S3 is the only store of
record, so a source's bucket object at its managed key is materialized
into the working-set cache and pinned for the job's duration; a missing
bucket object fails visibly (``StorageNotFoundError`` from the cache fill)
instead of falling back to any local file.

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
from app.core.exceptions import StorageError, StorageNotFoundError
from app.services.paths import DATASETS_KEY_PREFIX
from app.storage.base import ObjectStore, validate_object_key
from app.storage.cache import CacheRequest, WorkingSetCache


class CacheSourceLike(Protocol):
    """Anything carrying a stored path and its row digest."""

    @property
    def id(self) -> UUID: ...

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
    store: ObjectStore,
    injected: WorkingSetCache | None = None,
    *,
    cache_dir: Path | None = None,
    max_bytes: int | None = None,
) -> WorkingSetCache:
    """The cache for ``store``: injected wins, else the process singleton."""

    if injected is not None:
        return injected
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


async def presigned_source_url(
    store: ObjectStore,
    source: CacheSourceLike,
    *,
    expires_s: int | None = None,
) -> str | None:
    """A mint-per-use presigned GET URL for one source, or None to pin instead.

    The URL is a bearer credential: return it to the caller for immediate
    in-memory use only - never persist it and never log it (or anything
    derived from it). A missing object or invalid managed key raises
    ``StorageNotFoundError`` exactly like the pinned path (:func:`_classify`);
    a store without the ``presigned_get`` capability returns ``None`` so the
    caller falls back to the pinned working-set copy.
    """

    key = managed_source_key(source.path)
    if key is None or await store.head(key) is None:
        raise StorageNotFoundError("object was not found in object storage")
    if not store.capabilities.presigned_get:
        return None
    return await store.presigned_get_url(
        key, expires_s=expires_s or settings.storage_presigned_url_ttl_s
    )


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
) -> list[CacheRequest]:
    """Bucket requests for every distinct stored path (all must exist).

    ``digest_sources`` (default: ``sources``) supplies sibling row digests
    for files whose own row carries none (embedded-stream rows): pinning a
    stream source alone must still verify the file SHA-256 recorded on its
    angle/mixed sibling row.
    """

    digests = _sha_by_path(sources if digest_sources is None else digest_sources)
    requests: list[CacheRequest] = []
    seen: set[str] = set()
    for source in sources:
        if source.path in seen:
            continue
        seen.add(source.path)
        key = managed_source_key(source.path)
        if key is None or await store.head(key) is None:
            raise StorageNotFoundError("object was not found in object storage")
        requests.append(
            CacheRequest(
                store,
                key,
                expect_sha256=digests.get(source.path) or None,
            )
        )
    return requests


async def pin_sources(
    store: ObjectStore,
    cache: WorkingSetCache,
    sources: Sequence[CacheSourceLike],
    *,
    digest_sources: Sequence[CacheSourceLike] | None = None,
) -> tuple[dict[UUID, Path], list[Path]]:
    """Resolve every source, pinning its bucket object in the cache.

    Returns ``(paths by source id, pinned cache paths)``; the caller owns
    one ``cache.unpin(pinned)`` (plus eviction) when the paths are done.
    ``digest_sources`` supplies sibling digests when ``sources`` is a pin
    subset (see :func:`_classify`).
    """

    requests = await _classify(store, sources, digest_sources)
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
        resolved[source.id] = by_stored[source.path]
    return resolved, pinned


@asynccontextmanager
async def pinned_source_paths(
    store: ObjectStore,
    cache: WorkingSetCache,
    sources: Sequence[CacheSourceLike],
    *,
    digest_sources: Sequence[CacheSourceLike] | None = None,
) -> AsyncIterator[dict[UUID, Path]]:
    """``pin_sources`` scoped to a ``with`` block, unpinned shielded."""

    paths, pinned = await pin_sources(
        store, cache, sources, digest_sources=digest_sources
    )
    try:
        yield paths
    finally:
        if pinned:
            cache.unpin(pinned)
            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(cache.evict)


@asynccontextmanager
async def pinned_source_path(
    store: ObjectStore,
    cache: WorkingSetCache,
    sources: Sequence[CacheSourceLike],
    source_id: UUID,
    *,
    digest_sources: Sequence[CacheSourceLike] | None = None,
) -> AsyncIterator[Path]:
    """One source's pinned local path (``sources`` supplies sibling digests)."""

    async with pinned_source_paths(
        store, cache, sources, digest_sources=digest_sources
    ) as paths:
        yield paths[source_id]


async def pin_resources(
    store: ObjectStore,
    cache: WorkingSetCache,
    records: Sequence[CacheResourceLike],
) -> tuple[dict[UUID, Path], list[Path]]:
    """Resolve resource blobs like :func:`pin_sources` (bucket only).

    Bucket blobs land at ``resources/<storage_path>`` below the cache root;
    a record with no bucket object is omitted (selection then warns, or
    flags a missing end card, exactly as for an absent blob).
    """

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
    store: ObjectStore,
    cache: WorkingSetCache,
    records: Sequence[CacheResourceLike],
) -> AsyncIterator[dict[UUID, Path]]:
    """``pin_resources`` scoped to a ``with`` block, unpinned shielded."""

    paths, pinned = await pin_resources(store, cache, records)
    try:
        yield paths
    finally:
        if pinned:
            cache.unpin(pinned)
            with anyio.CancelScope(shield=True), suppress(Exception):
                await anyio.to_thread.run_sync(cache.evict)


__all__ = [
    "CacheResourceLike",
    "CacheSourceLike",
    "managed_source_key",
    "pin_resources",
    "pin_sources",
    "presigned_source_url",
    "pinned_resources",
    "pinned_source_path",
    "pinned_source_paths",
    "working_set_cache",
]
