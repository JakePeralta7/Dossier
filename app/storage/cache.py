"""The Tier 2 local working-set cache for managed masters.

Managed episode media lives in the bucket (``datasets/`` keys) once Phase 4
ingest PUTs it there; every subprocess consumer (FilmCraft CLI, ffmpeg,
ffprobe, OpenCV) still needs a seekable local file, so jobs materialize their
pin set into this bounded cache first. HTTP consumers never touch the cache:
the API streams bucket objects directly (it mounts no cache volume).

Invariants, stated plainly:

- **Managed masters are immutable post-ingest by construction.** Ingest PUTs
  each master once under its episode-UUID workspace prefix and no later code
  path overwrites it, so a cached copy can only go stale if the bucket object
  itself is replaced out of band - which the validity rule below detects.
- **Every master reaches the cache through the bucket.** The workcache is
  bucket-only: a missing bucket object fails visibly
  (``StorageNotFoundError`` from the HEAD/fill) instead of falling back to
  any local file.
- **Validity is HEAD + SHA, never existence.** A cache hit requires the
  bucket HEAD to agree on size and version (etag / last-modified, recorded
  in a per-file sidecar at fill time) and, where the database row carries a
  SHA-256, the cached file's digest to match it. A same-size corrupt file is
  a miss and is refetched (then verified) or rejected.
- **The cache is derived and ephemeral.** Deleting the whole volume is a
  non-event: the next job re-materializes from the bucket. Nothing here is
  backed up and no cache path is ever persisted to a database row.
- **Pins are in-process refcounts backed by volume-visible leases.**
  Concurrent jobs in one worker process sum their pins and preflight
  capacity against each other (services share one process-wide cache
  instance); the ``filmcraft`` worker is single-job but uses the same code.
  Because worker/worker-gpu/filmcraft share one volume across containers,
  every pin also writes a lease file under ``<cache>/.leases/`` whose mtime
  a heartbeat refreshes while the pin is held. ``evict()`` in *any* process
  honors every fresh lease (mtime within the TTL), so one container cannot
  unlink a file another container is mid-run on; leases from dead
  processes expire after the TTL and are reaped by the next eviction.
  Lease TTL/heartbeat are instance settings (defaults 300 s / 60 s): a
  holder heartbeats well inside its TTL, and a crashed holder's files
  become evictable at most one TTL later. Volume sizing must therefore
  cover the *sum* of per-container caps (see docs/storage.md).

Layout: the cache root mirrors bucket keys, so a datasets master lands at
``<cache>/datasets/shows/<show>/<episode>/angles/cam.mp4`` and a resource
(at ``cache_relpath="resources/<storage_path>"``) at
``<cache>/resources/<show>/<kind>/<sha>/<file>``. With the default
``storage_cache_dir=/data/workcache`` mounted from the ``workcache`` volume,
the paths a build hands to the FilmCraft CLI are exactly the paths a later
export re-materializes. Fills download to a sibling temp, fsync, verify size
(+ SHA where expected), then ``os.replace`` into place - the established
local atomic-publish pattern, kept inside the cache.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import threading
import time
from collections.abc import AsyncIterator, Iterable, Sequence
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from datetime import UTC
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO
from uuid import uuid4

import anyio

from app.core.exceptions import (
    InvalidOperationError,
    StorageError,
    StorageNotFoundError,
)
from app.storage.base import CHUNK_SIZE, ObjectHead, ObjectStore, validate_object_key

logger = logging.getLogger("dossier.workcache")

_META_SUFFIX = ".dossier-cache.json"
_TMP_MARKER = ".tmp-"
_LEASE_DIRNAME = ".leases"
_LEASE_SUFFIX = ".lease"
# Defaults: a 5-minute lease refreshed every minute leaves a wide margin
# for fsync/scheduling jitter while bounding how long a dead holder's
# files stay unevictable.
_DEFAULT_LEASE_TTL_S = 300.0
_DEFAULT_LEASE_HEARTBEAT_S = 60.0


@dataclass(frozen=True, slots=True)
class CacheRequest:
    """One object a job needs locally: where from, and what to verify."""

    store: ObjectStore = field(repr=False)
    key: str
    expect_sha256: str | None = None
    expect_size: int | None = None
    # Where the object lands below the cache root; defaults to the bucket
    # key. Resources pass ``resources/<storage_path>`` because their bucket
    # keys carry no prefix while their canonical container path does.
    cache_relpath: str | None = None


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def _fsync_file(handle: BinaryIO) -> None:
    handle.flush()
    with suppress(OSError):
        os.fsync(handle.fileno())


def _fsync_directory(directory: Path) -> None:
    with suppress(OSError):
        descriptor = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def _meta_path(target: Path) -> Path:
    return target.with_name(target.name + _META_SUFFIX)


def _is_cache_artifact(path: Path) -> bool:
    """Sidecars, leases and in-flight temps are not evictable entries."""

    return (
        path.name.endswith(_META_SUFFIX)
        or path.name.endswith(_LEASE_SUFFIX)
        or _TMP_MARKER in path.name
        or _LEASE_DIRNAME in path.parts
    )


def _lease_digest(resolved: Path) -> str:
    return hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()


class WorkingSetCache:
    """A bounded, pin-aware local mirror of bucket objects for subprocesses."""

    def __init__(
        self,
        root: Path,
        *,
        max_bytes: int,
        lease_ttl_s: float = _DEFAULT_LEASE_TTL_S,
        lease_heartbeat_s: float = _DEFAULT_LEASE_HEARTBEAT_S,
        instance_id: str | None = None,
    ) -> None:
        if max_bytes < 1:
            raise ValueError("storage_cache_max_bytes must be positive")
        if lease_ttl_s <= 0 or not (0 < lease_heartbeat_s < lease_ttl_s):
            raise ValueError("lease heartbeat must be positive and below the TTL")
        self._root = Path(root).resolve()
        self._max_bytes = max_bytes
        self._lease_ttl_s = lease_ttl_s
        self._lease_heartbeat_s = lease_heartbeat_s
        self._instance_id = instance_id or uuid4().hex
        self._pins: dict[Path, int] = {}
        self._pin_bytes: dict[Path, int] = {}
        self._lock = threading.Lock()
        self._lease_thread: threading.Thread | None = None

    @property
    def root(self) -> Path:
        return self._root

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    def path_for(self, key: str, *, cache_relpath: str | None = None) -> Path:
        """The cache path for ``key`` (``cache_relpath`` overrides the layout)."""

        relative = cache_relpath or key
        validate_object_key(relative)
        return self._root.joinpath(*PurePosixPath(relative).parts)

    # ------------------------------------------------------------------ pins

    def pin(self, paths: Iterable[Path]) -> None:
        """Add one reference to each path: in-process refcount + lease file.

        The lease (under ``<cache>/.leases/``, keyed by path digest and this
        instance's id) is what *other* containers' evictions honor; a
        heartbeat thread refreshes its mtime while the pin is held.
        Thread-safe; lease IO failures never break pinning locally.
        """

        newly: list[Path] = []
        with self._lock:
            for path in paths:
                resolved = Path(path).resolve()
                count = self._pins.get(resolved, 0)
                if count == 0:
                    newly.append(resolved)
                self._pins[resolved] = count + 1
        for resolved in newly:
            self._write_lease(resolved)
        if newly:
            self._ensure_lease_thread()

    def unpin(self, paths: Iterable[Path]) -> None:
        """Drop one reference per path, removing leases at zero."""

        released: list[Path] = []
        with self._lock:
            for path in paths:
                resolved = Path(path).resolve()
                count = self._pins.get(resolved, 0)
                if count <= 1:
                    if count == 1:
                        released.append(resolved)
                    self._pins.pop(resolved, None)
                    self._pin_bytes.pop(resolved, None)
                else:
                    self._pins[resolved] = count - 1
        for resolved in released:
            with suppress(OSError):
                self._lease_path(resolved).unlink(missing_ok=True)

    def pinned_paths(self) -> frozenset[Path]:
        with self._lock:
            return frozenset(self._pins)

    def is_pinned(self, path: Path) -> bool:
        with self._lock:
            return Path(path).resolve() in self._pins

    # ------------------------------------------------------------ pin leases

    @property
    def _lease_dir(self) -> Path:
        return self._root / _LEASE_DIRNAME

    def _lease_path(self, resolved: Path) -> Path:
        name = f"{_lease_digest(resolved)}-{self._instance_id}{_LEASE_SUFFIX}"
        return self._lease_dir / name

    def _write_lease(self, resolved: Path) -> None:
        """Create/refresh this instance's lease for one pinned path."""

        try:
            self._lease_dir.mkdir(parents=True, exist_ok=True)
            lease = self._lease_path(resolved)
            temporary = lease.with_name(f".{lease.name}.tmp-{uuid4().hex}")
            body = (
                json.dumps(
                    {
                        "owner": self._instance_id,
                        "path": str(resolved),
                        "updated": time.time(),
                    },
                    sort_keys=True,
                )
                + "\n"
            ).encode("utf-8")
            with temporary.open("wb") as handle:
                handle.write(body)
                _fsync_file(handle)
            os.replace(temporary, lease)
        except OSError:
            logger.warning("could not write a working-set pin lease")

    def _ensure_lease_thread(self) -> None:
        with self._lock:
            if self._lease_thread is not None and self._lease_thread.is_alive():
                return
            thread = threading.Thread(
                target=self._lease_heartbeat_loop,
                name="workcache-lease-heartbeat",
                daemon=True,
            )
            self._lease_thread = thread
        thread.start()

    def _lease_heartbeat_loop(self) -> None:
        while True:
            time.sleep(self._lease_heartbeat_s)
            with self._lock:
                owned = list(self._pins)
            if not owned:
                return
            for resolved in owned:
                self._write_lease(resolved)

    def _leased_digests(self) -> set[str]:
        """Path digests protected by any fresh lease on the volume.

        Stale lease files (holder died without unpinning) are reaped here
        so they stop protecting their files after one TTL.
        """

        protected: set[str] = set()
        now = time.time()
        try:
            leases = list(self._lease_dir.iterdir()) if self._lease_dir.is_dir() else []
        except OSError:
            return protected
        for lease in leases:
            try:
                if not lease.is_file() or not lease.name.endswith(_LEASE_SUFFIX):
                    continue
                if now - lease.stat().st_mtime > self._lease_ttl_s:
                    lease.unlink(missing_ok=True)
                    continue
            except OSError:
                continue
            protected.add(lease.name.split("-", 1)[0])
        return protected

    # -------------------------------------------------------------- capacity

    async def ensure_capacity(self, requests: Sequence[CacheRequest]) -> int:
        """Preflight a pin set: HEAD-sum it and fail before any fill or CLI.

        Raises a domain error when the (distinct) pin set exceeds the cache
        byte cap - counting bytes other in-process jobs already pin - or
        when the bytes not already cached exceed the free disk. Returns the
        pin set's total bytes.
        """

        items = _distinct(requests, self)
        heads: dict[Path, ObjectHead] = {}
        total = 0
        for item in items:
            head = await item.store.head(item.key)
            if head is None:
                raise StorageNotFoundError("object was not found in object storage")
            if item.expect_size is not None and head.size_bytes != item.expect_size:
                raise StorageError("cached working-set object failed verification")
            heads[item_target(self, item)] = head
            total += head.size_bytes
        with self._lock:
            others = sum(
                size
                for path, size in self._pin_bytes.items()
                if path not in heads
            )
        if total + others > self._max_bytes:
            raise InvalidOperationError(
                f"the working set needs {total} bytes, which exceeds the "
                f"{self._max_bytes}-byte working-set cache limit"
            )
        await anyio.to_thread.run_sync(partial(self._root.mkdir, parents=True, exist_ok=True))
        missing = await anyio.to_thread.run_sync(
            partial(self._missing_bytes, heads)
        )
        free = await anyio.to_thread.run_sync(
            partial(shutil.disk_usage, self._root)
        )
        if missing > free.free:
            raise InvalidOperationError(
                f"the working set needs {missing} uncached bytes, more than "
                f"the {free.free} free bytes on the cache volume"
            )
        return total

    def _missing_bytes(self, heads: dict[Path, ObjectHead]) -> int:
        missing = 0
        for target, head in heads.items():
            try:
                cached = target.stat().st_size if target.is_file() else -1
            except OSError:
                cached = -1
            if cached != head.size_bytes:
                missing += head.size_bytes
        return missing

    # ----------------------------------------------------------- materialize

    async def materialize(
        self,
        store: ObjectStore,
        key: str,
        *,
        expect_sha256: str | None = None,
        expect_size: int | None = None,
        cache_relpath: str | None = None,
    ) -> Path:
        """Return the validated local path for ``key``, filling on a miss."""

        validate_object_key(key)
        target = self.path_for(key, cache_relpath=cache_relpath)
        head = await store.head(key)
        if head is None:
            raise StorageNotFoundError("object was not found in object storage")
        if expect_size is not None and head.size_bytes != expect_size:
            raise StorageError("cached working-set object failed verification")
        if await anyio.to_thread.run_sync(
            partial(self._valid_hit, target, head, expect_sha256)
        ):
            await anyio.to_thread.run_sync(partial(_touch, target))
            return target

        # Capacity pressure: free unpinned room before filling (best effort;
        # ensure_capacity is the fail-closed gate for pinned jobs).
        await anyio.to_thread.run_sync(self.evict)
        streamed = await store.get_stream(key)
        temporary: Path | None = None
        try:
            digest, size, temporary = await anyio.to_thread.run_sync(
                partial(_download_to_temp, streamed.stream, target)
            )
        finally:
            with anyio.CancelScope(shield=True), suppress(Exception):
                await anyio.to_thread.run_sync(streamed.stream.close)
        assert temporary is not None  # narrowed by _download_to_temp
        if size != head.size_bytes or (
            expect_sha256 is not None and digest != expect_sha256
        ):
            await anyio.to_thread.run_sync(
                partial(Path.unlink, temporary, missing_ok=True)
            )
            raise StorageError("cached working-set object failed verification")
        await anyio.to_thread.run_sync(
            partial(_publish_temp, temporary, target, key, head, digest)
        )
        return target

    async def pin_and_materialize(
        self, requests: Sequence[CacheRequest]
    ) -> list[Path]:
        """Preflight, pin (before filling), then materialize every request.

        The returned paths are pinned by this call; the caller owns one
        matching :meth:`unpin` per path. On any failure the pins taken here
        are released before the error propagates.
        """

        items = _distinct(requests, self)
        await self.ensure_capacity(items)
        targets = [item_target(self, item) for item in items]
        self.pin(targets)
        try:
            by_target: dict[Path, Path] = {}
            for item, target in zip(items, targets, strict=True):
                by_target[target] = await self.materialize(
                    item.store,
                    item.key,
                    expect_sha256=item.expect_sha256,
                    expect_size=item.expect_size,
                    cache_relpath=item.cache_relpath,
                )
                await anyio.to_thread.run_sync(
                    partial(self._record_pin_bytes, target, by_target[target])
                )
        except BaseException:
            self.unpin(targets)
            raise
        return [by_target[item_target(self, item)] for item in requests]

    def _record_pin_bytes(self, pinned: Path, materialized: Path) -> None:
        try:
            size = materialized.stat().st_size
        except OSError:
            size = 0
        with self._lock:
            if Path(pinned).resolve() in self._pins:
                self._pin_bytes[Path(pinned).resolve()] = size

    @asynccontextmanager
    async def pinned(
        self, requests: Sequence[CacheRequest]
    ) -> AsyncIterator[list[Path]]:
        """Pin + materialize a job's working set; unpin shielded on exit."""

        paths = await self.pin_and_materialize(requests)
        try:
            yield paths
        finally:
            # Sync refcount release is safe under cancellation; the eviction
            # sweep that follows it runs shielded so a cancelled job still
            # leaves the cache bounded.
            self.unpin(paths)
            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(self.evict)

    # -------------------------------------------------------------- eviction

    def evict(self, *, max_bytes: int | None = None) -> int:
        """Delete oldest unpinned entries until within ``max_bytes`` (sync).

        LRU order is last-used time (atime/mtime, both refreshed on every
        validated hit). Files pinned in this process *and* files protected
        by a fresh volume lease from any container are never touched (nor
        are sidecars); stale leases are reaped. Empty directories are
        pruned. Returns the number removed. Blocking; call through
        ``anyio.to_thread`` from async code.
        """

        limit = self._max_bytes if max_bytes is None else max_bytes
        with self._lock:
            pinned = set(self._pins)
        leased = self._leased_digests()
        entries: list[tuple[float, Path, int]] = []
        total = 0
        if self._root.is_dir():
            for path in self._root.rglob("*"):
                try:
                    if not path.is_file() or _is_cache_artifact(path):
                        continue
                    result = path.stat()
                except OSError:
                    continue
                entries.append((max(result.st_atime, result.st_mtime), path, result.st_size))
                total += result.st_size
        removed = 0
        removed_bytes = 0
        if total > limit:
            entries.sort(key=lambda entry: (entry[0], str(entry[1])))
            for _last_used, path, size in entries:
                if total <= limit:
                    break
                resolved = path.resolve()
                if resolved in pinned or _lease_digest(resolved) in leased:
                    continue
                try:
                    path.unlink(missing_ok=True)
                    _meta_path(path).unlink(missing_ok=True)
                except OSError:
                    continue
                total -= size
                removed += 1
                removed_bytes += size
        self._prune_empty_dirs()
        if removed:
            logger.info(
                "working-set cache eviction removed %d file(s), %d byte(s)",
                removed,
                removed_bytes,
            )
        return removed

    def total_bytes(self) -> int:
        """Bytes currently held by cache entries (sync, for tests/diagnostics)."""

        total = 0
        if self._root.is_dir():
            for path in self._root.rglob("*"):
                try:
                    if path.is_file() and not _is_cache_artifact(path):
                        total += path.stat().st_size
                except OSError:
                    continue
        return total

    def _prune_empty_dirs(self) -> None:
        if not self._root.is_dir():
            return
        for path in sorted(self._root.rglob("*"), reverse=True):
            try:
                if path.is_dir():
                    path.rmdir()
            except OSError:
                continue

    # -------------------------------------------------------------- validity

    def _valid_hit(self, target: Path, head: ObjectHead, expect_sha256: str | None) -> bool:
        try:
            if not target.is_file() or target.stat().st_size != head.size_bytes:
                return False
        except OSError:
            return False
        meta = _read_meta(target)
        if head.etag is not None or head.last_modified is not None:
            # HEAD carries version facts: the fill-time sidecar must agree.
            if meta is None or meta.get("size_bytes") != head.size_bytes:
                return False
            if head.etag is not None and meta.get("etag") != head.etag:
                return False
            if head.last_modified is not None and meta.get("last_modified") != (
                head.last_modified.astimezone(UTC).isoformat()
            ):
                return False
        if expect_sha256 is not None:
            try:
                return _sha256_path(target) == expect_sha256
            except OSError:
                return False
        return True


def item_target(cache: WorkingSetCache, item: CacheRequest) -> Path:
    return cache.path_for(item.key, cache_relpath=item.cache_relpath)


def _distinct(
    requests: Sequence[CacheRequest], cache: WorkingSetCache
) -> list[CacheRequest]:
    seen: dict[Path, CacheRequest] = {}
    for item in requests:
        seen.setdefault(item_target(cache, item), item)
    return list(seen.values())


def _touch(path: Path) -> None:
    with suppress(OSError):
        os.utime(path, None)


def _read_meta(target: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(_meta_path(target).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _download_to_temp(stream: BinaryIO, target: Path) -> tuple[str, int, Path]:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp-{uuid4().hex}")
    digest = hashlib.sha256()
    size = 0
    try:
        with temporary.open("xb") as handle:
            while chunk := stream.read(CHUNK_SIZE):
                digest.update(chunk)
                size += len(chunk)
                handle.write(chunk)
            _fsync_file(handle)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return digest.hexdigest(), size, temporary


def _publish_temp(
    temporary: Path, target: Path, key: str, head: ObjectHead, digest: str
) -> None:
    os.replace(temporary, target)
    _fsync_directory(target.parent)
    meta = {
        "key": key,
        "size_bytes": head.size_bytes,
        "etag": head.etag,
        "last_modified": (
            head.last_modified.astimezone(UTC).isoformat()
            if head.last_modified is not None
            else None
        ),
        "sha256": digest,
    }
    body = (json.dumps(meta, sort_keys=True) + "\n").encode("utf-8")
    meta_temporary = _meta_path(target).with_name(
        f".{_meta_path(target).name}.tmp-{uuid4().hex}"
    )
    with meta_temporary.open("wb") as handle:
        handle.write(body)
        _fsync_file(handle)
    os.replace(meta_temporary, _meta_path(target))
    _fsync_directory(target.parent)
    _touch(target)


__all__ = [
    "CacheRequest",
    "WorkingSetCache",
    "item_target",
]
