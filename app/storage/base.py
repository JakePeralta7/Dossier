"""The object-store protocol every storage root consumes.

Keys are POSIX-relative strings mirroring today's stored relative paths
verbatim, so database pointers need no migration when a root flips from
``local`` to ``s3``. All operations are async: the filesystem and boto3
adapters run their blocking calls in worker threads (or stepwise awaits)
behind this surface, which is what makes a shielded multipart abort on
cancellation possible in the S3 adapter.

Errors are :mod:`app.core.exceptions` domain errors. Their messages never
carry credential material, endpoint secrets or absolute host paths, and
provider exceptions are never chained into them (``raise ... from None``).
"""

from __future__ import annotations

import io
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import BinaryIO, Protocol

import anyio

from app.core.exceptions import StorageError

# Chunk size for streaming reads/writes shared by the adapters.
CHUNK_SIZE = 1024 * 1024


@dataclass(frozen=True, slots=True)
class StorageCapabilities:
    """Which operations this backend has verified it can perform.

    The S3 adapter sets ``conditional_put=True``: the Phase 0 capability
    record in ``docs/storage.md`` (RustFS local verification, refreshed for
    the S3-only plan) verifies ``If-None-Match`` rejection on both the
    single PUT and multipart Complete. A 412 rejection maps to
    ``StorageAlreadyExistsError``; a 409 Conflict (the concurrent-delete
    race) maps to a plain fail-closed ``StorageError`` - callers retry the
    whole write, never a multipart Complete. A backend that cannot verify
    conditional PUT keeps ``False``: the operation then raises
    :class:`~app.core.exceptions.StorageUnsupportedError` instead of
    silently degrading to an unconditional write.
    """

    conditional_put: bool = False
    multipart: bool = False
    server_side_copy: bool = False
    range_get: bool = False
    listing: bool = False
    presigned_get: bool = False


@dataclass(frozen=True, slots=True)
class ObjectHead:
    """Metadata for one stored object. ``etag`` is opaque provider data."""

    key: str
    size_bytes: int
    last_modified: datetime | None = None
    etag: str | None = None


@dataclass(frozen=True, slots=True)
class PutResult:
    """What a write stored: the SHA-256 computed while streaming, and size."""

    key: str
    sha256: str
    size_bytes: int


@dataclass(frozen=True, slots=True)
class ObjectEntry:
    """One listing entry: an object, or a common prefix when delimited.

    ``etag`` is the provider's opaque listing ETag when it reports one; it is
    a version fact for GC's re-HEAD comparison only, never a content hash.
    """

    key: str
    size_bytes: int | None = None
    last_modified: datetime | None = None
    is_prefix: bool = False
    etag: str | None = None


@dataclass(frozen=True, slots=True)
class MultipartUploadEntry:
    """One in-progress multipart upload from a listing (GC sweep input)."""

    key: str
    upload_id: str
    initiated: datetime | None = None


@dataclass(frozen=True, slots=True)
class StreamedObject:
    """An open read stream over stored bytes; the caller closes ``stream``.

    ``size_bytes`` is the number of bytes available from this stream (the
    full object for :meth:`ObjectStore.get_stream`, the clamped slice for
    :meth:`ObjectStore.get_range`) when the backend reports it.
    """

    stream: BinaryIO
    size_bytes: int | None = None
    content_range: str | None = None
    total_size: int | None = None


def validate_object_key(key: str, *, allow_prefix: bool = False) -> str:
    """Reject keys that could escape a root or name no object.

    A valid key is a non-empty POSIX-relative path: no leading slash, no
    backslash, no empty/``.``/``..`` segments and no control characters.
    With ``allow_prefix`` an empty key (list the whole store) and a trailing
    slash (a prefix directory) are also accepted.
    """

    if not isinstance(key, str) or any(ord(char) < 32 or ord(char) == 127 for char in key):
        raise StorageError("invalid object key")
    if allow_prefix and key in {"", "/"}:
        if key == "/":
            raise StorageError("invalid object key")
        return key
    if not key or key.startswith("/") or "\\" in key:
        raise StorageError("invalid object key")
    parts = key.split("/")
    if allow_prefix and parts[-1] == "":
        parts = parts[:-1]
    if not parts or any(part in {"", ".", ".."} for part in parts):
        raise StorageError("invalid object key")
    return key


def as_utc(value: object) -> datetime | None:
    """Normalise a provider timestamp to tz-aware UTC (never order on it)."""

    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=UTC)
    if isinstance(value, str) and value:
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)
    return None


def read_up_to(stream: BinaryIO, size: int) -> bytes:
    """Read up to ``size`` bytes, looping over short reads; b"" means EOF."""

    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def stream_remaining(stream: BinaryIO) -> int | None:
    """Bytes left in a seekable stream, or None when it cannot be sought."""

    try:
        position = stream.tell()
        stream.seek(0, io.SEEK_END)
        end = stream.tell()
        stream.seek(position, io.SEEK_SET)
    except OSError, ValueError, AttributeError:
        return None
    return max(end - position, 0)


class ObjectStore(Protocol):
    """The async object-store surface implemented by every adapter."""

    @property
    def capabilities(self) -> StorageCapabilities: ...

    async def head(self, key: str) -> ObjectHead | None:
        """Metadata for ``key``, or None when the object is absent."""
        ...

    async def get_stream(self, key: str) -> StreamedObject:
        """The whole object as a readable stream the caller must close."""
        ...

    async def get_range(self, key: str, start: int, end: int | None = None) -> StreamedObject:
        """Bytes ``start..end`` (inclusive, clamped to the object)."""
        ...

    async def presigned_get_url(self, key: str, *, expires_s: int) -> str:
        """Mint a bearer GET URL for ``key`` valid for ``expires_s`` seconds.

        The URL is a credential: mint it per use and never persist or log
        it (or anything derived from it). Backends that cannot mint one
        keep ``capabilities.presigned_get`` false and raise
        :class:`~app.core.exceptions.StorageUnsupportedError` here;
        callers then fall back to a pinned local copy.
        """
        ...

    async def put_stream(
        self, key: str, stream: BinaryIO, *, size_hint: int | None = None
    ) -> PutResult:
        """Store ``stream`` at ``key``, hashing while writing."""
        ...

    async def put_conditional(
        self, key: str, stream: BinaryIO, *, size_hint: int | None = None
    ) -> PutResult:
        """Store ``stream`` only when ``key`` is absent."""
        ...

    def list_objects(
        self, prefix: str = "", *, delimiter: str | None = None
    ) -> AsyncIterator[ObjectEntry]:
        """Yield entries under ``prefix`` exhausting every page."""
        ...

    def list_multipart_uploads(self, prefix: str = "") -> AsyncIterator[MultipartUploadEntry]:
        """Yield in-progress multipart uploads under ``prefix``, exhausting
        every page. A backend with no multipart concept yields nothing."""
        ...

    async def abort_multipart_upload(self, key: str, upload_id: str) -> None:
        """Abort one in-progress multipart upload; a missing upload is fine."""
        ...

    async def delete(self, key: str) -> None:
        """Delete ``key``; deleting a missing object is not an error."""
        ...

    async def copy(self, source_key: str, destination_key: str) -> ObjectHead:
        """Server-side copy, verified by a HEAD of the destination."""
        ...


def _drain(stream: BinaryIO, limit: int | None) -> bytes:
    """Read a whole stream (or at most ``limit`` bytes) in one worker call."""

    chunks: list[bytes] = []
    remaining = limit
    while remaining is None or remaining > 0:
        size = CHUNK_SIZE if remaining is None else min(CHUNK_SIZE, remaining)
        chunk = stream.read(size)
        if not chunk:
            break
        chunks.append(chunk)
        if remaining is not None:
            remaining -= len(chunk)
    return b"".join(chunks)


async def read_stream(stream: BinaryIO, *, limit: int | None = None) -> bytes:
    """Drain ``stream`` on a worker thread; at most ``limit`` bytes when given."""

    return await anyio.to_thread.run_sync(_drain, stream, limit)


async def close_stream(stream: BinaryIO) -> None:
    """Close a store stream on a worker thread, shielded from cancellation.

    The shielded scope is the whole point: cancellation is delivered to the
    surrounding await, and the close must still finish so no connection is
    leaked. Close errors are dropped - a read error, if any, is the one the
    caller sees.
    """

    with anyio.CancelScope(shield=True), suppress(Exception):
        await anyio.to_thread.run_sync(stream.close)


@asynccontextmanager
async def reading(streamed: StreamedObject) -> AsyncIterator[BinaryIO]:
    """Yield a streamed object's stream and always close it shielded."""

    try:
        yield streamed.stream
    finally:
        await close_stream(streamed.stream)


async def get_bytes(store: ObjectStore, key: str, *, limit: int | None = None) -> bytes:
    """Read one stored object as bytes, closing the stream cancellation-safely."""

    streamed = await store.get_stream(key)
    async with reading(streamed) as stream:
        return await read_stream(stream, limit=limit)


async def get_text(store: ObjectStore, key: str) -> str:
    """Read one stored object as UTF-8 text (decode errors propagate)."""

    return (await get_bytes(store, key)).decode("utf-8")


__all__ = [
    "CHUNK_SIZE",
    "MultipartUploadEntry",
    "ObjectEntry",
    "ObjectHead",
    "ObjectStore",
    "PutResult",
    "StorageCapabilities",
    "StreamedObject",
    "as_utc",
    "close_stream",
    "get_bytes",
    "get_text",
    "read_stream",
    "read_up_to",
    "reading",
    "stream_remaining",
    "validate_object_key",
]
