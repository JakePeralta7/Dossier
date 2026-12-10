"""Filesystem-backed object store: today's semantics behind the protocol."""

from __future__ import annotations

import hashlib
import io
import os
from collections.abc import AsyncIterator
from contextlib import suppress
from datetime import UTC, datetime
from functools import partial
from pathlib import Path, PurePosixPath
from typing import BinaryIO, cast
from uuid import uuid4

import anyio

from app.core.exceptions import (
    StorageAlreadyExistsError,
    StorageError,
    StorageNotFoundError,
    StorageRangeNotSatisfiableError,
)
from app.storage.base import (
    CHUNK_SIZE,
    MultipartUploadEntry,
    ObjectEntry,
    ObjectHead,
    PutResult,
    StorageCapabilities,
    StreamedObject,
    validate_object_key,
)

_CAPABILITIES = StorageCapabilities(
    conditional_put=True,
    multipart=True,
    server_side_copy=True,
    range_get=True,
    listing=True,
)


class _LimitedReader(io.RawIOBase):
    """At most ``length`` bytes from an open file, then EOF."""

    def __init__(self, raw: BinaryIO, length: int) -> None:
        super().__init__()
        self._raw = raw
        self._remaining = length

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        if self._remaining <= 0:
            return b""
        if size < 0 or size > self._remaining:
            size = self._remaining
        data = self._raw.read(size)
        self._remaining -= len(data)
        return data

    def readinto(self, buffer: object) -> int:
        data = self.read(len(buffer))  # type: ignore[arg-type]
        view = memoryview(buffer)  # type: ignore[arg-type]
        view[: len(data)] = data
        return len(data)

    def close(self) -> None:
        try:
            self._raw.close()
        finally:
            super().close()


class LocalObjectStore:
    """Objects as files under ``root``, addressed by POSIX-relative keys.

    An unconditional put writes a sibling temporary file and publishes it
    with ``os.replace`` inside the adapter, so callers stop implementing
    atomic publish themselves. A conditional put creates the destination
    with ``O_EXCL`` instead. Listing never follows symlinks.
    """

    def __init__(self, root: Path) -> None:
        self.root = Path(root).resolve()
        try:
            self.root.mkdir(parents=True, exist_ok=True)
        except OSError:
            raise StorageError("object store root is unavailable") from None

    @property
    def capabilities(self) -> StorageCapabilities:
        return _CAPABILITIES

    def path_for_key(self, key: str) -> Path:
        """The filesystem path for ``key`` (validates it stays under root)."""

        return self._resolve(key)

    def _resolve(self, key: str) -> Path:
        validate_object_key(key)
        candidate = self.root.joinpath(*PurePosixPath(key).parts)
        parent = candidate.parent.resolve()
        if not parent.is_relative_to(self.root):
            raise StorageError("invalid object key")
        resolved = parent / candidate.name
        if resolved.is_symlink():
            try:
                target = resolved.resolve()
            except OSError:
                raise StorageError("invalid object key") from None
            if not target.is_relative_to(self.root):
                raise StorageError("invalid object key")
        return resolved

    async def head(self, key: str) -> ObjectHead | None:
        return await anyio.to_thread.run_sync(partial(self._head_sync, key))

    def _head_sync(self, key: str) -> ObjectHead | None:
        path = self._resolve(key)
        try:
            if not path.is_file():
                return None
            result = path.stat()
        except OSError:
            raise StorageError("object storage operation failed") from None
        return ObjectHead(
            key=key,
            size_bytes=result.st_size,
            last_modified=datetime.fromtimestamp(result.st_mtime, tz=UTC),
        )

    async def get_stream(self, key: str) -> StreamedObject:
        return await anyio.to_thread.run_sync(partial(self._get_stream_sync, key))

    def _get_stream_sync(self, key: str) -> StreamedObject:
        path = self._resolve(key)
        try:
            if not path.is_file():
                raise StorageNotFoundError("object was not found in object storage")
            handle = path.open("rb")
            size = path.stat().st_size
        except StorageError:
            raise
        except OSError:
            raise StorageError("object storage operation failed") from None
        return StreamedObject(
            stream=cast(BinaryIO, handle), size_bytes=size, total_size=size
        )

    async def get_range(
        self, key: str, start: int, end: int | None = None
    ) -> StreamedObject:
        return await anyio.to_thread.run_sync(partial(self._get_range_sync, key, start, end))

    def _get_range_sync(self, key: str, start: int, end: int | None) -> StreamedObject:
        if start < 0 or (end is not None and end < start):
            raise StorageRangeNotSatisfiableError("requested byte range not satisfiable")
        path = self._resolve(key)
        try:
            if not path.is_file():
                raise StorageNotFoundError("object was not found in object storage")
            size = path.stat().st_size
            if start >= size:
                raise StorageRangeNotSatisfiableError(
                    "requested byte range not satisfiable"
                )
            clamped_end = size - 1 if end is None else min(end, size - 1)
            handle = path.open("rb")
            handle.seek(start)
        except StorageError:
            raise
        except OSError:
            raise StorageError("object storage operation failed") from None
        length = clamped_end - start + 1
        return StreamedObject(
            stream=cast(BinaryIO, _LimitedReader(cast(BinaryIO, handle), length)),
            size_bytes=length,
            content_range=f"bytes {start}-{clamped_end}/{size}",
            total_size=size,
        )

    async def put_stream(
        self, key: str, stream: BinaryIO, *, size_hint: int | None = None
    ) -> PutResult:
        return await anyio.to_thread.run_sync(
            partial(self._put_sync, key, stream, conditional=False)
        )

    async def put_conditional(
        self, key: str, stream: BinaryIO, *, size_hint: int | None = None
    ) -> PutResult:
        return await anyio.to_thread.run_sync(
            partial(self._put_sync, key, stream, conditional=True)
        )

    def _put_sync(self, key: str, stream: BinaryIO, *, conditional: bool) -> PutResult:
        destination = self._resolve(key)
        parent = destination.parent
        digest = hashlib.sha256()
        size = 0
        temporary: Path | None = None
        created = False
        try:
            parent.mkdir(parents=True, exist_ok=True)
            if conditional:
                try:
                    descriptor = os.open(
                        destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644
                    )
                except FileExistsError:
                    raise StorageAlreadyExistsError(
                        "object already exists in object storage"
                    ) from None
                created = True
                handle = os.fdopen(descriptor, "wb")
            else:
                temporary = parent / f".{destination.name}.tmp-{uuid4().hex}"
                handle = temporary.open("xb")
            with handle:
                while chunk := stream.read(CHUNK_SIZE):
                    digest.update(chunk)
                    size += len(chunk)
                    handle.write(chunk)
                handle.flush()
                with suppress(OSError):
                    os.fsync(handle.fileno())
            if not conditional:
                assert temporary is not None  # noqa: S101 - narrowed above
                os.replace(temporary, destination)
                temporary = None
        except BaseException as exc:
            # Whatever failed (including a stream error mid-copy), a partial
            # conditional create or sibling temp must not survive.
            if created:
                with suppress(OSError):
                    destination.unlink(missing_ok=True)
            if temporary is not None:
                with suppress(OSError):
                    temporary.unlink(missing_ok=True)
            if isinstance(exc, StorageError):
                raise
            if isinstance(exc, OSError):
                raise StorageError("object storage operation failed") from None
            raise
        return PutResult(key=key, sha256=digest.hexdigest(), size_bytes=size)

    async def list_objects(
        self, prefix: str = "", *, delimiter: str | None = None
    ) -> AsyncIterator[ObjectEntry]:
        validate_object_key(prefix, allow_prefix=True)
        entries = await anyio.to_thread.run_sync(
            partial(self._list_sync, prefix, delimiter)
        )
        for entry in entries:
            yield entry

    def _list_sync(self, prefix: str, delimiter: str | None) -> list[ObjectEntry]:
        found: dict[str, ObjectEntry] = {}
        stack: list[Path] = [self.root]
        while stack:
            current = stack.pop()
            try:
                entries = list(os.scandir(current))
            except OSError:
                continue
            for entry in entries:
                try:
                    if entry.is_symlink():
                        continue
                    path = Path(entry.path)
                    if entry.is_dir(follow_symlinks=False):
                        if path.is_junction():
                            continue
                        stack.append(path)
                    elif entry.is_file(follow_symlinks=False):
                        relative = path.relative_to(self.root).as_posix()
                        if not relative.startswith(prefix):
                            continue
                        if delimiter:
                            remainder = relative[len(prefix) :]
                            if delimiter in remainder:
                                group = (
                                    prefix
                                    + remainder.split(delimiter, 1)[0]
                                    + delimiter
                                )
                                found.setdefault(
                                    group,
                                    ObjectEntry(key=group, is_prefix=True),
                                )
                                continue
                        result = path.stat(follow_symlinks=False)
                        found[relative] = ObjectEntry(
                            key=relative,
                            size_bytes=result.st_size,
                            last_modified=datetime.fromtimestamp(
                                result.st_mtime, tz=UTC
                            ),
                        )
                except OSError:
                    continue
        return [found[key] for key in sorted(found)]

    async def list_multipart_uploads(
        self, prefix: str = ""
    ) -> AsyncIterator[MultipartUploadEntry]:
        """The filesystem has no multipart concept: nothing is ever listed."""

        validate_object_key(prefix, allow_prefix=True)
        return
        yield  # pragma: no cover - keeps this an async generator

    async def abort_multipart_upload(self, key: str, upload_id: str) -> None:
        """No-op twin of the listing above (validated like every key)."""

        validate_object_key(key)
        return None

    async def delete(self, key: str) -> None:
        await anyio.to_thread.run_sync(partial(self._delete_sync, key))

    def _delete_sync(self, key: str) -> None:
        path = self._resolve(key)
        try:
            if path.is_dir() and not path.is_symlink():
                raise StorageError("object storage operation failed")
            path.unlink(missing_ok=True)
        except StorageError:
            raise
        except OSError:
            raise StorageError("object storage operation failed") from None
        parent = path.parent
        while parent != self.root and parent.is_relative_to(self.root):
            try:
                parent.rmdir()
            except OSError:
                break
            parent = parent.parent

    async def copy(self, source_key: str, destination_key: str) -> ObjectHead:
        return await anyio.to_thread.run_sync(
            partial(self._copy_sync, source_key, destination_key)
        )

    def _copy_sync(self, source_key: str, destination_key: str) -> ObjectHead:
        source = self._resolve(source_key)
        destination = self._resolve(destination_key)
        if source == destination:
            head = self._head_sync(destination_key)
            if head is None:
                raise StorageNotFoundError("object was not found in object storage")
            return head
        try:
            if not source.is_file():
                raise StorageNotFoundError("object was not found in object storage")
            parent = destination.parent
            parent.mkdir(parents=True, exist_ok=True)
            temporary = parent / f".{destination.name}.tmp-{uuid4().hex}"
            try:
                with source.open("rb") as readable, temporary.open("xb") as writable:
                    while chunk := readable.read(CHUNK_SIZE):
                        writable.write(chunk)
                    writable.flush()
                    with suppress(OSError):
                        os.fsync(writable.fileno())
                os.replace(temporary, destination)
            except BaseException:
                with suppress(OSError):
                    temporary.unlink(missing_ok=True)
                raise
        except StorageError:
            raise
        except OSError:
            raise StorageError("object storage operation failed") from None
        head = self._head_sync(destination_key)
        if head is None:  # pragma: no cover - copy just published it
            raise StorageError("object storage operation failed")
        return head


__all__ = ["LocalObjectStore"]
