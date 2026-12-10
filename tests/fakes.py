"""Shared in-memory ``ObjectStore`` fake for tests rebased off local mode."""

from __future__ import annotations

import hashlib
import io
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import BinaryIO

from app.core.exceptions import (
    StorageAlreadyExistsError,
    StorageNotFoundError,
    StorageRangeNotSatisfiableError,
)
from app.storage.base import (
    MultipartUploadEntry,
    ObjectEntry,
    ObjectHead,
    PutResult,
    StorageCapabilities,
    StreamedObject,
)

_CAPS = StorageCapabilities(
    conditional_put=True, multipart=True, server_side_copy=True, range_get=True, listing=True
)


class FakeObjectStore:
    """In-memory protocol implementation (no filesystem, no endpoint)."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.last_modified: dict[str, datetime] = {}
        self.uploads: list[MultipartUploadEntry] = []
        self.aborted: list[tuple[str, str]] = []

    @property
    def capabilities(self) -> StorageCapabilities:
        return _CAPS

    def put(self, key: str, body: bytes, *, age: datetime | None = None) -> None:
        self.objects[key] = body
        self.last_modified[key] = age or datetime.now(UTC)

    async def head(self, key: str) -> ObjectHead | None:
        data = self.objects.get(key)
        if data is None:
            return None
        return ObjectHead(
            key=key,
            size_bytes=len(data),
            last_modified=self.last_modified.get(key),
            etag='"fake-opaque"',
        )

    async def get_stream(self, key: str) -> StreamedObject:
        data = self.objects.get(key)
        if data is None:
            raise StorageNotFoundError("object was not found in object storage")
        return StreamedObject(
            stream=io.BytesIO(data), size_bytes=len(data), total_size=len(data)
        )

    async def get_range(
        self, key: str, start: int, end: int | None = None
    ) -> StreamedObject:
        data = self.objects.get(key)
        if data is None:
            raise StorageNotFoundError("object was not found in object storage")
        if start < 0 or start >= len(data):
            raise StorageRangeNotSatisfiableError("requested byte range not satisfiable")
        clamped = len(data) - 1 if end is None else min(end, len(data) - 1)
        body = data[start : clamped + 1]
        return StreamedObject(
            stream=io.BytesIO(body),
            size_bytes=len(body),
            content_range=f"bytes {start}-{clamped}/{len(data)}",
            total_size=len(data),
        )

    async def put_stream(
        self, key: str, stream: BinaryIO, *, size_hint: int | None = None
    ) -> PutResult:
        data = stream.read()
        if isinstance(data, str):
            data = data.encode()
        self.put(key, data)
        return PutResult(
            key=key, sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data)
        )

    async def put_conditional(
        self, key: str, stream: BinaryIO, *, size_hint: int | None = None
    ) -> PutResult:
        if key in self.objects:
            raise StorageAlreadyExistsError("object already exists in object storage")
        return await self.put_stream(key, stream, size_hint=size_hint)

    async def list_objects(
        self, prefix: str = "", *, delimiter: str | None = None
    ) -> AsyncIterator[ObjectEntry]:
        entries: dict[str, ObjectEntry] = {}
        for key in sorted(self.objects):
            if not key.startswith(prefix):
                continue
            if delimiter:
                remainder = key[len(prefix) :]
                if delimiter in remainder:
                    group = prefix + remainder.split(delimiter, 1)[0] + delimiter
                    entries.setdefault(group, ObjectEntry(key=group, is_prefix=True))
                    continue
            entries[key] = ObjectEntry(
                key=key,
                size_bytes=len(self.objects[key]),
                last_modified=self.last_modified.get(key),
                etag='"fake-opaque"',
            )
        for key in sorted(entries):
            yield entries[key]

    async def list_multipart_uploads(
        self, prefix: str = ""
    ) -> AsyncIterator[MultipartUploadEntry]:
        for upload in list(self.uploads):
            if upload.key.startswith(prefix):
                yield upload

    async def abort_multipart_upload(self, key: str, upload_id: str) -> None:
        self.aborted.append((key, upload_id))
        self.uploads = [
            upload
            for upload in self.uploads
            if not (upload.key == key and upload.upload_id == upload_id)
        ]

    async def delete(self, key: str) -> None:
        self.objects.pop(key, None)
        self.last_modified.pop(key, None)

    async def copy(self, source_key: str, destination_key: str) -> ObjectHead:
        if source_key not in self.objects:
            raise StorageNotFoundError("object was not found in object storage")
        self.put(destination_key, self.objects[source_key])
        head = await self.head(destination_key)
        assert head is not None
        return head

    def staging_keys(self) -> list[str]:
        return sorted(key for key in self.objects if ".staging" in key)


class CountingStore(FakeObjectStore):
    """Fake counting GETs, optionally failing PUTs mid-sequence."""

    def __init__(self, *, fail_put_at: int | None = None) -> None:
        # Imported lazily to keep the fail error type in sync with the app's.
        super().__init__()
        self.get_count = 0
        self.put_count = 0
        self.fail_put_at = fail_put_at

    async def get_stream(self, key: str) -> StreamedObject:
        self.get_count += 1
        return await super().get_stream(key)

    async def put_stream(
        self, key: str, stream: BinaryIO, *, size_hint: int | None = None
    ) -> PutResult:
        from app.core.exceptions import StorageError

        self.put_count += 1
        if self.fail_put_at is not None and self.put_count == self.fail_put_at:
            raise StorageError("object storage operation failed")
        return await super().put_stream(key, stream, size_hint=size_hint)


__all__ = ["CountingStore", "FakeObjectStore"]
