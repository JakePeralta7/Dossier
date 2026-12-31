"""Shared in-memory fakes: ``ObjectStore``, ``JobQueue`` and media probe doubles.

One home for the fakes every API/service test file shares. ``FakeObjectStore``
carries the GC listing/GET failure-injection knobs formerly local to
``test_gc_s3.py`` as plain attributes (defaults off, so plain users see a
plain in-memory store); scenario-specific subclasses in individual test
files still subclass it for one-test fault semantics.
"""

from __future__ import annotations

import hashlib
import io
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, BinaryIO
from uuid import UUID

from app.core.exceptions import (
    StorageAlreadyExistsError,
    StorageError,
    StorageNotFoundError,
    StorageRangeNotSatisfiableError,
    StorageUnsupportedError,
)
from app.media.probe import MediaError, ProbeResult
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
    """In-memory protocol implementation (no filesystem, no endpoint).

    Failure-injection config attributes (all default off/empty): ``fail_head``
    and ``fail_delete`` raise ``StorageError`` from ``head``/``delete``;
    ``head_override`` substitutes HEAD answers per key; ``fail_get_keys``
    fails GETs; ``fail_list_prefixes``/``fail_list_after`` fail listings
    (up front, or after emitting that many entries); ``omit_etag_keys``
    drops the listing ETag for keys; ``not_listed`` hides keys from listings
    (published-after-snapshot races); ``on_first_list`` fires once on the
    first unprefixed listing; ``delete_order`` records delete keys in order.
    """

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.last_modified: dict[str, datetime] = {}
        self.uploads: list[MultipartUploadEntry] = []
        self.aborted: list[tuple[str, str]] = []
        self.delete_order: list[str] = []
        self.fail_head = False
        self.fail_delete = False
        self.head_override: dict[str, ObjectHead] = {}
        self.fail_list_prefixes: set[str] = set()
        self.fail_list_after: dict[str, int] = {}
        self.fail_get_keys: set[str] = set()
        self.omit_etag_keys: set[str] = set()
        self.not_listed: set[str] = set()
        self.on_first_list: Callable[[], None] | None = None

    @property
    def capabilities(self) -> StorageCapabilities:
        return _CAPS

    def put(
        self,
        key: str,
        body: bytes,
        *,
        age: datetime | None = None,
        age_days: float | None = None,
    ) -> None:
        self.objects[key] = body
        if age is None and age_days is not None:
            age = datetime.now(UTC) - timedelta(days=age_days)
        self.last_modified[key] = age or datetime.now(UTC)

    async def head(self, key: str) -> ObjectHead | None:
        if key in self.head_override:
            return self.head_override[key]
        if self.fail_head:
            raise StorageError("object storage operation failed")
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
        if key in self.fail_get_keys:
            raise StorageError("object storage operation failed")
        data = self.objects.get(key)
        if data is None:
            raise StorageNotFoundError("object was not found in object storage")
        return StreamedObject(stream=io.BytesIO(data), size_bytes=len(data), total_size=len(data))

    async def get_range(self, key: str, start: int, end: int | None = None) -> StreamedObject:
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

    async def presigned_get_url(self, key: str, *, expires_s: int) -> str:
        raise StorageUnsupportedError("object storage operation is not supported by this backend")

    async def put_stream(
        self, key: str, stream: BinaryIO, *, size_hint: int | None = None
    ) -> PutResult:
        data = stream.read()
        if isinstance(data, str):
            data = data.encode()
        self.put(key, data)
        return PutResult(key=key, sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data))

    async def put_conditional(
        self, key: str, stream: BinaryIO, *, size_hint: int | None = None
    ) -> PutResult:
        if key in self.objects:
            raise StorageAlreadyExistsError("object already exists in object storage")
        return await self.put_stream(key, stream, size_hint=size_hint)

    async def list_objects(
        self, prefix: str = "", *, delimiter: str | None = None
    ) -> AsyncIterator[ObjectEntry]:
        if prefix in self.fail_list_prefixes:
            raise StorageError("object storage operation failed")
        if prefix == "" and self.on_first_list is not None:
            hook, self.on_first_list = self.on_first_list, None
            hook()
        fail_after = self.fail_list_after.get(prefix)
        entries: dict[str, ObjectEntry] = {}
        for key in sorted(self.objects):
            if not key.startswith(prefix) or key in self.not_listed:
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
                etag=None if key in self.omit_etag_keys else '"fake-opaque"',
            )
        for emitted, key in enumerate(sorted(entries)):
            if fail_after is not None and emitted >= fail_after:
                raise StorageError("object storage operation failed")
            yield entries[key]

    async def list_multipart_uploads(self, prefix: str = "") -> AsyncIterator[MultipartUploadEntry]:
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
        self.delete_order.append(key)
        if self.fail_delete:
            raise StorageError("object storage operation failed")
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


class FakeJobQueue:
    """In-memory ``JobQueue`` fake recording enqueues and aborts.

    ``enqueue_result``/``status_value`` are mutable so a test can flip the
    arq answers mid-test (duplicate enqueue, vanished job), matching the
    per-file copies this consolidates. ``status=`` is an alias constructor
    kwarg for the fallback status value (the scripted-arq spelling the former
    ``FakeArqQueue`` in test_queue used). ``statuses`` holds per-job arq
    statuses: a successful enqueue records ``"queued"`` for the job, tests
    may mutate entries directly, and ``status()`` answers
    ``statuses.get(job_id, status_value)``. ``params`` mirrors each enqueue's
    params (copied) in call order.
    """

    def __init__(
        self,
        *,
        enqueue_result: bool = True,
        status_value: str = "queued",
        status: str | None = None,
        ongoing: int | None = None,
        enqueue_results: list[bool] | None = None,
    ) -> None:
        self.enqueued: list[dict[str, Any]] = []
        self.aborted: list[dict[str, Any]] = []
        self.discarded: list[dict[str, Any]] = []
        self.params: list[dict[str, Any] | None] = []
        self.statuses: dict[UUID, str] = {}
        self.enqueue_result = enqueue_result
        self.enqueue_results = list(enqueue_results) if enqueue_results else []
        self.ongoing = ongoing
        self.status_value = status if status is not None else status_value

    async def enqueue(
        self,
        *,
        kind: str,
        queue: str,
        job_id: UUID,
        params: dict[str, Any] | None = None,
    ) -> bool:
        self.enqueued.append({"kind": kind, "queue": queue, "job_id": job_id, "params": params})
        self.params.append(dict(params) if params is not None else None)
        result = self.enqueue_results.pop(0) if self.enqueue_results else self.enqueue_result
        if result:
            self.statuses[job_id] = "queued"
        return result

    async def discard(self, *, job_id: UUID, queue: str) -> None:
        self.discarded.append({"job_id": job_id, "queue": queue})

    async def queue_ongoing(self, queue: str) -> int | None:
        return self.ongoing

    async def status(self, *, job_id: UUID, queue: str) -> str:
        return self.statuses.get(job_id, self.status_value)

    async def abort(self, *, job_id: UUID, queue: str) -> bool:
        self.aborted.append({"job_id": job_id, "queue": queue})
        return True


class ProbeStub:
    """A canned probe: one result repeats, several are consumed in order."""

    def __init__(self, *results: ProbeResult) -> None:
        self.results = list(results)
        self.calls: list[Path] = []

    async def __call__(self, path: Path | str) -> ProbeResult:
        self.calls.append(Path(path))
        if not self.results:
            raise MediaError("no canned probe result")
        if len(self.results) == 1:
            return self.results[0]
        return self.results.pop(0)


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


_PRESIGN_CAPS = StorageCapabilities(
    conditional_put=True,
    multipart=True,
    server_side_copy=True,
    range_get=True,
    listing=True,
    presigned_get=True,
)


class PresignableStore(FakeObjectStore):
    """Fake store that can mint presigned GET URLs (records every mint)."""

    def __init__(self) -> None:
        super().__init__()
        self.presigned_calls: list[tuple[str, int]] = []

    @property
    def capabilities(self) -> StorageCapabilities:
        return _PRESIGN_CAPS

    async def presigned_get_url(self, key: str, *, expires_s: int) -> str:
        self.presigned_calls.append((key, expires_s))
        return (
            f"https://store.example.test/{key}"
            f"?X-Amz-Signature=TESTSIGNATURE&X-Amz-Expires={expires_s}"
        )


__all__ = [
    "CountingStore",
    "FakeJobQueue",
    "FakeObjectStore",
    "PresignableStore",
    "ProbeStub",
]
