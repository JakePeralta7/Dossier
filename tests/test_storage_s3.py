"""S3ObjectStore against a stubbed boto3 client (no network), plus the
settings gate and the opt-in real-endpoint test reusing Task 1's env names.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import io
import json
import sys
import threading
import types
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from app.config import Settings
from app.core.exceptions import (
    StorageAlreadyExistsError,
    StorageError,
    StorageNotFoundError,
    StorageRangeNotSatisfiableError,
    StorageUnsupportedError,
)
from app.storage import resolve_s3_config
from app.storage.s3 import S3ObjectStore

_SECRET = "SECRET-SENTINEL-VALUE"
_LAST_MODIFIED = datetime(2026, 12, 10, tzinfo=UTC)


class StubClientError(Exception):
    def __init__(self, code: str, status: int, message: str) -> None:
        super().__init__(message)
        self.response = {
            "Error": {"Code": code, "Message": message},
            "ResponseMetadata": {"HTTPStatusCode": status},
        }


def _data(body: Any) -> bytes:
    if hasattr(body, "read"):
        value = body.read()
        return value if isinstance(value, bytes) else bytes(value)
    return bytes(body)


class NonSeekableReader:
    """A readable stream with no tell/seek: size is genuinely unknown."""

    def __init__(self, data: bytes) -> None:
        self._stream = io.BytesIO(data)

    def read(self, size: int = -1) -> bytes:
        return self._stream.read(size)


class StubS3Client:
    """Boto3-shaped fake recording calls; provider errors are injectable."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.uploads: dict[str, dict[str, Any]] = {}
        self.calls: list[str] = []
        self.put_if_none_match: list[tuple[str, str | None]] = []
        self.complete_if_none_match: list[tuple[str, str | None]] = []
        self.part_sizes: list[int] = []
        self.abort_calls: list[tuple[str, str]] = []
        self.errors: dict[str, BaseException] = {}
        self.error_on_part: tuple[int, BaseException] | None = None
        self.page_size = 2
        self.truncated_without_token = False
        self.delete_missing_errors = False
        self.corrupt_copy = False
        self.ignore_range = False
        self.range_start_override: int | None = None
        self.range_end_override: int | None = None
        self.range_total_override: str | None = None
        self.block_part: int | None = None
        self.presigned_calls: list[tuple[str, dict[str, Any], int | None]] = []
        self.part_entered = threading.Event()
        self.part_release = threading.Event()
        self._upload_counter = 0

    def _maybe_error(self, method: str) -> None:
        error = self.errors.get(method)
        if error is not None:
            raise error

    def put_object(
        self, *, Bucket: str, Key: str, Body: Any = b"", IfNoneMatch: str | None = None, **_: Any
    ) -> dict[str, Any]:
        self.calls.append("put_object")
        self.put_if_none_match.append((Key, IfNoneMatch))
        self._maybe_error("put_object")
        if IfNoneMatch == "*" and Key in self.objects:
            raise StubClientError(
                "PreconditionFailed", 412, f"exists for key signed with {_SECRET}"
            )
        self.objects[Key] = _data(Body)
        return {"ETag": '"opaque-etag"'}

    def get_object(
        self, *, Bucket: str, Key: str, Range: str | None = None, **_: Any
    ) -> dict[str, Any]:
        self.calls.append("get_object")
        self._maybe_error("get_object")
        data = self.objects.get(Key)
        if data is None:
            raise StubClientError("NoSuchKey", 404, f"missing {_SECRET}")
        if Range is None:
            return {"Body": io.BytesIO(data), "ContentLength": len(data)}
        if self.ignore_range:
            # A provider that ignores Range: 200 full body, no ContentRange.
            return {"Body": io.BytesIO(data), "ContentLength": len(data)}
        spec = Range.removeprefix("bytes=")
        if spec.startswith("-"):
            count = int(spec[1:])
            start = max(len(data) - count, 0)
            body = data[start:]
            return {
                "Body": io.BytesIO(body),
                "ContentLength": len(body),
                "ContentRange": f"bytes {start}-{len(data) - 1}/{len(data)}",
            }
        start_text, _, end_text = spec.partition("-")
        start = int(start_text)
        if start >= len(data):
            raise StubClientError("InvalidRange", 416, "beyond EOF")
        end = len(data) - 1 if not end_text else min(int(end_text), len(data) - 1)
        body = data[start : end + 1]
        header_start = start if self.range_start_override is None else self.range_start_override
        header_end = end if self.range_end_override is None else self.range_end_override
        header_total = (
            str(len(data)) if self.range_total_override is None else self.range_total_override
        )
        return {
            "Body": io.BytesIO(body),
            "ContentLength": len(body),
            "ContentRange": f"bytes {header_start}-{header_end}/{header_total}",
        }

    def generate_presigned_url(
        self,
        method: str,
        Params: dict[str, Any] | None = None,
        ExpiresIn: int | None = None,
        **_: Any,
    ) -> str:
        self.calls.append("generate_presigned_url")
        params = Params or {}
        self.presigned_calls.append((method, dict(params), ExpiresIn))
        self._maybe_error("generate_presigned_url")
        bucket = params.get("Bucket", "")
        key = params.get("Key", "")
        return f"https://s3.example.test/{bucket}/{key}?X-Amz-Signature=signed"

    def head_object(self, *, Bucket: str, Key: str, **_: Any) -> dict[str, Any]:
        self.calls.append("head_object")
        self._maybe_error("head_object")
        data = self.objects.get(Key)
        if data is None:
            raise StubClientError("404", 404, "not found")
        return {
            "ContentLength": len(data),
            "ETag": '"opaque-etag"',
            "LastModified": _LAST_MODIFIED,
        }

    def delete_object(self, *, Bucket: str, Key: str, **_: Any) -> dict[str, Any]:
        self.calls.append("delete_object")
        self._maybe_error("delete_object")
        if Key not in self.objects and self.delete_missing_errors:
            raise StubClientError("NoSuchKey", 404, "missing")
        self.objects.pop(Key, None)
        return {}

    def copy_object(
        self, *, Bucket: str, Key: str, CopySource: dict[str, Any], **_: Any
    ) -> dict[str, Any]:
        self.calls.append("copy_object")
        self._maybe_error("copy_object")
        source = self.objects.get(str(CopySource["Key"]))
        if source is None:
            raise StubClientError("NoSuchKey", 404, "no source")
        self.objects[Key] = source[:-1] if self.corrupt_copy else source
        return {"CopyObjectResult": {"ETag": '"opaque-etag"'}}

    def create_multipart_upload(self, *, Bucket: str, Key: str, **_: Any) -> dict[str, Any]:
        self.calls.append("create_multipart_upload")
        self._maybe_error("create_multipart_upload")
        self._upload_counter += 1
        upload_id = f"upload-{self._upload_counter}"
        self.uploads[upload_id] = {"Key": Key, "parts": {}}
        return {"UploadId": upload_id}

    def upload_part(
        self, *, Bucket: str, Key: str, UploadId: str, PartNumber: int, Body: Any, **_: Any
    ) -> dict[str, Any]:
        self.calls.append("upload_part")
        if self.block_part == PartNumber:
            self.part_entered.set()
            self.part_release.wait(timeout=10)
        if self.error_on_part is not None and self.error_on_part[0] == PartNumber:
            raise self.error_on_part[1]
        self._maybe_error("upload_part")
        data = _data(Body)
        self.part_sizes.append(len(data))
        upload = self.uploads.get(UploadId)
        if upload is not None:
            upload["parts"][PartNumber] = data
        return {"ETag": f'"part-{PartNumber}"'}

    def complete_multipart_upload(
        self,
        *,
        Bucket: str,
        Key: str,
        UploadId: str,
        MultipartUpload: dict[str, Any],
        IfNoneMatch: str | None = None,
        **_: Any,
    ) -> dict[str, Any]:
        self.calls.append("complete_multipart_upload")
        self.complete_if_none_match.append((Key, IfNoneMatch))
        self._maybe_error("complete_multipart_upload")
        if IfNoneMatch == "*" and Key in self.objects:
            # Rejected conditional complete: the upload stays alive for the
            # adapter's shielded abort, and the original object is preserved.
            raise StubClientError(
                "PreconditionFailed", 412, f"exists for key signed with {_SECRET}"
            )
        upload = self.uploads.pop(UploadId)
        ordered = sorted(MultipartUpload.get("Parts", []), key=lambda part: part["PartNumber"])
        self.objects[Key] = b"".join(upload["parts"][part["PartNumber"]] for part in ordered)
        return {"ETag": '"opaque-multipart"'}

    def abort_multipart_upload(
        self, *, Bucket: str, Key: str, UploadId: str, **_: Any
    ) -> dict[str, Any]:
        self.calls.append("abort_multipart_upload")
        self.abort_calls.append((Key, UploadId))
        self.uploads.pop(UploadId, None)
        return {}

    def list_objects_v2(
        self,
        *,
        Bucket: str,
        Prefix: str = "",
        Delimiter: str | None = None,
        ContinuationToken: str | None = None,
        **_: Any,
    ) -> dict[str, Any]:
        self.calls.append("list_objects_v2")
        self._maybe_error("list_objects_v2")
        descriptors: list[dict[str, Any]] = []
        prefixes: set[str] = set()
        for key in sorted(self.objects):
            if not key.startswith(Prefix):
                continue
            if Delimiter:
                remainder = key[len(Prefix) :]
                if Delimiter in remainder:
                    prefixes.add(Prefix + remainder.split(Delimiter, 1)[0] + Delimiter)
                    continue
            descriptors.append(
                {
                    "Key": key,
                    "Size": len(self.objects[key]),
                    "ETag": '"opaque-etag"',
                    "LastModified": _LAST_MODIFIED,
                }
            )
        for prefix in sorted(prefixes):
            descriptors.append({"Prefix": prefix})
        descriptors.sort(key=lambda item: item.get("Key") or item.get("Prefix") or "")
        offset = int(ContinuationToken or 0)
        page = descriptors[offset : offset + self.page_size]
        truncated = offset + self.page_size < len(descriptors)
        result: dict[str, Any] = {
            "Contents": [d for d in page if "Key" in d],
            "CommonPrefixes": [{"Prefix": d["Prefix"]} for d in page if "Prefix" in d],
            "IsTruncated": truncated,
        }
        if truncated and not self.truncated_without_token:
            result["NextContinuationToken"] = str(offset + self.page_size)
        return result


@pytest.fixture
def stub() -> StubS3Client:
    return StubS3Client()


@pytest.fixture
def store(stub: StubS3Client) -> S3ObjectStore:
    # Small thresholds exercise the multipart wiring without 64 MiB of data.
    return S3ObjectStore(stub, "bucket", multipart_threshold=1024, part_size=256)


def test_default_store_supports_conditional_put() -> None:
    default = S3ObjectStore(StubS3Client(), "bucket")
    assert default.capabilities.conditional_put is True
    # Measured defaults (see DEFAULT_PART_SIZE in app/storage/s3.py): serial
    # 8 MiB parts managed ~23 MB/s to the LAN endpoint, concurrent 64 MiB
    # parts ~85 MB/s on the same bench.
    assert default.part_size == 64 * 1024 * 1024
    assert default.upload_concurrency == 4
    assert default.capabilities.presigned_get is True


@pytest.mark.parametrize(
    ("requested", "expected"),
    [(1, 60), (3600, 3600), (10_000_000, 604800)],
)
async def test_presigned_get_url_records_params_and_clamps_ttl(
    store: S3ObjectStore, stub: StubS3Client, requested: int, expected: int
) -> None:
    url = await store.presigned_get_url("ep1/master.mov", expires_s=requested)

    assert url.startswith("https://s3.example.test/bucket/ep1/master.mov?")
    assert stub.presigned_calls == [
        ("get_object", {"Bucket": "bucket", "Key": "ep1/master.mov"}, expected)
    ]


async def test_presigned_get_url_provider_error_never_leaks_secret(
    store: S3ObjectStore, stub: StubS3Client
) -> None:
    stub.errors["generate_presigned_url"] = StubClientError(
        "AccessDenied", 403, f"denied while signing with {_SECRET} for a signed url"
    )

    with pytest.raises(StorageError) as caught:
        await store.presigned_get_url("ep1/master.mov", expires_s=3600)

    assert str(caught.value) == "object storage operation failed"
    assert _SECRET not in str(caught.value)
    assert caught.value.__cause__ is None


async def test_presigned_get_url_rejects_invalid_key(store: S3ObjectStore) -> None:
    with pytest.raises(StorageError):
        await store.presigned_get_url("../escape.mov", expires_s=3600)


async def test_fake_store_is_presign_incapable_and_raises_unsupported() -> None:
    from tests.fakes import FakeObjectStore

    fake = FakeObjectStore()
    assert fake.capabilities.presigned_get is False
    with pytest.raises(StorageUnsupportedError):
        await fake.presigned_get_url("ep1/master.mov", expires_s=3600)


def test_presigned_url_ttl_setting_default(tmp_path: Path) -> None:
    parsed = Settings(_env_file=None, config_dir=tmp_path)
    assert parsed.storage_presigned_url_ttl_s == 3600


async def test_small_put_is_single_and_hashes_while_streaming(
    store: S3ObjectStore, stub: StubS3Client
) -> None:
    body = b"small body"

    result = await store.put_stream("a.bin", io.BytesIO(body))

    assert result.sha256 == hashlib.sha256(body).hexdigest()
    assert result.size_bytes == len(body)
    assert stub.objects == {"a.bin": body}
    assert stub.calls.count("put_object") == 1
    assert "create_multipart_upload" not in stub.calls
    head = await store.head("a.bin")
    assert head is not None and head.etag == '"opaque-etag"'
    assert head.etag != result.sha256  # ETags are opaque, never the hash


async def test_large_put_uses_multipart_with_part_sized_parts(
    store: S3ObjectStore, stub: StubS3Client
) -> None:
    body = b"0123456789abcdef" * 100  # 1600 bytes: 6 full parts + tail

    result = await store.put_stream("big.bin", io.BytesIO(body))

    assert result.sha256 == hashlib.sha256(body).hexdigest()
    assert stub.objects["big.bin"] == body
    assert stub.calls.count("create_multipart_upload") == 1
    assert stub.calls.count("complete_multipart_upload") == 1
    assert stub.abort_calls == []
    # Parts upload concurrently, so completion order (and thus the stub's
    # append order) is not part order; the size multiset is the contract.
    assert sorted(stub.part_sizes) == sorted([256] * 6 + [len(body) - 256 * 6])
    assert stub.part_sizes.count(256) == 6  # every part but the tail is full


async def test_unknown_size_stream_decides_by_spooling_to_threshold(
    store: S3ObjectStore, stub: StubS3Client
) -> None:
    small = await store.put_stream("small.bin", NonSeekableReader(b"tiny"))  # type: ignore[arg-type]
    assert stub.objects["small.bin"] == b"tiny"
    assert small.size_bytes == 4
    assert "create_multipart_upload" not in stub.calls

    body = b"x" * 1500
    large = await store.put_stream("large.bin", NonSeekableReader(body))  # type: ignore[arg-type]
    assert large.sha256 == hashlib.sha256(body).hexdigest()
    assert stub.objects["large.bin"] == body
    assert "create_multipart_upload" in stub.calls


async def test_multipart_failure_aborts_and_redacts(
    store: S3ObjectStore, stub: StubS3Client
) -> None:
    stub.error_on_part = (2, RuntimeError(f"provider exploded with {_SECRET} inside"))

    with pytest.raises(StorageError) as caught:
        await store.put_stream("big.bin", io.BytesIO(b"y" * 1500))

    assert _SECRET not in str(caught.value)
    assert caught.value.__cause__ is None
    assert stub.abort_calls == [("big.bin", "upload-1")]
    assert "complete_multipart_upload" not in stub.calls
    assert stub.objects == {}
    assert stub.uploads == {}


async def test_multipart_cancel_aborts_in_shielded_cleanup(
    store: S3ObjectStore, stub: StubS3Client
) -> None:
    stub.block_part = 1
    task = asyncio.create_task(store.put_stream("big.bin", io.BytesIO(b"z" * 1500)))

    entered = await asyncio.to_thread(stub.part_entered.wait, 10)
    assert entered
    task.cancel()
    stub.part_release.set()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert stub.abort_calls == [("big.bin", "upload-1")]
    assert stub.uploads == {}
    assert stub.objects == {}


async def test_conditional_put_sends_if_none_match_and_412_preserves_original(
    store: S3ObjectStore, stub: StubS3Client
) -> None:
    assert store.capabilities.conditional_put is True

    result = await store.put_conditional("a.bin", io.BytesIO(b"first"))

    assert result.sha256 == hashlib.sha256(b"first").hexdigest()
    assert result.size_bytes == 5
    assert stub.objects == {"a.bin": b"first"}
    assert stub.put_if_none_match == [("a.bin", "*")]

    with pytest.raises(StorageAlreadyExistsError) as caught:
        await store.put_conditional("a.bin", io.BytesIO(b"second"))

    assert _SECRET not in str(caught.value)
    assert caught.value.__cause__ is None
    assert stub.objects == {"a.bin": b"first"}  # winner bytes preserved
    assert stub.put_if_none_match == [("a.bin", "*"), ("a.bin", "*")]

    # Provider 412 rejection on the unconditional path maps the same way,
    # without leaking the provider message.
    stub.errors["put_object"] = StubClientError(
        "PreconditionFailed", 412, f"exists for key signed with {_SECRET}"
    )
    with pytest.raises(StorageAlreadyExistsError) as rejected:
        await store.put_stream("other.bin", io.BytesIO(b"data"))
    assert _SECRET not in str(rejected.value)
    assert rejected.value.__cause__ is None


async def test_conditional_put_large_uses_multipart_complete_with_if_none_match(
    store: S3ObjectStore, stub: StubS3Client
) -> None:
    body = b"0123456789abcdef" * 100  # 1600 bytes: above the 1024 threshold

    result = await store.put_conditional("big.bin", io.BytesIO(body))

    assert result.sha256 == hashlib.sha256(body).hexdigest()
    assert stub.objects["big.bin"] == body
    assert stub.calls.count("create_multipart_upload") == 1
    assert stub.complete_if_none_match == [("big.bin", "*")]
    assert stub.put_if_none_match == []  # parts + Complete, never a single PUT
    assert stub.abort_calls == []


async def test_conditional_multipart_412_aborts_and_preserves_winner(
    store: S3ObjectStore, stub: StubS3Client
) -> None:
    stub.objects["big.bin"] = b"winner"
    body = b"0123456789abcdef" * 100

    with pytest.raises(StorageAlreadyExistsError) as caught:
        await store.put_conditional("big.bin", io.BytesIO(body))

    assert _SECRET not in str(caught.value)
    assert caught.value.__cause__ is None
    assert stub.objects == {"big.bin": b"winner"}
    assert stub.complete_if_none_match == [("big.bin", "*")]
    # The rejected Complete leaves the upload to the shielded abort.
    assert stub.abort_calls == [("big.bin", "upload-1")]
    assert stub.uploads == {}


async def test_conditional_unknown_size_multipart_412_aborts_and_preserves(
    store: S3ObjectStore, stub: StubS3Client
) -> None:
    """Unknown-size stream spooled past the threshold: 412 on Complete."""

    stub.objects["big.bin"] = b"winner"
    body = b"x" * 1500  # above the 1024 threshold once spooled

    with pytest.raises(StorageAlreadyExistsError) as caught:
        await store.put_conditional("big.bin", NonSeekableReader(body))  # type: ignore[arg-type]

    assert _SECRET not in str(caught.value)
    assert caught.value.__cause__ is None
    assert stub.objects == {"big.bin": b"winner"}
    assert stub.complete_if_none_match == [("big.bin", "*")]
    assert stub.abort_calls == [("big.bin", "upload-1")]
    assert stub.uploads == {}


async def test_conditional_put_unknown_size_routes_single_and_multipart(
    store: S3ObjectStore, stub: StubS3Client
) -> None:
    small = await store.put_conditional("small.bin", NonSeekableReader(b"tiny"))  # type: ignore[arg-type]
    assert small.size_bytes == 4
    assert stub.objects["small.bin"] == b"tiny"
    assert stub.put_if_none_match == [("small.bin", "*")]

    with pytest.raises(StorageAlreadyExistsError):
        await store.put_conditional("small.bin", NonSeekableReader(b"other"))  # type: ignore[arg-type]
    assert stub.objects["small.bin"] == b"tiny"

    body = b"x" * 1500
    large = await store.put_conditional("large.bin", NonSeekableReader(body))  # type: ignore[arg-type]
    assert large.sha256 == hashlib.sha256(body).hexdigest()
    assert stub.objects["large.bin"] == body
    assert stub.complete_if_none_match == [("large.bin", "*")]


async def test_conditional_put_empty_stream_over_large_hint_still_conditional(
    store: S3ObjectStore, stub: StubS3Client
) -> None:
    """A misleading size hint routes multipart, then falls back to one PUT."""

    result = await store.put_conditional("empty.bin", io.BytesIO(b""), size_hint=10_000)

    assert result.size_bytes == 0
    assert stub.objects == {"empty.bin": b""}
    assert stub.put_if_none_match == [("empty.bin", "*")]
    assert stub.abort_calls == [("empty.bin", "upload-1")]

    with pytest.raises(StorageAlreadyExistsError):
        await store.put_conditional("empty.bin", io.BytesIO(b""), size_hint=10_000)
    assert stub.objects == {"empty.bin": b""}


@pytest.mark.parametrize("code", ["Conflict", ""], ids=["coded", "codeless"])
async def test_conditional_put_409_is_plain_fail_closed_storage_error(
    store: S3ObjectStore, stub: StubS3Client, code: str
) -> None:
    """409 (concurrent-delete race) is never already-exists: retry whole write.

    The codeless variant exercises the status-only fallback branch.
    """

    stub.errors["put_object"] = StubClientError(
        code, 409, f"conflict for key signed with {_SECRET}"
    )

    with pytest.raises(StorageError) as caught:
        await store.put_conditional("a.bin", io.BytesIO(b"data"))

    assert type(caught.value) is StorageError
    assert not isinstance(caught.value, StorageAlreadyExistsError)
    assert _SECRET not in str(caught.value)
    assert caught.value.__cause__ is None
    assert stub.objects == {}


async def test_conditional_multipart_complete_409_is_plain_storage_error_and_aborts(
    store: S3ObjectStore, stub: StubS3Client
) -> None:
    body = b"0123456789abcdef" * 100
    stub.errors["complete_multipart_upload"] = StubClientError(
        "Conflict", 409, f"conflict for key signed with {_SECRET}"
    )

    with pytest.raises(StorageError) as caught:
        await store.put_conditional("big.bin", io.BytesIO(body))

    assert type(caught.value) is StorageError
    assert not isinstance(caught.value, StorageAlreadyExistsError)
    assert _SECRET not in str(caught.value)
    assert caught.value.__cause__ is None
    assert stub.objects == {}
    # No silent Complete retry: the upload is aborted shielded instead.
    assert stub.calls.count("complete_multipart_upload") == 1
    assert stub.abort_calls == [("big.bin", "upload-1")]
    assert stub.uploads == {}


async def test_head_missing_is_none_but_other_errors_raise_and_redact(
    store: S3ObjectStore, stub: StubS3Client
) -> None:
    assert await store.head("missing.bin") is None

    stub.errors["head_object"] = StubClientError("AccessDenied", 403, f"denied for {_SECRET}")
    with pytest.raises(StorageError) as caught:
        await store.head("a.bin")
    assert _SECRET not in str(caught.value)


async def test_range_get_clamps_and_beyond_eof_is_domain_range_error(
    store: S3ObjectStore, stub: StubS3Client
) -> None:
    stub.objects["a.bin"] = b"0123456789"

    ranged = await store.get_range("a.bin", 2, 5)
    assert ranged.stream.read() == b"2345"
    assert ranged.content_range == "bytes 2-5/10"
    ranged.stream.close()

    clamped = await store.get_range("a.bin", 8, 10_000)
    assert clamped.stream.read() == b"89"
    clamped.stream.close()

    with pytest.raises(StorageRangeNotSatisfiableError):
        await store.get_range("a.bin", 10)
    with pytest.raises(StorageNotFoundError):
        await store.get_stream("missing.bin")


async def test_range_get_rejects_full_body_without_content_range(
    store: S3ObjectStore, stub: StubS3Client
) -> None:
    """A provider ignoring Range (200 full body) must not become a corrupt 206."""

    stub.objects["a.bin"] = b"0123456789"
    stub.ignore_range = True

    with pytest.raises(StorageUnsupportedError) as caught:
        await store.get_range("a.bin", 2, 5)

    assert type(caught.value) is StorageUnsupportedError
    assert _SECRET not in str(caught.value)


@pytest.mark.parametrize(
    ("start", "end", "overrides"),
    [
        (2, 5, {"range_start_override": 0}),
        (2, 5, {"range_end_override": 4}),
        (8, None, {"range_end_override": 8}),
        (2, 10_000, {"range_end_override": 5}),
        (2, 5, {"range_total_override": "*"}),
    ],
)
async def test_range_get_rejects_mismatched_content_range(
    store: S3ObjectStore,
    stub: StubS3Client,
    start: int,
    end: int | None,
    overrides: dict[str, Any],
) -> None:
    stub.objects["a.bin"] = b"0123456789"
    for attribute, value in overrides.items():
        setattr(stub, attribute, value)

    with pytest.raises(StorageError) as caught:
        await store.get_range("a.bin", start, end)

    assert type(caught.value) is StorageError
    assert _SECRET not in str(caught.value)


async def test_no_such_bucket_on_head_is_generic_storage_error(
    store: S3ObjectStore, stub: StubS3Client
) -> None:
    """A bucket-level 404 is not a missing object: code wins over status."""

    stub.errors["head_object"] = StubClientError(
        "NoSuchBucket", 404, f"bucket is gone for {_SECRET}"
    )
    with pytest.raises(StorageError) as caught:
        await store.head("a.bin")
    assert type(caught.value) is StorageError
    assert not isinstance(caught.value, StorageNotFoundError)
    assert _SECRET not in str(caught.value)
    assert caught.value.__cause__ is None

    # Any coded error outranks a bare 404 status, not just NoSuchBucket.
    stub.errors["head_object"] = StubClientError("AccessDenied", 404, "denied")
    with pytest.raises(StorageError) as coded:
        await store.head("a.bin")
    assert type(coded.value) is StorageError


async def test_no_such_bucket_on_delete_raises_instead_of_succeeding(
    store: S3ObjectStore, stub: StubS3Client
) -> None:
    stub.errors["delete_object"] = StubClientError(
        "NoSuchBucket", 404, f"bucket is gone for {_SECRET}"
    )

    with pytest.raises(StorageError) as caught:
        await store.delete("a.bin")

    assert type(caught.value) is StorageError
    assert not isinstance(caught.value, StorageNotFoundError)
    assert _SECRET not in str(caught.value)


async def test_codeless_404_still_falls_back_to_status(
    store: S3ObjectStore, stub: StubS3Client
) -> None:
    stub.errors["head_object"] = StubClientError("", 404, "not found")
    assert await store.head("missing.bin") is None

    stub.errors["delete_object"] = StubClientError("", 404, "not found")
    await store.delete("missing.bin")  # status fallback: idempotent delete


async def test_listing_exhausts_pages_and_delimiter_groups_prefixes(
    store: S3ObjectStore, stub: StubS3Client
) -> None:
    for key in ("a/1.txt", "a/b/2.txt", "a/b/c/3.txt", "x.txt", "y.txt"):
        stub.objects[key] = b"x"

    keys = [entry.key async for entry in store.list_objects("")]
    assert keys == ["a/1.txt", "a/b/2.txt", "a/b/c/3.txt", "x.txt", "y.txt"]

    delimited = [entry.key async for entry in store.list_objects("a/", delimiter="/")]
    assert delimited == ["a/1.txt", "a/b/"]


async def test_truncated_listing_without_token_fails_closed(
    store: S3ObjectStore, stub: StubS3Client
) -> None:
    for key in ("a.txt", "b.txt", "c.txt"):
        stub.objects[key] = b"x"
    stub.truncated_without_token = True

    with pytest.raises(StorageError):
        _ = [entry async for entry in store.list_objects("")]


async def test_repeating_continuation_token_fails_closed(
    store: S3ObjectStore, stub: StubS3Client
) -> None:
    calls = 0

    def repeating(**_kwargs: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {
            "Contents": [{"Key": "a.txt", "Size": 1, "ETag": '"e"'}],
            "IsTruncated": True,
            "NextContinuationToken": "same-token",
        }

    stub.list_objects_v2 = repeating  # type: ignore[method-assign]
    with pytest.raises(StorageError):
        _ = [entry async for entry in store.list_objects("")]
    assert calls == 2  # bounded: a repeated token must not loop forever


async def test_repeating_multipart_markers_fail_closed(
    store: S3ObjectStore, stub: StubS3Client
) -> None:
    calls = 0

    def repeating(**_kwargs: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {
            "Uploads": [{"Key": "a.txt", "UploadId": "u-1"}],
            "IsTruncated": True,
            "NextKeyMarker": "a.txt",
            "NextUploadIdMarker": "u-1",
        }

    stub.list_multipart_uploads = repeating  # type: ignore[attr-defined]
    with pytest.raises(StorageError):
        _ = [entry async for entry in store.list_multipart_uploads("")]
    assert calls == 2


async def test_copy_head_verifies_destination(store: S3ObjectStore, stub: StubS3Client) -> None:
    stub.objects["src.bin"] = b"source-bytes"

    head = await store.copy("src.bin", "dst.bin")
    assert head.size_bytes == len(b"source-bytes")
    assert stub.objects["dst.bin"] == b"source-bytes"

    with pytest.raises(StorageNotFoundError):
        await store.copy("missing.bin", "dst2.bin")

    stub.corrupt_copy = True
    with pytest.raises(StorageError):
        await store.copy("src.bin", "dst3.bin")


async def test_delete_missing_is_idempotent_under_both_provider_shapes(
    store: S3ObjectStore, stub: StubS3Client
) -> None:
    await store.delete("missing.bin")  # no-error shape
    stub.delete_missing_errors = True
    await store.delete("missing.bin")  # 404-error shape, still idempotent

    stub.objects["a.bin"] = b"x"
    await store.delete("a.bin")
    assert stub.objects == {}


# ------------------------------------------------------------------- settings


def _clear_s3_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for variable in (
        "DOSSIER_S3_ENDPOINT_URL",
        "DOSSIER_S3_BUCKET",
        "DOSSIER_S3_REGION",
        "DOSSIER_S3_ADDRESSING_STYLE",
        "DOSSIER_S3_ACCESS_KEY_FILE",
        "DOSSIER_S3_SECRET_KEY_FILE",
        "DOSSIER_CONFIG_DIR",
    ):
        monkeypatch.delenv(variable, raising=False)


def _write_persisted_s3(tmp_path: Path, *, bucket: str = "persisted-bucket") -> tuple[Path, Path]:
    access = tmp_path / "s3_access_key"
    secret = tmp_path / "s3_secret_key"
    access.write_text("AKID-SENTINEL\n", encoding="utf-8")
    secret.write_text(f"{_SECRET}\n", encoding="utf-8")
    (tmp_path / "settings.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "s3_endpoint_url": "https://persisted.example.test:9000",
                "s3_bucket": bucket,
                "s3_access_key_file": str(access),
                "s3_secret_key_file": str(secret),
            }
        ),
        encoding="utf-8",
    )
    return access, secret


class _FakeBotocoreConfig:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


def _install_fake_boto3(monkeypatch: pytest.MonkeyPatch, captured: dict[str, Any]) -> None:
    boto3 = types.ModuleType("boto3")

    def client(service: str, **kwargs: Any) -> StubS3Client:
        captured["service"] = service
        captured.update(kwargs)
        return StubS3Client()

    boto3.client = client  # type: ignore[attr-defined]
    botocore = types.ModuleType("botocore")
    config_module = types.ModuleType("botocore.config")
    config_module.Config = _FakeBotocoreConfig  # type: ignore[attr-defined]
    botocore.config = config_module  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "boto3", boto3)
    monkeypatch.setitem(sys.modules, "botocore", botocore)
    monkeypatch.setitem(sys.modules, "botocore.config", config_module)


def test_s3_factory_stays_fail_closed_for_partial_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_s3_env(monkeypatch)
    from app.storage import object_store_for_datasets

    parsed = Settings(
        _env_file=None,
        config_dir=tmp_path,
    )
    with pytest.raises(StorageError) as caught:
        object_store_for_datasets(parsed)
    assert "DOSSIER_S3_ENDPOINT_URL" in str(caught.value)

    endpoint_only = Settings(
        _env_file=None,
        config_dir=tmp_path,
        s3_endpoint_url="https://s3.example.test:9000",
        s3_bucket="bucket",
    )
    with pytest.raises(StorageError) as caught_keys:
        object_store_for_datasets(endpoint_only)
    assert "S3 access key is not configured" in str(caught_keys.value)


def test_s3_factory_sees_persisted_values_written_after_construction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The live re-read seam: persisted PostgreSQL values need no restart."""
    _clear_s3_env(monkeypatch)
    from app.config import Settings
    from app.core.settings_runtime import (
        PersistedSnapshot,
        apply_snapshot_to_settings,
        reset_runtime_settings_state,
    )
    from app.storage import object_store_for_datasets

    reset_runtime_settings_state()
    parsed = Settings(_env_file=None, config_dir=tmp_path)
    assert resolve_s3_config(parsed).configured is False
    snapshot = PersistedSnapshot(
        revision=1,
        values={
            "s3_endpoint_url": "https://persisted.example.test:9000",
            "s3_bucket": "persisted-bucket",
        },
        secrets={"s3_access_key": "AKID", "s3_secret_key": _SECRET},
        secret_keys=frozenset({"s3_access_key", "s3_secret_key"}),
    )
    apply_snapshot_to_settings(snapshot, parsed)
    captured: dict[str, Any] = {}
    _install_fake_boto3(monkeypatch, captured)

    store = object_store_for_datasets(parsed)

    assert store.bucket == "persisted-bucket"
    assert captured["endpoint_url"] == "https://persisted.example.test:9000"
    assert captured["config"].kwargs["s3"] == {"addressing_style": "path"}


def test_s3_factory_ignores_live_env_over_persisted_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_s3_env(monkeypatch)
    from app.config import Settings
    from app.core.settings_runtime import (
        PersistedSnapshot,
        apply_snapshot_to_settings,
        reset_runtime_settings_state,
    )
    from app.storage import object_store_for_datasets

    reset_runtime_settings_state()
    parsed = Settings(_env_file=None, config_dir=tmp_path)
    apply_snapshot_to_settings(
        PersistedSnapshot(
            revision=1,
            values={
                "s3_endpoint_url": "https://persisted.example.test:9000",
                "s3_bucket": "persisted-bucket",
            },
            secrets={"s3_access_key": "AKID", "s3_secret_key": _SECRET},
            secret_keys=frozenset({"s3_access_key", "s3_secret_key"}),
        ),
        parsed,
    )
    monkeypatch.setenv("DOSSIER_S3_BUCKET", "env-live-bucket")
    captured: dict[str, Any] = {}
    _install_fake_boto3(monkeypatch, captured)

    store = object_store_for_datasets(parsed)

    assert store.bucket == "persisted-bucket"


def test_s3_factory_init_kwargs_win_over_the_persisted_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_s3_env(monkeypatch)
    from app.config import Settings
    from app.core.settings_runtime import (
        PersistedSnapshot,
        apply_snapshot_to_settings,
        reset_runtime_settings_state,
    )
    from app.storage import object_store_for_datasets

    reset_runtime_settings_state()
    persisted = Settings(_env_file=None, config_dir=tmp_path)
    apply_snapshot_to_settings(
        PersistedSnapshot(
            revision=1,
            values={
                "s3_endpoint_url": "https://persisted.example.test:9000",
                "s3_bucket": "persisted-bucket",
            },
            secrets={"s3_access_key": "AKID", "s3_secret_key": _SECRET},
            secret_keys=frozenset({"s3_access_key", "s3_secret_key"}),
        ),
        persisted,
    )
    parsed = Settings(
        _env_file=None,
        config_dir=tmp_path,
        s3_bucket="init-bucket",
        s3_endpoint_url="https://init.example.test:9000",
        s3_access_key="INIT-AKID",
        s3_secret_key="INIT-SECRET",
    )
    captured: dict[str, Any] = {}
    _install_fake_boto3(monkeypatch, captured)

    store = object_store_for_datasets(parsed)

    assert store.bucket == "init-bucket"
    assert captured["endpoint_url"] == "https://init.example.test:9000"
    assert captured["aws_access_key_id"] == "INIT-AKID"


def test_resolve_s3_config_ignores_blank_env_and_uses_persisted_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_s3_env(monkeypatch)
    from app.config import Settings
    from app.core.settings_runtime import (
        PersistedSnapshot,
        apply_snapshot_to_settings,
        reset_runtime_settings_state,
    )
    from app.storage import resolve_s3_config

    reset_runtime_settings_state()
    parsed = Settings(_env_file=None, config_dir=tmp_path)
    apply_snapshot_to_settings(
        PersistedSnapshot(
            revision=1,
            values={
                "s3_endpoint_url": "https://persisted.example.test:9000",
                "s3_bucket": "persisted-bucket",
                "s3_region": "eu-file-1",
                "s3_addressing_style": "virtual",
            },
            secrets={"s3_access_key": "AKID", "s3_secret_key": _SECRET},
            secret_keys=frozenset({"s3_access_key", "s3_secret_key"}),
        ),
        parsed,
    )

    monkeypatch.setenv("DOSSIER_S3_REGION", "")
    monkeypatch.setenv("DOSSIER_S3_ADDRESSING_STYLE", "  ")
    monkeypatch.setenv("DOSSIER_CONFIG_DIR", "")

    resolved = resolve_s3_config(parsed)

    assert resolved.region == "eu-file-1"
    assert resolved.addressing_style == "virtual"
    assert resolved.bucket == "persisted-bucket"


@pytest.mark.parametrize(
    ("addressing_style", "expected_s3"),
    [
        ("path", {"addressing_style": "path"}),
        ("virtual", {"addressing_style": "virtual"}),
        ("auto", None),
    ],
)
def test_from_config_wires_addressing_style_into_boto3_config(
    monkeypatch: pytest.MonkeyPatch,
    addressing_style: str,
    expected_s3: dict[str, str] | None,
) -> None:
    captured: dict[str, Any] = {}
    _install_fake_boto3(monkeypatch, captured)

    S3ObjectStore.from_config(
        endpoint_url="https://s3.example.test:9000",
        bucket="bucket",
        access_key="akid",
        secret_key="secret",
        addressing_style=addressing_style,
    )

    if expected_s3 is None:
        assert "s3" not in captured["config"].kwargs  # auto: botocore decides
    else:
        assert captured["config"].kwargs["s3"] == expected_s3


@pytest.mark.parametrize("raw", ["s3.example.test:9000", "//s3.example.test:9000"])
def test_from_config_defaults_schemesless_endpoint_to_http(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    captured: dict[str, Any] = {}
    _install_fake_boto3(monkeypatch, captured)

    S3ObjectStore.from_config(
        endpoint_url=raw,
        bucket="bucket",
        access_key="akid",
        secret_key="secret",
    )

    assert captured["endpoint_url"] == "http://s3.example.test:9000"


def test_from_config_rejects_unknown_addressing_style(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}
    _install_fake_boto3(monkeypatch, captured)

    with pytest.raises(StorageError):
        S3ObjectStore.from_config(
            endpoint_url="https://s3.example.test:9000",
            bucket="bucket",
            access_key="akid",
            secret_key="secret",
            addressing_style="bogus",
        )
    assert "client" not in captured


def test_storage_factory_fails_closed_when_stored_secrets_unreadable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_s3_env(monkeypatch)
    from app.config import Settings
    from app.core.settings_runtime import (
        PersistedSnapshot,
        apply_snapshot_to_settings,
        reset_runtime_settings_state,
    )
    from app.storage import object_store_for_datasets

    reset_runtime_settings_state()
    parsed = Settings(_env_file=None, config_dir=tmp_path)
    apply_snapshot_to_settings(
        PersistedSnapshot(
            revision=1,
            values={
                "s3_endpoint_url": "https://s3.example.test:9000",
                "s3_bucket": "bucket",
            },
            secret_keys=frozenset({"s3_access_key", "s3_secret_key"}),
            secret_errors={
                "s3_access_key": "settings_key_missing",
                "s3_secret_key": "settings_key_missing",
            },
        ),
        parsed,
    )

    with pytest.raises(StorageError) as caught:
        object_store_for_datasets(parsed)
    assert "DOSSIER_SETTINGS_KEY" in str(caught.value)
    assert _SECRET not in str(caught.value)


def test_s3_settings_accept_complete_explicit_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_s3_env(monkeypatch)

    parsed = Settings(
        _env_file=None,
        s3_endpoint_url="  https://s3.example.test:9000  ",
        s3_bucket="bucket",
        s3_region="eu-test-1",
        s3_access_key="AKID-SENTINEL",
        s3_secret_key=_SECRET,
    )

    assert parsed.s3_endpoint_url == "https://s3.example.test:9000"
    assert parsed.s3_region == "eu-test-1"
    assert parsed.s3_addressing_style == "path"
    resolved = resolve_s3_config(parsed)
    assert resolved.configured is True
    assert _SECRET not in repr(parsed)
    assert _SECRET not in repr(resolved)
    assert "AKID-SENTINEL" not in repr(parsed)
    assert "AKID-SENTINEL" not in repr(resolved)


# ------------------------------------------------------- gated real endpoint


def _real_s3_ready() -> bool:
    if importlib.util.find_spec("boto3") is None:
        return False
    from tools.spike_s3 import spike_env_missing

    return not spike_env_missing()


@pytest.mark.skipif(
    not _real_s3_ready(),
    reason="set DOSSIER_S3_* endpoint/bucket/file credentials for the gated test",
)
async def test_real_s3_object_store_round_trip() -> None:
    import uuid

    from tools.spike_s3 import create_client, load_config

    config = load_config()
    store = S3ObjectStore(create_client(config), config.bucket)
    key = f"object-store-test-{uuid.uuid4().hex}/round-trip.bin"
    conditional_key = f"object-store-test-{uuid.uuid4().hex}/conditional.bin"
    body = b"dossier object store gated test"
    try:
        result = await store.put_stream(key, io.BytesIO(body), size_hint=len(body))
        assert result.sha256 == hashlib.sha256(body).hexdigest()
        head = await store.head(key)
        assert head is not None and head.size_bytes == len(body)
        streamed = await store.get_stream(key)
        try:
            assert streamed.stream.read() == body
        finally:
            streamed.stream.close()
        ranged = await store.get_range(key, 2, 5)
        try:
            assert ranged.stream.read() == body[2:6]
        finally:
            ranged.stream.close()
        keys = [entry.key async for entry in store.list_objects(key.rsplit("/", 1)[0] + "/")]
        assert keys == [key]
        # Conditional create against the real endpoint: first PUT wins, the
        # second is already-exists with the winner's bytes preserved.
        assert store.capabilities.conditional_put is True
        created = await store.put_conditional(conditional_key, io.BytesIO(b"winner"), size_hint=6)
        assert created.sha256 == hashlib.sha256(b"winner").hexdigest()
        with pytest.raises(StorageAlreadyExistsError):
            await store.put_conditional(conditional_key, io.BytesIO(b"loser"), size_hint=5)
        streamed = await store.get_stream(conditional_key)
        try:
            assert streamed.stream.read() == b"winner"
        finally:
            streamed.stream.close()
    finally:
        await store.delete(key)
        await store.delete(conditional_key)


@pytest.mark.skipif(
    not _real_s3_ready(),
    reason="set DOSSIER_S3_* endpoint/bucket/file credentials for the gated test",
)
async def test_real_s3_conditional_multipart_conflict_preserves_original() -> None:
    """Adapter-level conditional MULTIPART against the real endpoint.

    A body above a 5 MiB threshold/part size goes through
    ``put_conditional`` as multipart (Complete carries ``If-None-Match``);
    the second conditional PUT is already-exists and the winner's bytes
    survive intact. The 5 MiB part size keeps non-final parts at the
    provider minimum without a 64 MiB default-threshold body.
    """
    import uuid

    from tools.spike_s3 import create_client, load_config

    config = load_config()
    part = 5 * 1024 * 1024
    store = S3ObjectStore(
        create_client(config),
        config.bucket,
        multipart_threshold=part,
        part_size=part,
    )
    key = f"object-store-test-{uuid.uuid4().hex}/conditional-multipart.bin"
    winner = b"w" * part + b"tail-winner"
    loser = b"l" * part + b"tail-loser"
    try:
        created = await store.put_conditional(key, io.BytesIO(winner), size_hint=len(winner))
        assert created.sha256 == hashlib.sha256(winner).hexdigest()
        assert created.size_bytes == len(winner)
        with pytest.raises(StorageAlreadyExistsError):
            await store.put_conditional(key, io.BytesIO(loser), size_hint=len(loser))
        streamed = await store.get_stream(key)
        try:
            assert streamed.stream.read() == winner
        finally:
            streamed.stream.close()
    finally:
        await store.delete(key)
