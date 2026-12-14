"""S3-compatible object store over a boto3 sync client.

Every boto3 call runs via ``anyio.to_thread`` behind the async protocol.
SHA-256 is computed while streaming the source; S3 ETags are opaque and
never compared to stored hashes. Multipart parts are 64 MiB and upload with bounded
concurrency (see ``DEFAULT_PART_SIZE``); only streams at or above the 64 MiB
threshold go multipart; a failed or cancelled multipart is aborted from shielded
cleanup so a half-uploaded object never becomes visible.

Capability flags follow the Phase 0 record in ``docs/storage.md`` as
refreshed by the RustFS local verification: conditional PUT is verified
there (single PUT and multipart Complete both reject with 412), so the S3
adapter reports ``conditional_put=True``. A 412 maps to
``StorageAlreadyExistsError``; a 409 Conflict (the concurrent-delete race
in the AWS semantics) maps to a plain fail-closed ``StorageError`` - the
caller retries the whole write, never a multipart Complete. Provider
errors surface as domain errors with fixed messages - never the
provider's message, which may echo credential material.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import AsyncIterator, Iterable
from contextlib import suppress
from functools import partial
from typing import Any, BinaryIO, cast

import anyio

from app.core.exceptions import (
    StorageAlreadyExistsError,
    StorageError,
    StorageNotFoundError,
    StorageRangeNotSatisfiableError,
    StorageUnsupportedError,
)
from app.storage.base import (
    CHUNK_SIZE,
    MultipartUploadEntry,
    ObjectEntry,
    ObjectHead,
    PutResult,
    StorageCapabilities,
    StreamedObject,
    as_utc,
    read_up_to,
    stream_remaining,
    validate_object_key,
)

DEFAULT_MULTIPART_THRESHOLD = 64 * 1024 * 1024
# 64 MiB parts with 4 concurrent uploads measured ~85 MB/s to the LAN
# TrueNAS endpoint vs ~23 MB/s for serial parts (1 GiB bench, 2026-12-14):
# per-part request latency, not the 1 GbE link, bounded the serial path.
# 64 MiB also keeps a 64 GiB upload near 1024 parts, far under S3's 10000.
DEFAULT_PART_SIZE = 64 * 1024 * 1024
DEFAULT_UPLOAD_CONCURRENCY = 4

_CAPABILITIES = StorageCapabilities(
    conditional_put=True,
    multipart=True,
    server_side_copy=True,
    range_get=True,
    listing=True,
    presigned_get=True,
)

# Presigned-URL lifetimes: S3 caps a SigV4 presign at 7 days; below 60 s a
# URL can expire between minting and the consumer opening it.
_PRESIGNED_MIN_EXPIRES_S = 60
_PRESIGNED_MAX_EXPIRES_S = 604800

_NOT_FOUND_CODES = frozenset({"NoSuchKey", "NotFound", "404", "NoSuchUpload"})
_ALREADY_EXISTS_CODES = frozenset({"PreconditionFailed"})
# 409 on a conditional write (e.g. a concurrent delete raced the PUT or the
# multipart Complete): fail closed as a plain StorageError, never as
# already-exists - the caller retries the whole write.
_CONFLICT_CODES = frozenset({"Conflict", "409"})
_RANGE_CODES = frozenset({"InvalidRange"})
_UNSUPPORTED_CODES = frozenset({"NotImplemented", "501"})
_CONTENT_RANGE_RE = re.compile(r"^bytes (\d+)-(\d+)/(\d+|\*)$")


def _flatten_errors(group: BaseExceptionGroup) -> list[BaseException]:
    """Flatten nested exception groups from a multipart task group."""

    flattened: list[BaseException] = []
    for error in group.exceptions:
        if isinstance(error, BaseExceptionGroup):
            flattened.extend(_flatten_errors(error))
        else:
            flattened.append(error)
    return flattened


_ADDRESSING_STYLES = frozenset({"path", "virtual", "auto"})


def _normalize_endpoint_url(endpoint_url: str) -> str:
    """Scheme-less endpoints (``truenas.example:9000``) are plain-http S3.

    Env/persisted values may omit the scheme (the wizard schema normalizes
    its own input the same way); boto3 needs an explicit scheme, and the
    LAN default is http, never an silent https upgrade.
    """

    text = str(endpoint_url).strip()
    if text and "://" not in text:
        return "http://" + text.lstrip("/")
    return text


def _build_client(
    *,
    endpoint_url: str,
    region: str,
    access_key: str,
    secret_key: str,
    addressing_style: str = "path",
) -> Any:
    """A boto3 S3 client shaped like the Phase 0 spike's (hypotheses, not facts).

    ``addressing_style`` follows the spike tool: ``path``/``virtual`` pin the
    botocore ``s3.addressing_style`` knob, ``auto`` omits it and lets
    botocore decide. An unknown style fails closed before any client exists.
    """

    style = str(addressing_style).strip().lower() or "path"
    if style not in _ADDRESSING_STYLES:
        raise StorageError("object store is not configured")
    try:
        import boto3
        from botocore.config import Config
    except ImportError:
        raise StorageUnsupportedError("boto3 is not installed") from None
    kwargs: dict[str, Any] = {
        "signature_version": "s3v4",
        "connect_timeout": 5,
        "read_timeout": 60,
        "retries": {"max_attempts": 4, "mode": "standard"},
        "request_checksum_calculation": "when_required",
        "response_checksum_validation": "when_required",
    }
    if style in {"path", "virtual"}:
        kwargs["s3"] = {"addressing_style": style}
    try:
        client_config = Config(**kwargs)
    except TypeError:  # older botocore without checksum knobs
        kwargs.pop("request_checksum_calculation", None)
        kwargs.pop("response_checksum_validation", None)
        client_config = Config(**kwargs)
    try:
        return boto3.client(
            "s3",
            endpoint_url=_normalize_endpoint_url(endpoint_url),
            region_name=region,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            config=client_config,
        )
    except Exception:
        raise StorageError("object store is not configured") from None


class S3ObjectStore:
    """Object store over an injected boto3-shaped client and bucket."""

    def __init__(
        self,
        client: Any,
        bucket: str,
        *,
        multipart_threshold: int = DEFAULT_MULTIPART_THRESHOLD,
        part_size: int = DEFAULT_PART_SIZE,
        upload_concurrency: int = DEFAULT_UPLOAD_CONCURRENCY,
    ) -> None:
        # The credential values live only inside the boto3 client; error
        # mapping below uses fixed messages, so nothing here needs them.
        if not str(bucket).strip():
            raise StorageError("object storage bucket is not configured")
        if multipart_threshold < 0 or part_size < 1 or upload_concurrency < 1:
            raise StorageError("object storage operation failed")
        self._client = client
        self._bucket = str(bucket).strip()
        self._multipart_threshold = multipart_threshold
        self._part_size = part_size
        self._upload_concurrency = upload_concurrency

    @classmethod
    def from_config(
        cls,
        *,
        endpoint_url: str,
        bucket: str,
        region: str = "us-east-1",
        access_key: str,
        secret_key: str,
        addressing_style: str = "path",
        multipart_threshold: int = DEFAULT_MULTIPART_THRESHOLD,
        part_size: int = DEFAULT_PART_SIZE,
        upload_concurrency: int = DEFAULT_UPLOAD_CONCURRENCY,
    ) -> S3ObjectStore:
        client = _build_client(
            endpoint_url=endpoint_url,
            region=region,
            access_key=access_key,
            secret_key=secret_key,
            addressing_style=addressing_style,
        )
        return cls(
            client,
            bucket,
            multipart_threshold=multipart_threshold,
            part_size=part_size,
            upload_concurrency=upload_concurrency,
        )

    @property
    def capabilities(self) -> StorageCapabilities:
        return _CAPABILITIES

    @property
    def bucket(self) -> str:
        return self._bucket

    @property
    def multipart_threshold(self) -> int:
        return self._multipart_threshold

    @property
    def part_size(self) -> int:
        return self._part_size

    @property
    def upload_concurrency(self) -> int:
        return self._upload_concurrency

    # -------------------------------------------------------------- errors

    def _map_error(self, exc: BaseException) -> StorageError:
        """Classify a provider error without ever carrying its message.

        The provider error *code* decides whenever one is present: a bare
        HTTP 404 must never mask a bucket-level failure (``NoSuchBucket``)
        as a missing object. Status is only a fallback for codeless errors.
        """

        code: str | None = None
        status: int | None = None
        response = getattr(exc, "response", None)
        if isinstance(response, dict):
            error = response.get("Error") or {}
            if isinstance(error, dict) and error.get("Code") is not None:
                code = str(error["Code"]).strip() or None
            metadata = response.get("ResponseMetadata") or {}
            if isinstance(metadata, dict) and isinstance(
                metadata.get("HTTPStatusCode"), int
            ):
                status = metadata["HTTPStatusCode"]
        if code is not None:
            if code in _UNSUPPORTED_CODES:
                return StorageUnsupportedError(
                    "object storage operation is not supported by this backend"
                )
            if code in _NOT_FOUND_CODES:
                return StorageNotFoundError("object was not found in object storage")
            if code in _CONFLICT_CODES:
                return StorageError("object storage operation failed")
            if code in _ALREADY_EXISTS_CODES:
                return StorageAlreadyExistsError(
                    "object already exists in object storage"
                )
            if code in _RANGE_CODES:
                return StorageRangeNotSatisfiableError(
                    "requested byte range not satisfiable"
                )
            return StorageError("object storage operation failed")
        if status == 501:
            return StorageUnsupportedError(
                "object storage operation is not supported by this backend"
            )
        if status == 404:
            return StorageNotFoundError("object was not found in object storage")
        if status == 409:
            return StorageError("object storage operation failed")
        if status == 412:
            return StorageAlreadyExistsError("object already exists in object storage")
        if status == 416:
            return StorageRangeNotSatisfiableError(
                "requested byte range not satisfiable"
            )
        return StorageError("object storage operation failed")

    async def _call(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return await anyio.to_thread.run_sync(partial(func, *args, **kwargs))
        except StorageError:
            raise
        except Exception as exc:
            if isinstance(exc, anyio.get_cancelled_exc_class()):
                raise
            raise self._map_error(exc) from None

    # --------------------------------------------------------------- reads

    async def head(self, key: str) -> ObjectHead | None:
        validate_object_key(key)
        try:
            response = await self._call(
                self._client.head_object, Bucket=self._bucket, Key=key
            )
        except StorageNotFoundError:
            return None
        size = response.get("ContentLength") if isinstance(response, dict) else None
        if not isinstance(size, int):
            raise StorageError("object storage operation failed")
        etag = response.get("ETag")
        return ObjectHead(
            key=key,
            size_bytes=size,
            last_modified=as_utc(response.get("LastModified")),
            etag=str(etag) if etag is not None else None,
        )

    async def get_stream(self, key: str) -> StreamedObject:
        validate_object_key(key)
        response = await self._call(
            self._client.get_object, Bucket=self._bucket, Key=key
        )
        return self._streamed(response)

    async def get_range(
        self, key: str, start: int, end: int | None = None
    ) -> StreamedObject:
        validate_object_key(key)
        if start < 0 or (end is not None and end < start):
            raise StorageRangeNotSatisfiableError("requested byte range not satisfiable")
        range_header = f"bytes={start}-" if end is None else f"bytes={start}-{end}"
        response = await self._call(
            self._client.get_object, Bucket=self._bucket, Key=key, Range=range_header
        )
        self._validate_range_response(response, start, end)
        return self._streamed(response)

    async def presigned_get_url(self, key: str, *, expires_s: int) -> str:
        validate_object_key(key)
        clamped = max(
            _PRESIGNED_MIN_EXPIRES_S, min(_PRESIGNED_MAX_EXPIRES_S, int(expires_s))
        )
        url = await self._call(
            self._client.generate_presigned_url,
            "get_object",
            Params={"Bucket": self._bucket, "Key": key},
            ExpiresIn=clamped,
        )
        if not isinstance(url, str) or not url:
            raise StorageError("object storage operation failed")
        return url

    def _validate_range_response(
        self, response: Any, start: int, end: int | None
    ) -> None:
        """Require the provider's range shape to match the request exactly.

        The endpoint is unverified: a provider that ignores ``Range``
        answers a 200 full body with no ``ContentRange``, and trusting its
        ``ContentLength`` would corrupt the caller's 206. Absence of the
        header is therefore unsupported; a malformed or mismatched header
        (wrong start, wrong clamped end, unknown total, or a length that
        disagrees with the header) is a storage failure. The body is
        closed on every rejection so no connection leaks.
        """

        if not isinstance(response, dict):
            raise StorageError("object storage operation failed")
        body = response.get("Body")

        def reject(error: StorageError) -> None:
            self._close_body(body)
            raise error

        content_range = response.get("ContentRange")
        if content_range is None:
            reject(
                StorageUnsupportedError(
                    "object storage operation is not supported by this backend"
                )
            )
        match = (
            _CONTENT_RANGE_RE.match(content_range.strip())
            if isinstance(content_range, str)
            else None
        )
        if match is None or match.group(3) == "*":
            reject(StorageError("object storage operation failed"))
        assert match is not None  # narrowed by the reject above
        range_start = int(match.group(1))
        range_end = int(match.group(2))
        total = int(match.group(3))
        expected_end = total - 1 if end is None else min(end, total - 1)
        size = response.get("ContentLength")
        if (
            range_start != start
            or range_end != expected_end
            or (isinstance(size, int) and size != range_end - range_start + 1)
        ):
            reject(StorageError("object storage operation failed"))

    @staticmethod
    def _close_body(body: Any) -> None:
        close = getattr(body, "close", None)
        if callable(close):
            with suppress(Exception):
                close()

    def _streamed(self, response: Any) -> StreamedObject:
        if not isinstance(response, dict):
            raise StorageError("object storage operation failed")
        body = response.get("Body")
        if body is None:
            raise StorageError("object storage operation failed")
        size = response.get("ContentLength")
        content_range = response.get("ContentRange")
        total: int | None = None
        if isinstance(content_range, str) and "/" in content_range:
            tail = content_range.rsplit("/", 1)[-1].strip()
            if tail.isdigit():
                total = int(tail)
        return StreamedObject(
            stream=cast(BinaryIO, body),
            size_bytes=size if isinstance(size, int) else None,
            content_range=str(content_range) if content_range is not None else None,
            total_size=total if total is not None else (size if isinstance(size, int) else None),
        )

    # -------------------------------------------------------------- writes

    async def put_stream(
        self, key: str, stream: BinaryIO, *, size_hint: int | None = None
    ) -> PutResult:
        validate_object_key(key)
        return await self._put_routed(key, stream, size_hint, conditional=False)

    async def put_conditional(
        self, key: str, stream: BinaryIO, *, size_hint: int | None = None
    ) -> PutResult:
        validate_object_key(key)
        if not self.capabilities.conditional_put:
            raise StorageUnsupportedError(
                "object storage operation is not supported by this backend"
            )
        return await self._put_routed(key, stream, size_hint, conditional=True)

    async def _put_routed(
        self,
        key: str,
        stream: BinaryIO,
        size_hint: int | None,
        *,
        conditional: bool,
    ) -> PutResult:
        """Size-route one write; ``conditional`` threads ``IfNoneMatch="*"``
        onto the single PUT and the multipart Complete alike."""

        known = size_hint
        if known is None:
            known = await anyio.to_thread.run_sync(partial(stream_remaining, stream))
        if known is not None:
            if known < self._multipart_threshold:
                return await self._put_single(key, stream, conditional=conditional)
            return await self._put_multipart(key, stream, conditional=conditional)
        return await self._put_unknown_size(key, stream, conditional=conditional)

    @staticmethod
    def _conditional_kwargs(conditional: bool) -> dict[str, str]:
        return {"IfNoneMatch": "*"} if conditional else {}

    async def _spool(self, stream: BinaryIO) -> tuple[bytes, str, int]:
        """Read a single-part body (below the multipart threshold) hashing it."""

        digest = hashlib.sha256()
        chunks: list[bytes] = []
        size = 0
        while True:
            chunk = await anyio.to_thread.run_sync(
                partial(read_up_to, stream, CHUNK_SIZE)
            )
            if not chunk:
                break
            digest.update(chunk)
            chunks.append(chunk)
            size += len(chunk)
        return b"".join(chunks), digest.hexdigest(), size

    async def _put_single(
        self, key: str, stream: BinaryIO, *, conditional: bool = False
    ) -> PutResult:
        data, sha256, size = await self._spool(stream)
        await self._call(
            self._client.put_object,
            Bucket=self._bucket,
            Key=key,
            Body=data,
            **self._conditional_kwargs(conditional),
        )
        await self._verify_head(key, size)
        return PutResult(key=key, sha256=sha256, size_bytes=size)

    async def _verify_head(self, key: str, expected_size: int) -> None:
        head = await self.head(key)
        if head is None or head.size_bytes != expected_size:
            raise StorageError("object storage operation failed")

    async def _put_unknown_size(
        self, key: str, stream: BinaryIO, *, conditional: bool = False
    ) -> PutResult:
        """Buffer up to the threshold to decide single vs multipart."""

        digest = hashlib.sha256()
        buffered: list[bytes] = []
        total = 0
        while total <= self._multipart_threshold:
            chunk = await anyio.to_thread.run_sync(
                partial(read_up_to, stream, self._part_size)
            )
            if not chunk:
                data = b"".join(buffered)
                await self._call(
                    self._client.put_object,
                    Bucket=self._bucket,
                    Key=key,
                    Body=data,
                    **self._conditional_kwargs(conditional),
                )
                await self._verify_head(key, total)
                return PutResult(key=key, sha256=digest.hexdigest(), size_bytes=total)
            digest.update(chunk)
            total += len(chunk)
            buffered.append(chunk)
        return await self._put_multipart(
            key,
            stream,
            initial_parts=buffered,
            initial_digest=digest,
            initial_size=total,
            conditional=conditional,
        )

    async def _put_multipart(
        self,
        key: str,
        stream: BinaryIO,
        *,
        initial_parts: Iterable[bytes] = (),
        initial_digest: Any = None,
        initial_size: int = 0,
        conditional: bool = False,
    ) -> PutResult:
        digest = initial_digest if initial_digest is not None else hashlib.sha256()
        size = initial_size
        parts: list[dict[str, Any]] = []
        upload_id: str | None = None
        try:
            created = await self._call(
                self._client.create_multipart_upload, Bucket=self._bucket, Key=key
            )
            upload_id = str(created.get("UploadId")) if isinstance(created, dict) else ""
            if not upload_id:
                raise StorageError("object storage operation failed")
            etags: dict[int, str] = {}
            part_number = 0
            for buffered in initial_parts:
                part_number += 1
                etags[part_number] = await self._upload_part(
                    key, upload_id, part_number, buffered
                )
            if self._upload_concurrency <= 1:
                while True:
                    part = await anyio.to_thread.run_sync(
                        partial(read_up_to, stream, self._part_size)
                    )
                    if not part:
                        break
                    digest.update(part)
                    size += len(part)
                    part_number += 1
                    etags[part_number] = await self._upload_part(
                        key, upload_id, part_number, part
                    )
            else:
                size += await self._upload_parts_concurrently(
                    key,
                    upload_id,
                    stream,
                    first_part_number=part_number,
                    digest=digest,
                    etags=etags,
                )
            parts = [
                {"PartNumber": number, "ETag": etags[number]}
                for number in sorted(etags)
            ]
            if not parts:
                # A misleading size hint over an empty stream: publish empty.
                await self._abort_quietly(key, upload_id)
                upload_id = None
                await self._call(
                    self._client.put_object,
                    Bucket=self._bucket,
                    Key=key,
                    Body=b"",
                    **self._conditional_kwargs(conditional),
                )
                await self._verify_head(key, 0)
                return PutResult(key=key, sha256=digest.hexdigest(), size_bytes=0)
            await self._call(
                self._client.complete_multipart_upload,
                Bucket=self._bucket,
                Key=key,
                UploadId=upload_id,
                MultipartUpload={"Parts": parts},
                **self._conditional_kwargs(conditional),
            )
            upload_id = None
        except BaseException:
            if upload_id is not None:
                await self._abort_quietly(key, upload_id)
            raise
        await self._verify_head(key, size)
        return PutResult(key=key, sha256=digest.hexdigest(), size_bytes=size)

    async def _upload_parts_concurrently(
        self,
        key: str,
        upload_id: str,
        stream: BinaryIO,
        *,
        first_part_number: int,
        digest: Any,
        etags: dict[int, str],
    ) -> int:
        """Feed parts from one reader to bounded-concurrency upload workers.

        A single reader owns the stream, the running SHA-256 and part
        numbering (sequential disk reads); workers only PUT parts they
        receive, so at most ``upload_concurrency`` parts upload at once plus
        a bounded queue of the same depth between reader and workers.
        Returns the byte count read from ``stream``. A single failure (or
        cancellation) cancels the group and is re-raised unwrapped, so the
        caller's shielded abort runs exactly as on the serial path.
        """

        send_stream, receive_stream = anyio.create_memory_object_stream[
            tuple[int, bytes]
        ](max_buffer_size=self._upload_concurrency)
        bytes_read = 0

        async def reader() -> None:
            nonlocal bytes_read
            part_number = first_part_number
            try:
                while True:
                    part = await anyio.to_thread.run_sync(
                        partial(read_up_to, stream, self._part_size)
                    )
                    if not part:
                        break
                    digest.update(part)
                    bytes_read += len(part)
                    part_number += 1
                    await send_stream.send((part_number, part))
            finally:
                with anyio.CancelScope(shield=True):
                    await send_stream.aclose()

        async def worker() -> None:
            while True:
                try:
                    part_number, part = await receive_stream.receive()
                except anyio.EndOfStream:
                    return
                etags[part_number] = await self._upload_part(
                    key, upload_id, part_number, part
                )

        try:
            async with anyio.create_task_group() as task_group:
                task_group.start_soon(reader)
                for _ in range(self._upload_concurrency):
                    task_group.start_soon(worker)
        except BaseExceptionGroup as group:
            errors = _flatten_errors(group)
            cancelled = anyio.get_cancelled_exc_class()
            real = [error for error in errors if not isinstance(error, cancelled)]
            if len(errors) == 1:
                raise errors[0] from None
            if len(real) == 1:
                raise real[0] from None
            raise
        return bytes_read

    async def _upload_part(
        self, key: str, upload_id: str, part_number: int, body: bytes
    ) -> str:
        response = await self._call(
            self._client.upload_part,
            Bucket=self._bucket,
            Key=key,
            UploadId=upload_id,
            PartNumber=part_number,
            Body=body,
        )
        etag = response.get("ETag") if isinstance(response, dict) else None
        if etag is None:
            raise StorageError("object storage operation failed")
        return str(etag)

    async def _abort_quietly(self, key: str, upload_id: str) -> None:
        with anyio.CancelScope(shield=True), suppress(Exception):
            await anyio.to_thread.run_sync(
                partial(
                    self._client.abort_multipart_upload,
                    Bucket=self._bucket,
                    Key=key,
                    UploadId=upload_id,
                )
            )

    # -------------------------------------------------------------- listing

    async def list_objects(
        self, prefix: str = "", *, delimiter: str | None = None
    ) -> AsyncIterator[ObjectEntry]:
        validate_object_key(prefix, allow_prefix=True)
        token: str | None = None
        while True:
            kwargs: dict[str, Any] = {"Bucket": self._bucket, "Prefix": prefix}
            if delimiter:
                kwargs["Delimiter"] = delimiter
            if token:
                kwargs["ContinuationToken"] = token
            page = await self._call(self._client.list_objects_v2, **kwargs)
            if not isinstance(page, dict):
                raise StorageError("object storage operation failed")
            entries: list[ObjectEntry] = []
            for item in page.get("Contents") or []:
                if not isinstance(item, dict) or item.get("Key") is None:
                    raise StorageError("object storage operation failed")
                size = item.get("Size")
                etag = item.get("ETag")
                entries.append(
                    ObjectEntry(
                        key=str(item["Key"]),
                        size_bytes=size if isinstance(size, int) else None,
                        last_modified=as_utc(item.get("LastModified")),
                        etag=str(etag) if etag is not None else None,
                    )
                )
            for item in page.get("CommonPrefixes") or []:
                if isinstance(item, dict) and item.get("Prefix") is not None:
                    entries.append(ObjectEntry(key=str(item["Prefix"]), is_prefix=True))
            for entry in sorted(entries, key=lambda candidate: candidate.key):
                yield entry
            if not page.get("IsTruncated"):
                return
            next_token = page.get("NextContinuationToken")
            if not next_token or str(next_token) == token:
                # A truncated page without a token can never be exhausted,
                # and a repeated token would loop forever: fail closed
                # instead of silently returning a partial list.
                raise StorageError("object storage operation failed")
            token = str(next_token)

    # --------------------------------------------------- multipart listing

    async def list_multipart_uploads(
        self, prefix: str = ""
    ) -> AsyncIterator[MultipartUploadEntry]:
        """Exhaust every ``ListMultipartUploads`` page under ``prefix``.

        A truncated page without markers can never be exhausted, so it
        raises instead of returning a partial list (the GC sweep aborts).
        """

        validate_object_key(prefix, allow_prefix=True)
        key_marker: str | None = None
        upload_marker: str | None = None
        while True:
            kwargs: dict[str, Any] = {"Bucket": self._bucket, "Prefix": prefix}
            if key_marker:
                kwargs["KeyMarker"] = key_marker
            if upload_marker:
                kwargs["UploadIdMarker"] = upload_marker
            page = await self._call(self._client.list_multipart_uploads, **kwargs)
            if not isinstance(page, dict):
                raise StorageError("object storage operation failed")
            entries: list[MultipartUploadEntry] = []
            for item in page.get("Uploads") or []:
                if not isinstance(item, dict) or item.get("Key") is None \
                        or item.get("UploadId") is None:
                    raise StorageError("object storage operation failed")
                entries.append(
                    MultipartUploadEntry(
                        key=str(item["Key"]),
                        upload_id=str(item["UploadId"]),
                        initiated=as_utc(item.get("Initiated")),
                    )
                )
            for entry in sorted(entries, key=lambda candidate: (candidate.key, candidate.upload_id)):
                yield entry
            if not page.get("IsTruncated"):
                return
            next_key = page.get("NextKeyMarker")
            next_upload = page.get("NextUploadIdMarker")
            if not next_key and not next_upload:
                raise StorageError("object storage operation failed")
            new_key_marker = str(next_key) if next_key else key_marker
            new_upload_marker = str(next_upload) if next_upload else upload_marker
            if new_key_marker == key_marker and new_upload_marker == upload_marker:
                # Unchanged markers would re-list the same page forever.
                raise StorageError("object storage operation failed")
            key_marker = new_key_marker
            upload_marker = new_upload_marker

    async def abort_multipart_upload(self, key: str, upload_id: str) -> None:
        validate_object_key(key)
        try:
            await self._call(
                self._client.abort_multipart_upload,
                Bucket=self._bucket,
                Key=key,
                UploadId=upload_id,
            )
        except StorageNotFoundError:
            # An already-aborted/unknown upload is the desired end state
            # (``NoSuchUpload`` maps to the not-found domain error).
            return

    # -------------------------------------------------------------- delete

    async def delete(self, key: str) -> None:
        validate_object_key(key)
        try:
            await self._call(
                self._client.delete_object, Bucket=self._bucket, Key=key
            )
        except StorageNotFoundError:
            # Unverified providers may error on a missing key DELETE; the
            # protocol is idempotent either way.
            return

    async def copy(self, source_key: str, destination_key: str) -> ObjectHead:
        validate_object_key(source_key)
        validate_object_key(destination_key)
        source = await self.head(source_key)
        if source is None:
            raise StorageNotFoundError("object was not found in object storage")
        if source_key != destination_key:
            await self._call(
                self._client.copy_object,
                Bucket=self._bucket,
                Key=destination_key,
                CopySource={"Bucket": self._bucket, "Key": source_key},
            )
        destination = await self.head(destination_key)
        if destination is None or destination.size_bytes != source.size_bytes:
            raise StorageError("object storage operation failed")
        return destination


__all__ = [
    "DEFAULT_MULTIPART_THRESHOLD",
    "DEFAULT_PART_SIZE",
    "S3ObjectStore",
]
