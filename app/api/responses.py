"""Shared file responses for byte-range endpoints.

Both the episode playback routes and the show-resource file/thumbnail routes
stream a file a service resolved: a request never names a path. ``FileResponse``
already handles ``Range``/``If-Range`` and HEAD; this module adds the API's JSON
error envelope for an unsatisfiable range, hides ``Range`` values Starlette
would answer with a bare 400, and centralises validator/cache headers for
revalidateable resources.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import suppress
from datetime import UTC, datetime
from email.utils import format_datetime, parsedate_to_datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

import anyio
from fastapi import Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from starlette.datastructures import MutableHeaders
from starlette.types import Message, Receive, Scope, Send

from app.api.errors import PROBLEM_MEDIA_TYPE, problem_payload
from app.core.exceptions import (
    StorageError,
    StorageRangeNotSatisfiableError,
)

if TYPE_CHECKING:
    from app.storage.base import ObjectStore

# Starlette's FileResponse owns the real range parsing (clamping, 206/416) but
# answers a syntactically broken header with a bare-text 400, while HTTP allows
# ignoring it. Multi-range headers are dropped too: FileResponse answers a
# multi-range whose parts are not all satisfiable with 416, and the contract
# accepts a plain 200 for multi-range playback.


class MediaFileResponse(FileResponse):
    """A ``FileResponse`` whose 416 keeps the API's JSON error envelope.

    Starlette answers an unsatisfiable ``Range`` with an empty text body. The
    error contract says every failure is :class:`ErrorOut`, so the ASGI
    messages are intercepted: a 416 start is held back and re-sent with the
    JSON payload, preserving its ``Content-Range`` header.
    """

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await super().__call__(scope, receive, send)
            return

        held: Message | None = None

        async def send_with_envelope(message: Message) -> None:
            nonlocal held
            if message["type"] == "http.response.start":
                if message["status"] == 416:
                    held = message
                    return
                await send(message)
                return
            if held is None:
                await send(message)
                return
            headers = MutableHeaders(raw=list(held["headers"]))
            body = json.dumps(
                problem_payload(
                    status=416,
                    code="RangeNotSatisfiable",
                    detail="requested byte range not satisfiable",
                    instance=str(scope.get("path") or "/"),
                )
            ).encode()
            headers["content-type"] = PROBLEM_MEDIA_TYPE
            headers["content-length"] = str(len(body))
            await send({"type": "http.response.start", "status": 416, "headers": headers.raw})
            await send({"type": "http.response.body", "body": body, "more_body": False})
            held = None

        await super().__call__(scope, receive, send_with_envelope)


def file_response(
    path: Path,
    media_type: str,
    *,
    etag: str | None = None,
    cache_control: str | None = None,
) -> FileResponse:
    """An inline file response with optional validator and cache headers.

    The caller passes a path a service resolved; ``stat_result`` is supplied so
    Starlette never re-stats the blob and large files stream from disk.
    """

    headers = {"Content-Disposition": "inline"}
    if etag is not None:
        headers["ETag"] = etag
    if cache_control is not None:
        headers["Cache-Control"] = cache_control
    return MediaFileResponse(
        path,
        media_type=media_type,
        stat_result=path.stat(),
        headers=headers,
    )


_STREAM_CHUNK_BYTES = 1024 * 1024


async def store_file_response(
    request: Request,
    store: ObjectStore,
    key: str,
    *,
    media_type: str,
    size_bytes: int,
    etag: str | None = None,
    cache_control: str | None = None,
    last_modified: datetime | None = None,
    header_only: bool = False,
) -> Response:
    """Serve one stored object under the same contract as :func:`file_response`.

    The additive store-backed sibling of the local-file helper: the
    application ETag (never a provider ETag) drives 304s, malformed and
    multi-range headers are dropped to a plain 200, a single range answers
    206 with ``Content-Range``, and an unsatisfiable range synthesizes the
    JSON 416 envelope from the known size (the provider is never trusted
    to shape it). ``If-Range`` is honoured against the application
    validators: a non-matching value drops the range to a full 200.
    """

    if etag is not None and etag_matches(request.headers.get("if-none-match"), etag):
        return not_modified(etag, cache_control=cache_control)

    headers = _store_headers(etag, cache_control, last_modified)
    if header_only:
        drop_range(request)
        headers["Content-Length"] = str(size_bytes)
        return Response(status_code=200, headers=headers, media_type=media_type)
    drop_implausible_range(request)

    try:
        byte_range = _requested_range(request, size_bytes, etag, last_modified)
    except _UnsatisfiableRange:
        return _range_not_satisfiable(size_bytes, headers, instance=request.url.path)

    try:
        if byte_range is None:
            streamed = await store.get_stream(key)
            status = 200
        else:
            start, end = byte_range
            streamed = await store.get_range(key, start, end)
            status = 206
    except StorageRangeNotSatisfiableError:
        return _range_not_satisfiable(size_bytes, headers, instance=request.url.path)

    # Defense in depth behind the adapters' own validation: a store that
    # answers a range with the wrong slice (or a different total than the
    # HEAD the caller sized) must fail closed, never a corrupt 206 whose
    # Content-Range/Content-Length disagree with the bytes streamed.
    mismatch = streamed.total_size is not None and streamed.total_size != size_bytes
    if byte_range is not None:
        range_start, range_end = byte_range
        mismatch = mismatch or (
            streamed.size_bytes is not None and streamed.size_bytes != range_end - range_start + 1
        )
    if mismatch:
        with anyio.CancelScope(shield=True):
            await anyio.to_thread.run_sync(partial(_close_quietly, streamed.stream))
        raise StorageError("object storage operation failed")

    if byte_range is None:
        length = streamed.size_bytes if streamed.size_bytes is not None else size_bytes
    else:
        start, end = byte_range
        length = streamed.size_bytes if streamed.size_bytes is not None else end - start + 1
        headers["Content-Range"] = f"bytes {start}-{start + length - 1}/{size_bytes}"
    headers["Content-Length"] = str(length)
    return StreamingResponse(
        _stream_chunks(streamed.stream),
        status_code=status,
        headers=headers,
        media_type=media_type,
    )


def _store_headers(
    etag: str | None,
    cache_control: str | None,
    last_modified: datetime | None,
) -> dict[str, str]:
    headers = {
        "Content-Disposition": "inline",
        "Accept-Ranges": "bytes",
    }
    if etag is not None:
        headers["ETag"] = etag
    if cache_control is not None:
        headers["Cache-Control"] = cache_control
    if last_modified is not None:
        moment = (
            last_modified.astimezone(UTC)
            if last_modified.tzinfo is not None
            else last_modified.replace(tzinfo=UTC)
        )
        headers["Last-Modified"] = format_datetime(moment, usegmt=True)
    return headers


def _range_not_satisfiable(
    size_bytes: int, headers: dict[str, str], *, instance: str | None = None
) -> Response:
    body = json.dumps(
        problem_payload(
            status=416,
            code="RangeNotSatisfiable",
            detail="requested byte range not satisfiable",
            instance=instance,
        )
    ).encode()
    merged = {
        **headers,
        "Content-Range": f"bytes */{size_bytes}",
        "Content-Type": PROBLEM_MEDIA_TYPE,
        "Content-Length": str(len(body)),
    }
    return Response(content=body, status_code=416, headers=merged)


class _UnsatisfiableRange(Exception):
    """Internal control flow: the requested range lies outside the object."""


def _requested_range(
    request: Request,
    size_bytes: int,
    etag: str | None,
    last_modified: datetime | None,
) -> tuple[int, int] | None:
    """The clamped single range to serve, or None for the full object.

    Raises :class:`_UnsatisfiableRange` when the range starts at or beyond
    the object's size (synthesized into the JSON 416 by the caller).
    """

    # Read the scope directly: drop_implausible_range/drop_range mutate it,
    # while request.headers is a cached snapshot from before the drop.
    value = _scope_header(request, b"range")
    if value is None:
        return None
    if_range = _scope_header(request, b"if-range")
    if if_range is not None and not _if_range_matches(if_range, etag, last_modified):
        return None
    _, _, spec = value.partition("=")
    first, _, last = spec.strip().partition("-")
    first, last = first.strip(), last.strip()
    if not first:
        # Suffix range: the last N bytes (plausibility already ensured N > 0).
        if size_bytes == 0:
            raise _UnsatisfiableRange
        count = int(last)
        return (max(size_bytes - count, 0), size_bytes - 1)
    start = int(first)
    if size_bytes == 0 or start >= size_bytes:
        raise _UnsatisfiableRange
    end = size_bytes - 1 if not last else min(int(last), size_bytes - 1)
    return (start, end)


def _scope_header(request: Request, name: bytes) -> str | None:
    for header_name, header_value in request.scope.get("headers", []):
        if header_name.lower() == name:
            return header_value.decode("latin-1")
    return None


def _if_range_matches(value: str, etag: str | None, last_modified: datetime | None) -> bool:
    candidate = value.strip()
    if etag is not None and candidate == etag:
        return True
    if candidate.startswith('"') or candidate.startswith("W/"):
        return False  # an entity-tag form that did not match strongly
    if last_modified is None:
        return False
    try:
        parsed = parsedate_to_datetime(candidate)
    except TypeError, ValueError:
        return False
    if parsed is None:
        return False
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    moment = (
        last_modified.astimezone(UTC)
        if last_modified.tzinfo is not None
        else last_modified.replace(tzinfo=UTC)
    )
    return parsed == moment.replace(microsecond=0)


async def _stream_chunks(stream: BinaryIO) -> AsyncIterator[bytes]:
    try:
        while True:
            chunk = await anyio.to_thread.run_sync(partial(stream.read, _STREAM_CHUNK_BYTES))
            if not chunk:
                break
            yield chunk
    finally:
        with anyio.CancelScope(shield=True):
            await anyio.to_thread.run_sync(partial(_close_quietly, stream))


def _close_quietly(stream: BinaryIO) -> None:
    # A broken stream is already gone; closing must never mask the response.
    with suppress(Exception):
        stream.close()


def drop_range(request: Request) -> None:
    """Remove any ``Range`` header from the request.

    RFC 9110 defines range handling for GET only, so HEAD must ignore it;
    Starlette would otherwise parse it and could answer a HEAD with a 416 body.
    """

    request.scope["headers"] = [
        (name, header) for name, header in request.scope["headers"] if name.lower() != b"range"
    ]


def drop_implausible_range(request: Request) -> None:
    """Hide a malformed or multi-range ``Range`` header so FileResponse ignores it (200)."""

    value = request.headers.get("range")
    if value is None or _range_is_plausible(value):
        return
    drop_range(request)


def _range_is_plausible(value: str) -> bool:
    """Whether FileResponse parses this single-range header without a 400.

    Starlette rejects ``bytes=5-3`` and ``bytes=-0`` with a bare-text 400. Only
    the forms it parses meaningfully are kept: ``start-end`` with
    ``start <= end`` (``end`` may be empty) and ``-N`` with ``N > 0``.
    """

    unit, separator, spec = value.partition("=")
    if not separator or unit.strip().lower() != "bytes":
        return False
    spec = spec.strip()
    if not spec or "," in spec:
        return False
    first, dash, last = spec.partition("-")
    if not dash:
        return False
    first, last = first.strip(), last.strip()
    if first:
        if not _ascii_digits(first):
            return False
        if last:
            return _ascii_digits(last) and int(first) <= int(last)
        return True
    return _ascii_digits(last) and int(last) > 0


# Bound the digit count before int(): Python refuses int() on a string over
# ~4300 digits with a ValueError, so a crafted 5000-digit Range must be
# treated as implausible (dropped, 200 full body) instead of raising a 500.
# Eighteen digits mirrors the bound app.api.edits applies to revision numbers
# and still far exceeds any real byte offset.
_MAX_RANGE_DIGITS = 18


def _ascii_digits(value: str) -> bool:
    return value.isascii() and value.isdigit() and len(value) <= _MAX_RANGE_DIGITS


def etag_matches(header: str | None, etag: str) -> bool:
    """Whether an ``If-None-Match`` field matches one entity tag.

    ``If-None-Match`` uses the weak comparison function, so an optional ``W/``
    prefix is ignored on both sides; ``*`` matches any existing representation.
    """

    if not header:
        return False
    expected = etag[2:] if etag.startswith("W/") else etag
    for candidate in header.split(","):
        value = candidate.strip()
        if value == "*":
            return True
        if value.startswith("W/"):
            value = value[2:]
        if value == expected:
            return True
    return False


def not_modified(etag: str, *, cache_control: str | None = None) -> Response:
    """A bodyless 304 that repeats the validator and cache policy."""

    headers = {"ETag": etag}
    if cache_control is not None:
        headers["Cache-Control"] = cache_control
    return Response(status_code=304, headers=headers)


__all__ = [
    "MediaFileResponse",
    "drop_implausible_range",
    "drop_range",
    "etag_matches",
    "file_response",
    "not_modified",
    "store_file_response",
]
