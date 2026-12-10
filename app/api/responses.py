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
from pathlib import Path

from fastapi import Request
from fastapi.responses import FileResponse, Response
from starlette.datastructures import MutableHeaders
from starlette.types import Message, Receive, Scope, Send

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
                {
                    "code": "RangeNotSatisfiable",
                    "detail": "requested byte range not satisfiable",
                }
            ).encode()
            headers["content-type"] = "application/json"
            headers["content-length"] = str(len(body))
            await send(
                {"type": "http.response.start", "status": 416, "headers": headers.raw}
            )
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


def drop_range(request: Request) -> None:
    """Remove any ``Range`` header from the request.

    RFC 9110 defines range handling for GET only, so HEAD must ignore it;
    Starlette would otherwise parse it and could answer a HEAD with a 416 body.
    """

    request.scope["headers"] = [
        (name, header)
        for name, header in request.scope["headers"]
        if name.lower() != b"range"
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
]
