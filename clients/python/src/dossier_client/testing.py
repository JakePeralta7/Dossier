"""Test doubles for consumers of dossier-client.

No network, no sleeps: fake transports record every prepared request and
return scripted raw responses, so tests can assert exactly what the client
would have sent. The generic fakes come from ``quoin-client``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from json import dumps
from typing import Any

from quoin_client.testing import (
    AsyncFakeTransport,
    FakeTransport,
    RecordedTransport,
)

from .transport import RawResponse

__all__ = [
    "AsyncFakeTransport",
    "FakeTransport",
    "RecordedTransport",
    "make_problem",
    "make_response",
]


def make_response(
    status: int,
    json: Any = None,
    headers: Mapping[str, str] | None = None,
) -> RawResponse:
    """Build a :class:`RawResponse` with a JSON body and sensible headers.

    ``json`` is serialized as UTF-8; ``None`` produces an empty body. A
    ``x-request-id`` header is echoed into ``request_id`` like the real
    transports do.
    """
    response_headers: dict[str, str] = {"content-type": "application/json"}
    if headers:
        response_headers.update(headers)
    content = b"" if json is None else dumps(json).encode("utf-8")
    request_id = next(
        (value for key, value in response_headers.items() if key.lower() == "x-request-id"),
        None,
    )
    return RawResponse(
        status_code=status,
        headers=response_headers,
        content=content,
        request_id=request_id,
    )


def make_problem(
    status: int,
    *,
    code: str | None = None,
    detail: str | None = None,
    title: str | None = None,
    request_id: str | None = None,
    errors: Iterable[Mapping[str, str]] | None = None,
    headers: Mapping[str, str] | None = None,
) -> RawResponse:
    """Build an RFC 9457 ``ErrorOut`` response for tests.

    Defaults are derived from ``status`` so a test can express only what it
    cares about; the body always carries the canonical members.
    """
    payload: dict[str, Any] = {
        "type": "about:blank",
        "title": title if title is not None else f"HTTP {status}",
        "status": status,
        "detail": detail if detail is not None else f"HTTP {status}",
        "code": code if code is not None else f"error_{status}",
    }
    if request_id is not None:
        payload["request_id"] = request_id
    if errors is not None:
        payload["errors"] = [dict(entry) for entry in errors]
    response_headers = {"content-type": "application/problem+json"}
    if request_id is not None:
        response_headers["x-request-id"] = request_id
    if headers:
        response_headers.update(headers)
    return RawResponse(
        status_code=status,
        headers=response_headers,
        content=dumps(payload).encode("utf-8"),
        request_id=next(
            (value for key, value in response_headers.items() if key.lower() == "x-request-id"),
            None,
        ),
    )
