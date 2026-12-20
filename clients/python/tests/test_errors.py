"""The RFC 9457 envelope parser and the canonical status mapping."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from dossier_client.errors import (
    AuthenticationError,
    ConflictError,
    DossierClientError,
    NotFoundError,
    PayloadTooLargeError,
    PermissionDeniedError,
    PreconditionRequiredError,
    RangeNotSatisfiableError,
    RateLimitedError,
    ServerError,
    UnsupportedMediaTypeError,
    ValidationFailedError,
    _retry_after,
    error_from_response,
)


def problem(**overrides: object) -> bytes:
    payload = {
        "type": "about:blank",
        "title": "Bad Request",
        "status": 400,
        "detail": "the request was rejected",
        "code": "RequestError",
        "request_id": "req-123",
        "errors": [{"field": "title", "code": "missing", "detail": "Field required"}],
    }
    payload.update(overrides)
    return json.dumps(payload).encode("utf-8")


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (400, ValidationFailedError),
        (401, AuthenticationError),
        (403, PermissionDeniedError),
        (404, NotFoundError),
        (409, ConflictError),
        (413, PayloadTooLargeError),
        (415, UnsupportedMediaTypeError),
        (416, RangeNotSatisfiableError),
        (422, ValidationFailedError),
        (428, PreconditionRequiredError),
        (429, RateLimitedError),
        (500, ServerError),
        (503, ServerError),
        (418, DossierClientError),
    ],
)
def test_status_mapping(status: int, expected: type[DossierClientError]) -> None:
    error = error_from_response(status=status, content=problem(status=status))
    assert type(error) is expected
    assert error.status == status


def test_envelope_members_are_preserved() -> None:
    error = error_from_response(
        status=422,
        content=problem(
            code="ValidationError",
            detail="2 fields failed",
            title="Unprocessable Entity",
            request_id="req-9",
            errors=[
                {"field": "name", "code": "missing", "detail": "Field required"},
                {"field": "name", "code": "string_type", "detail": "Input should be a string"},
                {"field": "limit", "code": "greater_than", "detail": "Input should be > 0"},
            ],
        ),
        request_id="header-id",
    )
    assert isinstance(error, ValidationFailedError)
    assert error.code == "ValidationError"
    assert error.message == "2 fields failed"
    assert error.detail == "2 fields failed"
    assert error.title == "Unprocessable Entity"
    assert error.request_id == "req-9"  # the envelope wins over the header
    assert [entry.field for entry in error.errors] == ["name", "name", "limit"]
    assert error.fields == {
        "name": ["Field required", "Input should be a string"],
        "limit": ["Input should be > 0"],
    }


def test_request_id_falls_back_to_the_transport_header() -> None:
    payload = json.loads(problem())
    payload.pop("request_id")
    error = error_from_response(
        status=404, content=json.dumps(payload).encode(), request_id="header-id"
    )
    assert error.request_id == "header-id"


@pytest.mark.parametrize(
    "content",
    [
        b"<html>bad gateway</html>",
        b"[1, 2, 3]",
        b'{"detail": "no code here"}',
        b"",
    ],
)
def test_malformed_bodies_still_map_by_status(content: bytes) -> None:
    error = error_from_response(status=503, content=content)
    assert isinstance(error, ServerError)
    assert error.message == "HTTP 503"
    assert error.code == "server_error"


@pytest.mark.parametrize("status", [429, 502, 503, 504])
def test_transient_statuses_are_retryable(status: int) -> None:
    error = error_from_response(status=status, content=problem(status=status))
    assert error.retryable is True


@pytest.mark.parametrize("status", [400, 401, 403, 404, 409, 422, 428, 500])
def test_deterministic_statuses_are_not_retryable(status: int) -> None:
    error = error_from_response(status=status, content=problem(status=status))
    assert error.retryable is False


@pytest.mark.parametrize("value", ["12", "0", "1.5"])
def test_retry_after_is_parsed(value: str) -> None:
    error = error_from_response(
        status=429, content=problem(status=429), headers={"Retry-After": value}
    )
    assert isinstance(error, RateLimitedError)
    assert error.retry_after == float(value)


def test_retry_after_accepts_an_http_date() -> None:
    now = datetime(2015, 10, 21, 7, 27, 30, tzinfo=UTC)
    seconds = _retry_after(
        {"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"},
        now=now,
    )
    assert seconds == 30.0


def test_retry_after_ignores_a_past_http_date() -> None:
    now = datetime(2015, 10, 21, 7, 29, 0, tzinfo=UTC)
    assert _retry_after({"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"}, now=now) is None


@pytest.mark.parametrize("value", ["soon", "-1", "nan", "inf"])
def test_invalid_retry_after_is_ignored(value: str) -> None:
    error = error_from_response(
        status=429, content=problem(status=429), headers={"retry-after": value}
    )
    assert isinstance(error, RateLimitedError)
    assert error.retry_after is None


def test_malformed_errors_entries_are_skipped_not_fatal() -> None:
    error = error_from_response(
        status=422,
        content=problem(
            errors=[
                "nope",
                {"field": ""},
                {"field": "a"},
                {"field": "b", "code": "custom", "detail": "ok"},
                {"field": "c", "code": 1, "detail": "ok"},
            ]
        ),
    )
    assert [(entry.field, entry.code, entry.detail) for entry in error.errors] == [
        ("b", "custom", "ok")
    ]


def test_str_names_code_status_and_request_id_but_never_a_token() -> None:
    error = error_from_response(
        status=401,
        content=problem(status=401, code="unauthorized", detail="invalid token dos_SECRETVALUE123"),
        request_id="req-1",
    )
    text = str(error)
    assert "unauthorized" in text
    assert "HTTP 401" in text
    assert "req-1" in text
