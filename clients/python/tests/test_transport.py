"""Transport hardening, URL normalization and timeout bounds."""

from __future__ import annotations

import dataclasses
import inspect
from typing import Any

import httpx
import pytest
from fakes import make_request

import dossier_client.transport as transport_module
from dossier_client.errors import ConfigurationError
from dossier_client.testing import FakeTransport, RecordedTransport, make_response
from dossier_client.transport import (
    DEFAULT_TIMEOUT,
    MAX_TIMEOUT_SECONDS,
    HttpxAsyncTransport,
    HttpxSyncTransport,
    PreparedRequest,
    RawResponse,
    Timeout,
    normalize_base_url,
)


class _StubResponse:
    def __init__(
        self,
        status_code: int = 200,
        headers: dict[str, str] | None = None,
        content: bytes = b"",
    ) -> None:
        self.status_code = status_code
        self.headers = httpx.Headers(headers or {})
        self.content = content
        self.closed = False

    def iter_bytes(self):
        if self.content:
            yield self.content

    async def aiter_bytes(self):
        if self.content:
            yield self.content

    def close(self) -> None:
        self.closed = True

    async def aclose(self) -> None:
        self.closed = True


class _StubCookies:
    def __init__(self) -> None:
        self.cleared = 0

    def clear(self) -> None:
        self.cleared += 1


class _StubSyncClient:
    last_kwargs: dict[str, Any] = {}
    instances: list[_StubSyncClient] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.sent: list[tuple[httpx.Request, dict[str, Any]]] = []
        self.closed = False
        self.response = _StubResponse(200, {"x-request-id": "req-77"}, b'{"ok": true}')
        self.cookies = _StubCookies()
        _StubSyncClient.last_kwargs = kwargs
        _StubSyncClient.instances.append(self)

    def send(self, request: httpx.Request, **kwargs: Any) -> _StubResponse:
        self.sent.append((request, kwargs))
        return self.response

    def close(self) -> None:
        self.closed = True


class _StubAsyncClient:
    last_kwargs: dict[str, Any] = {}
    instances: list[_StubAsyncClient] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.sent: list[tuple[httpx.Request, dict[str, Any]]] = []
        self.closed = False
        self.response = _StubResponse(201, {"x-request-id": "req-88"}, b'{"id": 1}')
        self.cookies = _StubCookies()
        _StubAsyncClient.last_kwargs = kwargs
        _StubAsyncClient.instances.append(self)

    async def send(self, request: httpx.Request, **kwargs: Any) -> _StubResponse:
        self.sent.append((request, kwargs))
        return self.response

    async def aclose(self) -> None:
        self.closed = True


def test_httpx_sync_transport_is_pooled_and_hardened(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(transport_module.httpx, "Client", _StubSyncClient)
    transport = HttpxSyncTransport(
        max_connections=7, max_keepalive_connections=3, keepalive_expiry=12.5
    )

    kwargs = _StubSyncClient.last_kwargs
    assert kwargs["verify"] is True
    assert kwargs["follow_redirects"] is False
    assert kwargs["trust_env"] is False
    limits = kwargs["limits"]
    assert limits.max_connections == 7
    assert limits.max_keepalive_connections == 3
    assert limits.keepalive_expiry == 12.5

    request = make_request(headers={"accept": "application/json"}, timeout=Timeout(read=9))
    raw = transport.send(request)

    client = _StubSyncClient.instances[-1]
    sent_request, send_kwargs = client.sent[-1]
    assert sent_request.method == "GET"
    assert str(sent_request.url) == request.url
    assert sent_request.headers["accept"] == "application/json"
    assert sent_request.extensions["timeout"]["read"] == 9
    assert send_kwargs["follow_redirects"] is False
    assert send_kwargs["stream"] is True
    assert raw == RawResponse(
        status_code=200,
        headers={"x-request-id": "req-77"},
        content=b'{"ok": true}',
        request_id="req-77",
    )

    transport.close()
    assert client.closed is True


async def test_httpx_async_transport_is_pooled_and_hardened(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(transport_module.httpx, "AsyncClient", _StubAsyncClient)
    transport = HttpxAsyncTransport(max_connections=4, max_keepalive_connections=2)

    kwargs = _StubAsyncClient.last_kwargs
    assert kwargs["verify"] is True
    assert kwargs["follow_redirects"] is False
    assert kwargs["limits"].max_connections == 4

    request = make_request(method="POST", content=b"{}", timeout=Timeout(write=7))
    raw = await transport.send(request)

    client = _StubAsyncClient.instances[-1]
    sent_request, send_kwargs = client.sent[-1]
    assert sent_request.method == "POST"
    assert sent_request.content == b"{}"
    assert sent_request.extensions["timeout"]["write"] == 7
    assert send_kwargs["follow_redirects"] is False
    assert send_kwargs["stream"] is True
    assert raw.request_id == "req-88"

    await transport.aclose()
    assert client.closed is True


@pytest.mark.parametrize("transport_class", [HttpxSyncTransport, HttpxAsyncTransport])
def test_tls_verification_and_redirects_cannot_be_configured(transport_class: type) -> None:
    parameters = inspect.signature(transport_class.__init__).parameters
    assert "verify" not in parameters
    assert "follow_redirects" not in parameters


@pytest.mark.parametrize(
    ("url", "options", "expected"),
    [
        ("https://dossier.example.com", {}, "https://dossier.example.com/api/v1"),
        ("https://dossier.example.com/", {}, "https://dossier.example.com/api/v1"),
        ("https://dossier.example.com/api", {}, "https://dossier.example.com/api/v1"),
        ("https://dossier.example.com/api/", {}, "https://dossier.example.com/api/v1"),
        ("https://dossier.example.com/api/v1", {}, "https://dossier.example.com/api/v1"),
        ("https://dossier.example.com/api/v1/", {}, "https://dossier.example.com/api/v1"),
        ("https://dossier.example.com/dossier", {}, "https://dossier.example.com/dossier/api/v1"),
        (
            "https://dossier.example.com/dossier/api",
            {},
            "https://dossier.example.com/dossier/api/v1",
        ),
        (
            "https://dossier.example.com/dossier/api/v1",
            {},
            "https://dossier.example.com/dossier/api/v1",
        ),
        ("https://dossier.example.com:8443", {}, "https://dossier.example.com:8443/api/v1"),
        (
            "http://dossier.example.com",
            {"allow_insecure_http": True},
            "http://dossier.example.com/api/v1",
        ),
    ],
)
def test_normalize_base_url_accepts_and_normalizes(
    url: str, options: dict[str, Any], expected: str
) -> None:
    assert normalize_base_url(url, **options) == expected


@pytest.mark.parametrize(
    "url",
    [
        "",
        "   ",
        "dossier.example.com",
        "ftp://dossier.example.com",
        "http://dossier.example.com",
        "https://user:secret@dossier.example.com",
        "https://dossier.example.com?tenant=1",
        "https://dossier.example.com#fragment",
        "https://dossier.example.com/api/v2",
        "https://dossier.example.com/api/v10",
        "https://dossier.example.com/api/v1/shows",
        "https://dossier.example.com/api/v1/extra",
        "https://dossier.example.com/dossier/api/v1/shows",
        "https://dossier.example.com/dossier/api/v2",
        " https://dossier.example.com",
    ],
)
def test_normalize_base_url_rejects(url: str) -> None:
    with pytest.raises(ConfigurationError):
        normalize_base_url(url)


def test_normalize_base_url_keeps_https_by_default() -> None:
    assert normalize_base_url("https://dossier.example.com").startswith("https://")


def test_timeout_defaults_and_mapping() -> None:
    assert Timeout() == Timeout(connect=5, read=30, write=10, pool=5)
    assert DEFAULT_TIMEOUT == Timeout()
    assert Timeout(read=9).as_httpx() == httpx.Timeout(connect=5, read=9, write=10, pool=5)


def test_timeout_accepts_the_hard_ceiling() -> None:
    timeout = Timeout(connect=MAX_TIMEOUT_SECONDS, read=MAX_TIMEOUT_SECONDS)
    assert timeout.connect == MAX_TIMEOUT_SECONDS


@pytest.mark.parametrize(
    "values",
    [
        {"connect": 0},
        {"read": -1},
        {"write": float("inf")},
        {"pool": float("nan")},
        {"connect": MAX_TIMEOUT_SECONDS + 0.1},
        {"read": True},
        {"write": "5"},  # type: ignore[dict-item]
    ],
)
def test_timeout_rejects_out_of_bounds_values(values: dict[str, Any]) -> None:
    with pytest.raises(ConfigurationError):
        Timeout(**values)


@pytest.mark.parametrize(
    ("instance", "field", "value"),
    [
        (PreparedRequest("GET", "https://x/api/v1", {}, None, Timeout()), "method", "POST"),
        (RawResponse(200, {}, b"", None), "status_code", 500),
        (Timeout(), "read", 1),
    ],
)
def test_transport_types_are_frozen_and_slotted(
    instance: object, field: str, value: object
) -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(instance, field, value)
    assert not hasattr(instance, "__dict__")


def test_prepared_request_repr_hides_header_values_and_url_secrets() -> None:
    request = make_request(
        url="https://user:super-secret@dossier.example.com/api/v1/shows?token=fixture",
        headers={
            "Authorization": "Bearer fixture",
            "Accept": "application/json",
        },
    )
    text = repr(request)
    assert "fixture" not in text
    assert "super-secret" not in text
    assert "?<query omitted>" in text
    assert "Authorization" in text
    assert "Accept" in text


def test_fake_transport_records_requests_and_replays_scripted_outcomes() -> None:
    first = make_response(200, {"ok": True}, headers={"X-Request-ID": "req-1"})
    transport = FakeTransport([first, RuntimeError("boom")])

    request = make_request()
    assert transport.send(request) is first
    with pytest.raises(RuntimeError):
        transport.send(request)
    with pytest.raises(AssertionError):
        transport.send(request)
    assert transport.requests == [request, request, request]

    transport.close()
    assert transport.closed is True


def test_recorded_transport_wraps_an_inner_transport() -> None:
    inner = FakeTransport([make_response(204)])
    transport = RecordedTransport(inner)
    request = make_request(method="DELETE")

    response = transport.send(request)

    assert response.status_code == 204
    assert transport.requests == [request]
    assert transport.responses == [response]
    transport.close()
    assert inner.closed is True


def test_make_response_serializes_json_and_echoes_request_id() -> None:
    response = make_response(
        201, {"id": 3}, headers={"x-request-id": "req-5", "location": "/shows/3"}
    )

    assert response.status_code == 201
    assert response.content == b'{"id": 3}'
    assert response.request_id == "req-5"
    assert response.headers["location"] == "/shows/3"

    empty = make_response(204)
    assert empty.content == b""
    assert empty.request_id is None
