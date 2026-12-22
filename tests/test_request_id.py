"""X-Request-ID correlation: echo/generate, validation, log plumbing (DT3).

Integration tests run through the real middleware stack (``RequestIdMiddleware``
outermost, then the security-headers and trusted-host/setup-gate layers);
direct-ASGI tests cover the shapes an HTTP client cannot send (control
characters in a header value) and the websocket/lifespan scopes.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from httpx import AsyncClient
from sqlalchemy import text
from uvicorn.logging import AccessFormatter

from app.api import health as health_module
from app.api.middleware import RequestIdMiddleware, _resolve_request_id
from app.core.logging import (
    ACCESS_LOGGER,
    RequestIdFilter,
    get_current_request_id,
    install_request_id_filter,
    request_id_var,
)


def _assert_generated(value: str, *, never: str | None = None) -> None:
    # Canonical hyphenated UUID (the gateway request-id generation format).
    assert str(uuid.UUID(value)) == value
    if never is not None:
        assert value != never


# --------------------------------------------------------------- resolver


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("corr-123", "corr-123"),
        ("a", "a"),
        ("a" * 128, "a" * 128),
        ("a.b_c-d", "a.b_c-d"),
        ("  padded-valid  ", "padded-valid"),
        (str(uuid.uuid4()), None),  # placeholder replaced below
    ],
)
def test_resolver_echoes_valid_ids(raw: str, expected: str | None) -> None:
    if expected is None:
        expected = raw
    assert _resolve_request_id(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "a" * 129,
        "has space",
        "new\nline",
        "cr\rid",
        "tab\tid",
        "slash/id",
        "-leading-hyphen",
        ".leading-dot",
        "_leading-underscore",
        'quote"id',
        "semi;colon",
        "colon:id",
        "uml\u00e4ut",
        "del\x7fid",
    ],
)
def test_resolver_replaces_invalid_ids_with_generated(raw: str) -> None:
    resolved = _resolve_request_id(raw)
    _assert_generated(resolved, never=raw.strip())


def test_resolver_generates_fresh_ids() -> None:
    assert _resolve_request_id(None) != _resolve_request_id(None)


# --------------------------------------------------------------- integration


async def test_health_echoes_valid_id_and_generates_distinct_fresh_ids(
    client: AsyncClient,
) -> None:
    echoed = await client.get("/health", headers={"X-Request-ID": "corr-123"})

    assert echoed.status_code == 200
    assert echoed.headers["x-request-id"] == "corr-123"
    # DT2 contract: /health body is exactly {status: ok}, headers-only change.
    assert echoed.json() == {"status": "ok"}
    assert "cache-control" not in echoed.headers

    first = await client.get("/health")
    _assert_generated(first.headers["x-request-id"])
    second = await client.get("/health")
    assert second.headers["x-request-id"] != first.headers["x-request-id"]


# The resolver matrix above covers each invalid character class; this proves
# the middleware never reflects an unsafe header on a real response.
@pytest.mark.parametrize("sent", ["a" * 129, "bad id with spaces"])
async def test_invalid_ids_never_reflected_on_health(client: AsyncClient, sent: str) -> None:
    response = await client.get("/health", headers={"X-Request-ID": sent})

    reflected = response.headers["x-request-id"]
    _assert_generated(reflected, never=sent)
    assert sent.strip() not in reflected


# One table for the echo contract on every HTTP surface: the id is echoed
# verbatim, the body keeps its shape and the per-surface setup is explicit.
@pytest.mark.parametrize(
    (
        "path",
        "request_headers",
        "sent",
        "status",
        "body",
        "exact_body",
        "response_headers",
        "setup",
    ),
    [
        pytest.param(
            "/readyz",
            {},
            "corr-readyz",
            503,
            {
                "status": "degraded",
                "checks": {"setup": "ok", "s3": "not_configured"},
                "setup_complete": True,
                "s3_configured": False,
                "reason": "s3_not_configured",
            },
            True,
            {"cache-control": "no-store"},
            "readyz-s3-off",
            id="readyz-headers-only",
        ),
        pytest.param(
            "/api/shows",
            {},
            "corr-gated",
            503,
            {
                "code": "setup_required",
                "type": "about:blank",
                "title": "Service Unavailable",
                "status": 503,
                "instance": "/api/shows",
                "request_id": "corr-gated",
            },
            False,
            {},
            "pre-setup",
            id="pre-setup-gate",
        ),
        pytest.param(
            "/health",
            {"Host": "evil.example.com"},
            "corr-host",
            400,
            {
                "code": "InvalidHost",
                "title": "Bad Request",
                "status": 400,
                "request_id": "corr-host",
            },
            False,
            {},
            None,
            id="trusted-host-rejection",
        ),
        pytest.param(
            "/no-such-path",
            {},
            "corr-404",
            404,
            {
                "code": "HTTPError",
                "title": "Not Found",
                "status": 404,
                "instance": "/no-such-path",
                "request_id": "corr-404",
            },
            False,
            {},
            None,
            id="not-found",
        ),
    ],
)
async def test_request_id_echoed_on_http_surfaces(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
    uow,  # type: ignore[no-untyped-def]
    path: str,
    request_headers: dict[str, str],
    sent: str,
    status: int,
    body: dict[str, Any],
    exact_body: bool,
    response_headers: dict[str, str],
    setup: str | None,
) -> None:
    if setup == "pre-setup":
        # Setup incomplete in the test transaction: the gate answers before routing.
        await uow.session.execute(
            text("UPDATE settings_state SET setup_completed_at = NULL WHERE id = 1")
        )
        await uow.session.flush()
    elif setup == "readyz-s3-off":
        monkeypatch.setattr(
            health_module,
            "resolve_s3_config",
            lambda _settings: SimpleNamespace(configured=False),
        )

    response = await client.get(path, headers={**request_headers, "X-Request-ID": sent})

    assert response.status_code == status
    assert response.headers["x-request-id"] == sent
    if exact_body:
        assert response.json() == body
    else:
        payload = response.json()
        for key, expected in body.items():
            assert payload[key] == expected
    for key, expected in response_headers.items():
        assert response.headers[key] == expected


async def test_contextvar_reset_between_sequential_requests(
    client: AsyncClient,
) -> None:
    first = await client.get("/health", headers={"X-Request-ID": "corr-first"})
    assert first.headers["x-request-id"] == "corr-first"
    assert get_current_request_id() == ""

    second = await client.get("/health", headers={"X-Request-ID": "corr-second"})
    assert second.headers["x-request-id"] == "corr-second"
    assert get_current_request_id() == ""

    third = await client.get("/health")
    _assert_generated(third.headers["x-request-id"], never="corr-second")
    assert get_current_request_id() == ""


# --------------------------------------------------------------- direct ASGI


async def _receive_http() -> dict[str, Any]:
    return {"type": "http.request", "body": b""}


def _header_values(messages: list[dict[str, Any]], name: bytes) -> list[bytes]:
    return [value for key, value in messages[0]["headers"] if bytes(key).lower() == name]


async def _run_asgi(
    app_: Any,
    headers: list[tuple[bytes, bytes]],
    *,
    scope_type: str = "http",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    messages: list[dict[str, Any]] = []

    async def send(message: dict[str, Any]) -> None:
        messages.append(message)

    scope: dict[str, Any] = {
        "type": scope_type,
        "method": "GET",
        "path": "/",
        "headers": headers,
        "state": {},
    }
    await RequestIdMiddleware(app_)(scope, _receive_http, send)
    return scope, messages


async def test_direct_asgi_echo_state_and_reset() -> None:
    seen: dict[str, str] = {}

    async def downstream(scope: Any, receive: Any, send: Any) -> None:
        seen["state"] = scope["state"]["request_id"]
        seen["var"] = get_current_request_id()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    scope, messages = await _run_asgi(downstream, [(b"x-request-id", b"corr-direct")])

    assert seen == {"state": "corr-direct", "var": "corr-direct"}
    assert scope["state"]["request_id"] == "corr-direct"
    assert _header_values(messages, b"x-request-id") == [b"corr-direct"]
    assert get_current_request_id() == ""


async def test_direct_asgi_control_characters_never_reflected() -> None:
    async def downstream(scope: Any, receive: Any, send: Any) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})

    _scope, messages = await _run_asgi(
        downstream, [(b"x-request-id", b"bad\r\nInjected-Header: evil")]
    )

    values = _header_values(messages, b"x-request-id")
    assert len(values) == 1
    _assert_generated(values[0].decode("latin-1"))
    assert b"Injected" not in values[0]


async def test_direct_asgi_downstream_header_replaced_not_duplicated() -> None:
    async def downstream(scope: Any, receive: Any, send: Any) -> None:
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"x-request-id", b"downstream-id")],
            }
        )

    _scope, messages = await _run_asgi(downstream, [(b"x-request-id", b"corr-wins")])

    assert _header_values(messages, b"x-request-id") == [b"corr-wins"]


async def test_direct_asgi_unhandled_exception_500_carries_id_and_reraises() -> None:
    async def downstream(scope: Any, receive: Any, send: Any) -> None:
        raise RuntimeError("boom")

    messages: list[dict[str, Any]] = []

    async def send(message: dict[str, Any]) -> None:
        messages.append(message)

    scope: dict[str, Any] = {
        "type": "http",
        "method": "GET",
        "path": "/",
        "headers": [(b"x-request-id", b"corr-500")],
        "state": {},
    }
    with pytest.raises(RuntimeError, match="boom"):
        await RequestIdMiddleware(downstream)(scope, _receive_http, send)

    assert messages[0]["status"] == 500
    assert _header_values(messages, b"x-request-id") == [b"corr-500"]
    assert json.loads(messages[1]["body"]) == {
        "type": "about:blank",
        "title": "Internal Server Error",
        "status": 500,
        "detail": "internal server error",
        "code": "InternalError",
        "instance": "/",
        "request_id": "corr-500",
    }
    assert get_current_request_id() == ""


async def test_direct_asgi_websocket_binds_var_without_header_stamp() -> None:
    seen: dict[str, str] = {}

    async def downstream(scope: Any, receive: Any, send: Any) -> None:
        seen["var"] = get_current_request_id()
        seen["state"] = scope["state"]["request_id"]
        await send({"type": "websocket.accept"})

    scope, messages = await _run_asgi(
        downstream,
        [(b"x-request-id", b"corr-ws")],
        scope_type="websocket",
    )

    assert seen == {"var": "corr-ws", "state": "corr-ws"}
    assert scope["state"]["request_id"] == "corr-ws"
    assert messages == [{"type": "websocket.accept"}]
    assert get_current_request_id() == ""


async def test_direct_asgi_lifespan_passes_through_untouched() -> None:
    seen: dict[str, str] = {}

    async def downstream(scope: Any, receive: Any, send: Any) -> None:
        seen["var"] = get_current_request_id()

    scope, _messages = await _run_asgi(downstream, [], scope_type="lifespan")

    assert seen["var"] == ""
    assert scope["state"] == {}


# --------------------------------------------------------------- logging


def test_filter_stamps_inside_request_and_empty_outside() -> None:
    def make_record() -> logging.LogRecord:
        return logging.LogRecord(
            name="dossier.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="hello",
            args=(),
            exc_info=None,
        )

    token = request_id_var.set("corr-unit")
    try:
        inside = make_record()
        assert RequestIdFilter().filter(inside) is True
    finally:
        request_id_var.reset(token)
    outside = make_record()
    assert RequestIdFilter().filter(outside) is True

    assert inside.request_id == "corr-unit"  # type: ignore[attr-defined]
    assert outside.request_id == ""  # type: ignore[attr-defined]


class _CaptureHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


async def test_concurrent_requests_do_not_cross_stamp_log_records() -> None:
    handler = _CaptureHandler()
    handler.addFilter(RequestIdFilter())
    logger = logging.getLogger("dossier.test.concurrent")
    previous_handlers = logger.handlers
    previous_propagate = logger.propagate
    logger.handlers = [handler]
    logger.propagate = False
    logger.setLevel(logging.DEBUG)
    arrived = 0
    both_inside = asyncio.Event()

    def make_app(label: str) -> Any:
        async def downstream(scope: Any, receive: Any, send: Any) -> None:
            nonlocal arrived
            arrived += 1
            if arrived == 2:
                both_inside.set()
            await both_inside.wait()
            logger.info(label)
            await send({"type": "http.response.start", "status": 200, "headers": []})

        return downstream

    try:
        await asyncio.gather(
            _run_asgi(make_app("one"), [(b"x-request-id", b"corr-one")]),
            _run_asgi(make_app("two"), [(b"x-request-id", b"corr-two")]),
        )
    finally:
        logger.handlers = previous_handlers
        logger.propagate = previous_propagate

    by_message = {
        record.getMessage(): record.request_id  # type: ignore[attr-defined]
        for record in handler.records
    }
    assert by_message == {"one": "corr-one", "two": "corr-two"}


async def test_log_record_during_real_request_carries_request_id(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Handler capture on the health logger (the repo's access-log test
    # pattern): a failing readiness leg logs a warning while handling
    # /readyz, inside the request that carries corr-log.
    async def boom() -> health_module.DependencyState:
        raise RuntimeError("leg exploded")

    async def ok() -> health_module.DependencyState:
        return "ok"

    monkeypatch.setattr(
        health_module,
        "resolve_s3_config",
        lambda _settings: SimpleNamespace(configured=True),
    )
    monkeypatch.setattr(health_module, "_check_database", boom)
    monkeypatch.setattr(health_module, "_check_valkey", ok)

    handler = _CaptureHandler()
    handler.addFilter(RequestIdFilter())
    logger = logging.getLogger("dossier.health")
    previous_level = logger.level
    previous_disabled = logger.disabled
    logger.addHandler(handler)
    logger.setLevel(logging.WARNING)
    # Uvicorn logging config (applied before app import in some runs) can
    # leave app loggers disabled; re-enable for the capture, then restore.
    logger.disabled = False
    try:
        response = await client.get("/readyz", headers={"X-Request-ID": "corr-log"})
        logger.warning("outside-request")
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)
        logger.disabled = previous_disabled

    assert response.status_code == 503
    assert response.headers["x-request-id"] == "corr-log"
    by_message = {
        record.getMessage(): record.request_id  # type: ignore[attr-defined]
        for record in handler.records
    }
    assert by_message["readiness leg failed"] == "corr-log"
    assert by_message["outside-request"] == ""


def test_access_log_line_includes_request_id() -> None:
    # A stock uvicorn access handler: install patches its formatter to
    # append request_id, and the logger-level filter stamps the record.
    install_request_id_filter()
    logger = logging.getLogger(ACCESS_LOGGER)
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(
        AccessFormatter(
            fmt='%(levelprefix)s %(client_addr)s - "%(request_line)s" %(status_code)s',
            use_colors=False,
        )
    )
    previous_level = logger.level
    previous_disabled = logger.disabled
    previous_propagate = logger.propagate
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.disabled = False
    logger.propagate = False
    token = request_id_var.set("corr-access")
    try:
        install_request_id_filter()
        logger.info(
            '%s - "%s %s HTTP/%s" %d',
            "127.0.0.1:1234",
            "GET",
            "/health",
            "1.1",
            200,
        )
    finally:
        request_id_var.reset(token)
        logger.removeHandler(handler)
        logger.setLevel(previous_level)
        logger.disabled = previous_disabled
        logger.propagate = previous_propagate

    rendered = stream.getvalue()
    assert '"GET /health HTTP/1.1"' in rendered
    assert "200 OK" in rendered
    assert "request_id=corr-access" in rendered


def test_install_request_id_filter_is_idempotent() -> None:
    install_request_id_filter()
    install_request_id_filter()
    logger = logging.getLogger(ACCESS_LOGGER)
    filters = [item for item in logger.filters if isinstance(item, RequestIdFilter)]
    assert len(filters) == 1
    root = logging.getLogger()
    root_filters = [item for item in root.filters if isinstance(item, RequestIdFilter)]
    assert len(root_filters) == 1
