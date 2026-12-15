"""Pure-ASGI host/gating/correlation middleware (HTTP + WebSocket aware).

Three layers, outermost first (see ``app.main``):

- :class:`RequestIdMiddleware` - ``X-Request-ID`` correlation. Resolves a
  validated inbound id (or generates a UUID), binds it in
  ``app.core.logging.request_id_var`` for the request, and stamps it on
  every HTTP response start, so gate/error/health responses carry it too.
  WebSocket scopes get the contextvar/state binding only (there is no
  ``http.response.start`` to stamp); lifespan scopes pass through.

- :class:`TrustedHostMiddleware` - the post-setup DNS-rebinding defense.
  A ``Host`` outside ``settings.trusted_host_set`` (configured hosts plus
  loopback and the in-process test names, always) is rejected: HTTP gets
  the house error envelope with 400, a WebSocket is closed with policy
  code 1008 before accept.
- :class:`SetupGateMiddleware` - first-run gating. While live setup is
  incomplete, only ``/health`` (liveness must never flap), ``/readyz``,
  ``/setup/*`` and the SPA serving paths (``/``, ``/ui``...) pass; every
  other HTTP route answers 503 ``setup_required`` in the house envelope
  and a WebSocket pre-setup is closed before accept with code 1013
  (try again later: setup is pending, the socket may reconnect). Once
  setup completes, ``/setup/*`` answers 404 (lockout; re-setup is a
  host-side operation with no endpoint).

The host/gate pair read ``setup_complete`` live from disk per request (``Settings``
property), so completing the wizard in this process opens the gate
without a restart. A malformed persisted file fails closed as 503.
Error bodies are fixed strings - secret-free by construction.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from typing import Any

from app.config import settings
from app.core.logging import install_json_logging, request_id_var
from app.services.setup import parse_host_header

logger = logging.getLogger("dossier.api")

_ALLOWLIST_EXACT = frozenset({"/health", "/readyz"})

#: Inbound ``X-Request-ID`` acceptance bound. The gateway echoes any
#: non-blank inbound id; DT3 deliberately tightens that: only ids of at
#: most 128 chars matching ``[A-Za-z0-9][A-Za-z0-9\-._]*`` are echoed
#: (UUIDs, ULIDs, hex and hyphenated correlation ids all qualify).
#: Anything else — oversized, embedded spaces, control characters,
#: non-ASCII, leading punctuation — is never reflected; a generated
#: UUID replaces it. Surrounding whitespace is stripped first (the
#: gateway's ``strip()``), so quoted padding does not invalidate an id.
MAX_REQUEST_ID_LENGTH = 128
_REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-._]{0,127}")

#: Body sent when a downstream exception escapes before any response
#: started; the house ``InternalError`` envelope from ``app.api.errors``.
_UNHANDLED_EXCEPTION_BODY = b'{"code": "InternalError", "detail": "internal server error"}'


def _resolve_request_id(raw: str | None) -> str:
    """Echo ``raw`` when it is a valid inbound id, else generate a UUID.

    Generation mirrors the gateway's request-id precedent:
    ``str(uuid.uuid4())`` (canonical hyphenated form).
    """

    candidate = (raw or "").strip()
    if (
        candidate
        and len(candidate) <= MAX_REQUEST_ID_LENGTH
        and _REQUEST_ID_PATTERN.fullmatch(candidate)
    ):
        return candidate
    return str(uuid.uuid4())


def _request_id_from_scope(scope: dict[str, Any]) -> str | None:
    """First ``X-Request-ID`` header value (latin-1 decoded), if present."""

    for name, value in scope.get("headers") or []:
        if bytes(name).lower() == b"x-request-id":
            return bytes(value).decode("latin-1")
    return None


def _is_setup_path(path: str) -> bool:
    return path == "/setup" or path.startswith("/setup/")


def _is_ui_path(path: str) -> bool:
    return path in {"/", "/ui", "/ui/"} or path.startswith("/ui/")


async def _send_http_json(send: Any, status: int, body: dict[str, Any]) -> None:
    payload = json.dumps(body).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                [b"content-type", b"application/json"],
                [b"content-length", str(len(payload)).encode("ascii")],
            ],
        }
    )
    await send({"type": "http.response.body", "body": payload})


def _host_from_scope(scope: dict[str, Any]) -> str:
    for name, value in scope.get("headers") or []:
        if name == b"host":
            return value.decode("latin-1", "replace")
    return ""


def _setup_complete_live() -> bool | None:
    """True/False from disk, or None when the persisted file is malformed."""

    try:
        return bool(settings.setup_complete)
    except ValueError:
        return None


class TrustedHostMiddleware:
    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") in {"http", "websocket"}:
            host = parse_host_header(_host_from_scope(scope))
            # A missing Host is rejected fail-closed like any untrusted
            # one: real HTTP/1.1 (and the in-process test transports)
            # always carry a trusted Host, so nothing legitimate changes.
            if not host or host not in settings.trusted_host_set:
                if scope["type"] == "websocket":
                    await send({"type": "websocket.close", "code": 1008})
                else:
                    await _send_http_json(
                        send,
                        400,
                        {"code": "InvalidHost", "detail": "untrusted host header"},
                    )
                return
        await self.app(scope, receive, send)


class SetupGateMiddleware:
    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        scope_type = scope.get("type")
        if scope_type not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return

        path = str(scope.get("path") or "/")

        # Liveness and the setup-status surfaces pass before any disk read,
        # so they stay truthful even when the persisted file is unreadable.
        if path in _ALLOWLIST_EXACT or _is_ui_path(path):
            await self.app(scope, receive, send)
            return

        complete = _setup_complete_live()
        if complete is None:
            if scope_type == "websocket":
                await send({"type": "websocket.close", "code": 1013})
            else:
                await _send_http_json(
                    send,
                    503,
                    {
                        "code": "setup_required",
                        "detail": "setup configuration is unavailable",
                    },
                )
            return

        if _is_setup_path(path):
            if complete:
                if scope_type == "websocket":
                    await send({"type": "websocket.close", "code": 1008})
                else:
                    await _send_http_json(send, 404, {"code": "HTTPError", "detail": "Not Found"})
                return
            await self.app(scope, receive, send)
            return

        if not complete:
            if scope_type == "websocket":
                await send({"type": "websocket.close", "code": 1013})
            else:
                await _send_http_json(
                    send,
                    503,
                    {
                        "code": "setup_required",
                        "detail": "initial setup is required before the API is available",
                    },
                )
            return

        await self.app(scope, receive, send)


class RequestIdMiddleware:
    """Echo-or-generate ``X-Request-ID`` on every HTTP response.

    Pure ASGI (not ``BaseHTTPMiddleware``) so the contextvar is visible to
    the whole downstream handling and responses are not buffered, mirroring
    the gateway trace middleware. Registered last in ``app.main`` so it
    stays outermost: responses produced by the trusted-host/setup gates,
    the security-headers middleware, error handlers and the health
    endpoints all carry the header. The header is stamped by rewriting
    ``http.response.start`` (any downstream ``x-request-id`` is replaced,
    never duplicated); body/streaming messages pass through untouched.

    An unhandled exception downstream has no response yet: a plain 500 in
    the house envelope is sent here (Starlette's outer
    ``ServerErrorMiddleware`` sees the response has started and does not
    send a second one) and the exception still propagates. Cancellation
    is never synthesized into a response. The contextvar is reset in
    ``finally`` either way, so ids never leak across requests.

    WebSocket scopes bind the contextvar/state but stamp no header (no
    ``http.response.start`` exists to stamp, and no 500 is synthesized);
    lifespan and other scopes pass through untouched.
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        scope_type = scope.get("type")
        if scope_type not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return

        request_id = _resolve_request_id(_request_id_from_scope(scope))
        state = scope.get("state")
        if not isinstance(state, dict):
            state = {}
            scope["state"] = state
        state["request_id"] = request_id

        # Installs the RequestIdFilter and (re)routes every managed
        # handler through the JSON formatter (DT8), picking up handlers
        # configured after app import.
        install_json_logging()
        token = request_id_var.set(request_id)
        response_started = False

        async def send_with_request_id(message: Any) -> None:
            nonlocal response_started
            if scope_type == "http" and message.get("type") == "http.response.start":
                response_started = True
                headers = [
                    (name, value)
                    for name, value in message.get("headers") or []
                    if bytes(name).lower() != b"x-request-id"
                ]
                headers.append((b"x-request-id", request_id.encode("latin-1")))
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        except asyncio.CancelledError:
            raise
        except Exception:
            if scope_type == "http" and not response_started:
                logger.exception(
                    "unhandled exception during request handling method=%s path=%s",
                    scope.get("method", ""),
                    scope.get("path", ""),
                )
                await send_with_request_id(
                    {
                        "type": "http.response.start",
                        "status": 500,
                        "headers": [
                            (b"content-type", b"application/json"),
                            (
                                b"content-length",
                                str(len(_UNHANDLED_EXCEPTION_BODY)).encode("ascii"),
                            ),
                        ],
                    }
                )
                await send_with_request_id(
                    {"type": "http.response.body", "body": _UNHANDLED_EXCEPTION_BODY}
                )
            raise
        finally:
            request_id_var.reset(token)


__all__ = ["RequestIdMiddleware", "SetupGateMiddleware", "TrustedHostMiddleware"]
