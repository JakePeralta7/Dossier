"""Pure-ASGI host/gating middleware (HTTP + WebSocket aware).

Two guards, outermost first (see ``app.main``):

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

Both read ``setup_complete`` live from disk per request (``Settings``
property), so completing the wizard in this process opens the gate
without a restart. A malformed persisted file fails closed as 503.
Error bodies are fixed strings - secret-free by construction.
"""

from __future__ import annotations

import json
from typing import Any

from app.config import settings
from app.services.setup import parse_host_header

_ALLOWLIST_EXACT = frozenset({"/health", "/readyz"})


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

    async def __call__(
        self, scope: dict[str, Any], receive: Any, send: Any
    ) -> None:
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

    async def __call__(
        self, scope: dict[str, Any], receive: Any, send: Any
    ) -> None:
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
                    await _send_http_json(
                        send, 404, {"code": "HTTPError", "detail": "Not Found"}
                    )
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


__all__ = ["SetupGateMiddleware", "TrustedHostMiddleware"]
