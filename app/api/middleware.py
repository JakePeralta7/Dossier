"""Pure-ASGI host/gating/correlation/auth middleware (HTTP + WebSocket aware).

Four layers, outermost first (see ``app.main``):

- :class:`RequestIdMiddleware` - ``X-Request-ID`` correlation. Resolves a
  validated inbound id (or generates a UUID), binds it in
  ``app.core.logging.request_id_var`` for the request, and stamps it on
  every HTTP response start, so gate/error/health responses carry it too.
  WebSocket scopes get the contextvar/state binding only (there is no
  ``http.response.start`` to stamp); lifespan scopes pass through.

- :class:`TrustedHostMiddleware` - the post-setup DNS-rebinding defense.
  A ``Host`` outside the request's effective trusted-host set (configured
  hosts plus loopback and the in-process test names, always) is rejected:
  HTTP gets the house error envelope with 400, a WebSocket is closed with
  policy code 1008 before accept.
- :class:`SetupGateMiddleware` - first-run gating. While live setup is
  incomplete, only ``/health`` (liveness must never flap), ``/readyz``,
  ``/setup/*`` and the SPA serving paths (``/``, ``/ui``...) pass; every
  other HTTP route answers 503 ``setup_required`` in the house envelope
  and a WebSocket pre-setup is closed before accept with code 1013
  (try again later: setup is pending, the socket may reconnect). Once
  setup completes, ``/setup/*`` answers 404 (lockout; re-setup is a
  host-side operation with no endpoint).

- :class:`AuthGateMiddleware` - optional OIDC auth gate. Disabled auth
  bypasses everything (zero behavior change). Enabled+misconfigured answers
  503 ``auth_misconfigured`` on protected API/WS paths. Enabled+configured
  allows public health/auth/setup/static paths, resolves the session cookie
  once for protected /api/* and /ws/* paths, enforces the session-bound
  CSRF header on mutating protected API requests, and fails closed with
  401 ``auth_required``, 403 ``csrf_invalid`` or 503 ``auth_unavailable``
  (WS closes with 1008 before accept). Public session probing resolves the
  session on its public path so one lookup serves the request.

Before gating API/WS requests the middleware refreshes the persisted
PostgreSQL settings snapshot (setup marker, S3, OIDC config and encrypted
secrets) through the request unit of work, so completing setup or changing
OIDC settings opens/locks the gates without a restart. The applied revision is
published as one immutable ``RuntimeSettings`` view in the request scope
state (and on ``app.state``), so handlers read a consistent snapshot instead
of re-reading the mutable singleton. An unreadable store
or undecryptable OIDC secret fails closed as 503 instead of falling open or
silently disabling auth. ``/health`` is the one exemption: it is a pure
liveness probe and never waits on the settings store (only its Host is
validated from the in-memory snapshot), so container healthchecks cannot
flap or restart-loop during a database outage. Error bodies are fixed
strings - secret-free by construction.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import re
import uuid
from typing import Any

from app.api.deps import get_uow
from app.api.errors import PROBLEM_MEDIA_TYPE, problem_payload
from app.config import settings
from app.core.auth import CSRF_HEADER, SESSION_COOKIE, constant_time_equals
from app.core.auth_tokens import (
    bearer_token,
    is_bearer_scheme,
    is_csrf_never_exempt_path,
    is_token_forbidden_path,
    scope_allows,
)
from app.core.logging import install_json_logging, request_id_var
from app.core.settings_errors import SettingsValidationError
from app.core.settings_runtime import (
    PersistedSnapshot,
    RuntimeSettings,
    bootstrap_identity,
    bootstrap_settings,
    cached_snapshot_for,
    current_runtime_settings,
    explicit_runtime_values,
)
from app.services.auth import AuthService, ResolvedSession
from app.services.auth_tokens import AuthTokenService, ResolvedApiToken
from app.services.settings_store import SettingsStoreService
from app.services.setup import parse_host_header
from app.services.uow import open_uow

logger = logging.getLogger("dossier.api")

_ALLOWLIST_EXACT = frozenset({"/health", "/readyz"})

#: Public auth-surface paths (plus ``/api/setup/*``); the session probe is
#: public but still resolves the session cookie so the response can report it.
_AUTH_PUBLIC_PATHS = frozenset(
    {
        "/health",
        "/readyz",
        "/api/auth/session",
        "/api/auth/oidc/login",
        "/api/auth/oidc/callback",
    }
)
_MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})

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


def _is_api_path(path: str) -> bool:
    return path == "/api" or path.startswith("/api/")


def _is_ws_path(path: str) -> bool:
    return path == "/ws" or path.startswith("/ws/")


def _is_public_api_path(path: str) -> bool:
    return path in _AUTH_PUBLIC_PATHS or path == "/api/setup" or path.startswith("/api/setup/")


def _cookie_from_scope(scope: dict[str, Any], name: str) -> str | None:
    for header_name, header_value in scope.get("headers") or []:
        if bytes(header_name).lower() != b"cookie":
            continue
        decoded = bytes(header_value).decode("latin-1")
        for part in decoded.split(";"):
            key, separator, value = part.strip().partition("=")
            if separator and key.strip() == name:
                return value.strip()
    return None


def _header_from_scope(scope: dict[str, Any], name: str) -> str | None:
    wanted = name.lower().encode("latin-1")
    for header_name, header_value in scope.get("headers") or []:
        if bytes(header_name).lower() == wanted:
            return bytes(header_value).decode("latin-1")
    return None


def _no_store(send: Any) -> Any:
    """Wrap *send* so every response start carries ``Cache-Control: no-store``."""

    async def wrapped(message: dict[str, Any]) -> None:
        if message.get("type") == "http.response.start":
            headers = [
                (name, value)
                for name, value in message.get("headers") or []
                if bytes(name).lower() != b"cache-control"
            ]
            headers.append((b"cache-control", b"no-store"))
            message = {**message, "headers": headers}
        await send(message)

    return wrapped


def _scope_state(scope: dict[str, Any]) -> dict[str, Any]:
    state = scope.get("state")
    if not isinstance(state, dict):
        state = {}
        scope["state"] = state
    return state


async def _resolve_session(scope: dict[str, Any], raw_token: str | None) -> ResolvedSession | None:
    """One session lookup, reusing a test dependency override when present."""

    return await _run_with_uow(scope, lambda uow: AuthService(uow).resolve_session(raw_token))


async def _resolve_api_token(
    scope: dict[str, Any], raw_token: str | None
) -> ResolvedApiToken | None:
    """One Bearer-token lookup through the same UoW seam as sessions."""

    return await _run_with_uow(scope, lambda uow: AuthTokenService(uow).resolve(raw_token))


async def _send_http_json(
    send: Any, status: int, body: dict[str, Any], *, path: str | None = None
) -> None:
    """Send one canonical error envelope (the middleware never routes).

    ``body`` carries the ``{code, detail}`` pair at the call sites; the
    canonical problem members and the request id are added here so every
    gate response has one shape.
    """

    payload = json.dumps(
        problem_payload(
            status=status,
            code=str(body.get("code") or "HTTPError"),
            detail=str(body.get("detail") or ""),
            instance=path,
        )
    ).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                [b"content-type", PROBLEM_MEDIA_TYPE.encode("ascii")],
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


async def _run_with_uow(scope: dict[str, Any], callback: Any) -> Any:
    """Run an async callback with the request UoW override or a fresh UoW."""

    app = scope.get("app")
    overrides = getattr(app, "dependency_overrides", None)
    override = overrides.get(get_uow) if isinstance(overrides, dict) else None
    if override is None:
        async with open_uow() as uow:
            return await callback(uow)
    produced = override()
    if inspect.isasyncgen(produced):
        generator: Any = produced
        uow = await anext(generator)
        try:
            return await callback(uow)
        finally:
            await generator.aclose()
    if inspect.isawaitable(produced):
        uow = await produced
        return await callback(uow)
    return await callback(produced)


def publish_runtime_settings(scope: dict[str, Any], snapshot: PersistedSnapshot) -> RuntimeSettings:
    """Expose one versioned settings snapshot to this request and its app.

    The request-scoped copy lives in the ASGI scope state (read through
    :func:`app.api.deps.get_runtime_settings`); the app-scoped copy lives on
    ``app.state`` so two app instances in one process never cross-publish.
    Bootstrap settings are built once per app and reused.
    """

    app = scope.get("app")
    app_state = getattr(app, "state", None)
    identity = bootstrap_identity(settings)
    cached = getattr(app_state, "bootstrap_settings", None)
    if cached is None or cached[0] != identity:
        cached = (identity, bootstrap_settings(settings))
        if app_state is not None:
            app_state.bootstrap_settings = cached
    bootstrap = cached[1]
    runtime = RuntimeSettings(
        bootstrap=bootstrap,
        snapshot=snapshot,
        explicit=explicit_runtime_values(settings),
    )
    state = _scope_state(scope)
    state["settings_runtime"] = runtime
    state["settings_revision"] = runtime.revision
    if app_state is not None:
        app_state.settings_runtime = runtime
    return runtime


async def _refresh_live_settings(scope: dict[str, Any]) -> RuntimeSettings | None:
    """Refresh the PostgreSQL settings snapshot; None means unavailable.

    Returns the request-scoped :class:`RuntimeSettings` published from the
    applied revision so gate decisions read the same versioned view handlers
    do instead of re-reading the mutable process singleton.
    """

    state = _scope_state(scope)
    if state.get("settings_refreshed"):
        runtime = state.get("settings_runtime")
        return runtime if isinstance(runtime, RuntimeSettings) else None
    try:
        snapshot = await _run_with_uow(
            scope,
            lambda uow: SettingsStoreService(uow).refresh_live(ensure_legacy=True),
        )
    except Exception as exc:  # noqa: BLE001 - fail closed, log type only
        logger.warning("settings store refresh failed (%s)", type(exc).__name__)
        return None
    if not isinstance(snapshot, PersistedSnapshot):
        snapshot = cached_snapshot_for(settings) or PersistedSnapshot()
    runtime = publish_runtime_settings(scope, snapshot)
    state["settings_refreshed"] = True
    return runtime


async def _setup_complete_live(scope: dict[str, Any]) -> bool | None:
    """True/False from the versioned PostgreSQL snapshot, or None when unavailable."""

    runtime = await _refresh_live_settings(scope)
    if runtime is None:
        return None
    return runtime.setup_complete


class TrustedHostMiddleware:
    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") in {"http", "websocket"}:
            path = str(scope.get("path") or "/")
            # ``/health`` is pure liveness: it must always answer, even when
            # the PostgreSQL settings store is unavailable, so the persisted
            # snapshot refresh and its fail-closed response are skipped for
            # exactly that path. Host validation below stays: it reads only
            # the in-memory snapshot and never the store.
            #
            # Every other path refreshes first: the host allowlist is
            # persisted configuration, so a stored host is trusted on the
            # first request and removed hosts stop being trusted across
            # replicas. Store failure fails closed rather than falling back
            # to defaults. /health reads the in-memory runtime view instead
            # (bootstrap layer + last applied snapshot), never the store.
            if path == "/health":
                runtime = current_runtime_settings()
            else:
                refreshed = await _refresh_live_settings(scope)
                if refreshed is None:
                    if scope["type"] == "websocket":
                        await send({"type": "websocket.close", "code": 1013})
                    else:
                        await _send_http_json(
                            send,
                            503,
                            {
                                "code": "setup_required",
                                "detail": "setup configuration is unavailable",
                            },
                            path=path,
                        )
                    return
                runtime = refreshed
            try:
                trusted_hosts = runtime.effective().trusted_host_set
            except SettingsValidationError:
                if path != "/health":
                    if scope["type"] == "websocket":
                        await send({"type": "websocket.close", "code": 1013})
                    else:
                        await _send_http_json(
                            send,
                            503,
                            {
                                "code": "setup_required",
                                "detail": "setup configuration is unavailable",
                            },
                            path=path,
                        )
                    return
                # Liveness must keep answering: the bootstrap layer still
                # carries the loopback defaults when the overlay is invalid.
                trusted_hosts = bootstrap_settings(settings).trusted_host_set
            host = parse_host_header(_host_from_scope(scope))
            # A missing Host is rejected fail-closed like any untrusted
            # one: real HTTP/1.1 (and the in-process test transports)
            # always carry a trusted Host, so nothing legitimate changes.
            if not host or host not in trusted_hosts:
                if scope["type"] == "websocket":
                    await send({"type": "websocket.close", "code": 1008})
                else:
                    await _send_http_json(
                        send,
                        400,
                        {"code": "InvalidHost", "detail": "untrusted host header"},
                        path=path,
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

        # Liveness and the setup-status surfaces pass before any settings
        # read, so they stay truthful even when the PostgreSQL settings store
        # is unreadable. (/health's store exemption lives in the outermost
        # TrustedHostMiddleware, which for that path only validates Host from
        # the in-memory snapshot; /readyz still reports store outages itself.)
        if path in _ALLOWLIST_EXACT or _is_ui_path(path):
            await self.app(scope, receive, send)
            return

        complete = await _setup_complete_live(scope)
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
                    path=path,
                )
            return

        if _is_setup_path(path):
            if complete:
                if scope_type == "websocket":
                    await send({"type": "websocket.close", "code": 1008})
                else:
                    await _send_http_json(
                        send,
                        404,
                        {"code": "HTTPError", "detail": "Not Found"},
                        path=path,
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
                    path=path,
                )
            return

        await self.app(scope, receive, send)


class AuthGateMiddleware:
    """Optional session/CSRF gate for protected API and WebSocket paths.

    Disabled auth is a complete pass-through. Public paths are
    ``/health``, ``/readyz``, the auth session/login/callback probes,
    ``/api/setup/*`` and every non-API HTTP path (SPA, assets, setup wizard).
    Protected API/WS paths require a valid session cookie; mutating protected
    API requests additionally require the session-bound ``X-CSRF-Token``.
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        scope_type = scope.get("type")
        if scope_type not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return
        path = str(scope.get("path") or "/")
        is_http = scope_type == "http"
        if is_http:
            if not _is_api_path(path):
                await self.app(scope, receive, send)
                return
            public = _is_public_api_path(path)
        else:
            if not _is_ws_path(path):
                await self.app(scope, receive, send)
                return
            public = False

        # Persisted OIDC configuration is refreshed before the gate decides;
        # unreadable store state fails closed instead of falling open/disabled.
        runtime = await _refresh_live_settings(scope)
        if runtime is None:
            if is_http:
                await _send_http_json(
                    send,
                    503,
                    {
                        "code": "auth_unavailable",
                        "detail": "authentication service is unavailable",
                    },
                    path=path,
                )
            else:
                await send({"type": "websocket.close", "code": 1008})
            return
        try:
            config = runtime.effective()
        except SettingsValidationError:
            config = None
        if config is None:
            if is_http:
                await _send_http_json(
                    send,
                    503,
                    {
                        "code": "auth_unavailable",
                        "detail": "authentication service is unavailable",
                    },
                    path=path,
                )
            else:
                await send({"type": "websocket.close", "code": 1008})
            return

        # Disabled auth is a complete bypass: zero behavior/header changes.
        if not config.auth_enabled:
            await self.app(scope, receive, send)
            return

        if config.auth_misconfigured:
            if public:
                await self.app(scope, receive, send)
                return
            if is_http:
                await _send_http_json(
                    send,
                    503,
                    {
                        "code": "auth_misconfigured",
                        "detail": "OIDC authentication is misconfigured",
                    },
                    path=path,
                )
            else:
                await send({"type": "websocket.close", "code": 1008})
            return

        if runtime.secret_error("oidc_client_secret") is not None:
            if public:
                await self.app(scope, receive, send)
                return
            if is_http:
                await _send_http_json(
                    send,
                    503,
                    {
                        "code": "auth_unavailable",
                        "detail": "authentication service is unavailable",
                    },
                    path=path,
                )
            else:
                await send({"type": "websocket.close", "code": 1008})
            return

        is_session_probe = is_http and path == "/api/auth/session"

        # Bearer tokens are HTTP-only and take precedence over the session
        # cookie: an Authorization: Bearer header is never resolved as a
        # cookie, and an invalid/expired/revoked token never falls back to one.
        # WebSocket handshakes stay cookie-only in v1 (no ticket flow).
        authorization = _header_from_scope(scope, "Authorization") if is_http else None
        if is_bearer_scheme(authorization):
            try:
                token = await _resolve_api_token(scope, bearer_token(authorization))
            except Exception as exc:  # noqa: BLE001 - fail closed, log type only
                logger.warning("auth token lookup failed (%s)", type(exc).__name__)
                await _send_http_json(
                    send,
                    503,
                    {
                        "code": "auth_unavailable",
                        "detail": "authentication service is unavailable",
                    },
                    path=path,
                )
                return
            state = _scope_state(scope)
            state["auth_token"] = token
            state["auth_session"] = None
            # Unknown, expired and revoked tokens are one uniform 401.
            if token is None:
                await _send_http_json(
                    send,
                    401,
                    {"code": "auth_required", "detail": "authentication required"},
                    path=path,
                )
                return
            # Authenticated API-token responses are never cacheable.
            send = _no_store(send)
            # Settings (OIDC/issuer), setup, token management and the
            # OIDC/login/logout lifecycle are never token-callable.
            if is_token_forbidden_path(path):
                await _send_http_json(
                    send,
                    403,
                    {
                        "code": "scope_forbidden",
                        "detail": "API tokens cannot call this endpoint",
                    },
                    path=path,
                )
                return
            method = str(scope.get("method") or "")
            if not scope_allows(token.scopes, method):
                await _send_http_json(
                    send,
                    403,
                    {
                        "code": "insufficient_scope",
                        "detail": "this token's scopes do not allow this request",
                    },
                    path=path,
                )
                return
            # CSRF is waived only now - after the token validated in the
            # database - and never on login/logout/OIDC/setup paths (which the
            # forbidden check above already refuses).
            if method.upper() in _MUTATING_METHODS and is_csrf_never_exempt_path(path):
                await _send_http_json(
                    send,
                    403,
                    {
                        "code": "csrf_invalid",
                        "detail": "CSRF token missing or invalid",
                    },
                    path=path,
                )
                return
            await self.app(scope, receive, send)
            return

        if is_http and public and not is_session_probe:
            await self.app(scope, receive, send)
            return

        raw_token = _cookie_from_scope(scope, SESSION_COOKIE)
        try:
            resolved = await _resolve_session(scope, raw_token)
        except Exception as exc:  # noqa: BLE001 - fail closed, log type only
            logger.warning("auth session lookup failed (%s)", type(exc).__name__)
            if is_http:
                await _send_http_json(
                    send,
                    503,
                    {
                        "code": "auth_unavailable",
                        "detail": "authentication service is unavailable",
                    },
                    path=path,
                )
            else:
                await send({"type": "websocket.close", "code": 1008})
            return

        state = _scope_state(scope)
        state["auth_session"] = resolved
        state["auth_token"] = None
        if is_session_probe:
            await self.app(scope, receive, send)
            return
        if resolved is None:
            if is_http:
                await _send_http_json(
                    send,
                    401,
                    {"code": "auth_required", "detail": "authentication required"},
                    path=path,
                )
            else:
                await send({"type": "websocket.close", "code": 1008})
            return

        if is_http and str(scope.get("method") or "").upper() in _MUTATING_METHODS:
            header = _header_from_scope(scope, CSRF_HEADER)
            if not constant_time_equals(header, resolved.csrf_token):
                await _send_http_json(
                    send,
                    403,
                    {
                        "code": "csrf_invalid",
                        "detail": "CSRF token missing or invalid",
                    },
                    path=path,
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
                body = json.dumps(
                    problem_payload(
                        status=500,
                        code="InternalError",
                        detail="internal server error",
                        instance=str(scope.get("path") or "/"),
                    )
                ).encode("utf-8")
                await send_with_request_id(
                    {
                        "type": "http.response.start",
                        "status": 500,
                        "headers": [
                            (b"content-type", PROBLEM_MEDIA_TYPE.encode("ascii")),
                            (b"content-length", str(len(body)).encode("ascii")),
                        ],
                    }
                )
                await send_with_request_id({"type": "http.response.body", "body": body})
            raise
        finally:
            request_id_var.reset(token)


__all__ = [
    "AuthGateMiddleware",
    "RequestIdMiddleware",
    "SetupGateMiddleware",
    "TrustedHostMiddleware",
    "publish_runtime_settings",
]
