"""OIDC login/callback, session probe and logout routes.

Thin transport layer over :mod:`app.core.oidc` and
:class:`app.services.auth.AuthService`. The route owns cookie flags,
the redirect and the house error envelope; the service owns user/session
persistence. Provider tokens, authorization codes, PKCE verifiers and
client secrets are never logged.
"""

from __future__ import annotations

import logging
import secrets
import time
from typing import Any
from urllib.parse import urlsplit

from fastapi import APIRouter, Request, Response
from fastapi.responses import RedirectResponse

from app.api.deps import UoWDep, get_runtime_settings
from app.api.errors import problem_response
from app.api.schemas.auth import AuthSessionOut, AuthUserOut
from app.api.schemas.errors import errors
from app.config import Settings
from app.core import oidc
from app.core.auth import (
    SESSION_COOKIE,
    SESSION_MAX_SECONDS,
    clear_cookie_args,
    constant_time_equals,
    cookie_args,
    cookie_secure_for,
)
from app.core.exceptions import DomainError
from app.core.settings_errors import SettingsValidationError
from app.core.settings_runtime import RuntimeSettings
from app.services.auth import AuthService, ResolvedSession
from app.services.auth_tokens import ResolvedApiToken

logger = logging.getLogger("dossier.auth")

router = APIRouter(tags=["auth"])


class AuthRouteError(DomainError):
    """Coded auth failure mapped to the house error envelope."""

    def __init__(self, code: str, detail: str, status_code: int) -> None:
        super().__init__(detail)
        self.code = code
        self.status_code = status_code


def _runtime(request: Request) -> RuntimeSettings:
    """The request-scoped settings view published by the middleware."""

    return get_runtime_settings(request)


def _effective(request: Request) -> Settings:
    """One validated effective Settings for this request's snapshot."""

    try:
        return _runtime(request).effective()
    except SettingsValidationError:
        raise AuthRouteError(
            "auth_unavailable", "authentication service is unavailable", 503
        ) from None


def _secret_unavailable(request: Request) -> bool:
    return _runtime(request).secret_error("oidc_client_secret") is not None


def _secure(request: Request) -> bool:
    try:
        cookie_secure = _effective(request).cookie_secure
    except AuthRouteError:
        cookie_secure = False
    return cookie_secure_for(cookie_secure, request.url.scheme)


def _require_enabled(request: Request) -> Settings:
    config = _effective(request)
    if not config.auth_enabled:
        raise AuthRouteError("oidc_not_configured", "OIDC authentication is not enabled", 404)
    if config.auth_misconfigured:
        raise AuthRouteError("auth_misconfigured", "OIDC authentication is misconfigured", 503)
    if _secret_unavailable(request):
        raise AuthRouteError("auth_unavailable", "authentication service is unavailable", 503)
    return config


def _validated_next(raw: str | None) -> str:
    """Only an absolute local path survives; anything suspicious becomes '/'."""

    if not isinstance(raw, str) or not raw:
        return "/"
    if not raw.startswith("/") or raw.startswith("//") or "\\" in raw:
        return "/"
    if any(ord(char) < 0x20 or ord(char) == 0x7F for char in raw):
        return "/"
    parts = urlsplit(raw)
    if parts.scheme or parts.netloc:
        return "/"
    path = parts.path or "/"
    if path == "/login" or path.startswith("/login/"):
        return "/"
    if path.startswith("/api/auth/oidc"):
        return "/"
    target = path
    if parts.query:
        target += f"?{parts.query}"
    if parts.fragment:
        target += f"#{parts.fragment}"
    return target


def _set_state_cookie(response: Response, request: Request, value: str) -> None:
    response.set_cookie(
        oidc.OIDC_STATE_COOKIE,
        value,
        **cookie_args(max_age=oidc.STATE_MAX_AGE_SECONDS, secure=_secure(request)),
    )


def _clear_state_cookie(response: Response, request: Request) -> None:
    response.set_cookie(
        oidc.OIDC_STATE_COOKIE,
        "",
        **clear_cookie_args(secure=_secure(request)),
    )


def _set_session_cookie(response: Response, request: Request, value: str) -> None:
    response.set_cookie(
        SESSION_COOKIE,
        value,
        **cookie_args(max_age=SESSION_MAX_SECONDS, secure=_secure(request)),
    )


def _clear_session_cookie(response: Response, request: Request) -> None:
    response.set_cookie(
        SESSION_COOKIE,
        "",
        **clear_cookie_args(secure=_secure(request)),
    )


def _state_key(request: Request) -> bytes:
    try:
        return oidc.state_cookie_key(_runtime(request).bootstrap.config_dir)
    except oidc.OidcStateKeyError as exc:
        logger.warning("OIDC state key unavailable (%s)", type(exc).__name__)
        raise AuthRouteError(
            "auth_unavailable", "authentication service is unavailable", 503
        ) from exc


def _invalid_state() -> AuthRouteError:
    return AuthRouteError("oidc_invalid_state", "invalid OIDC callback state", 400)


@router.get("/api/auth/session", response_model=AuthSessionOut, responses=errors(503))
async def auth_session(request: Request) -> AuthSessionOut:
    """Public auth probe; a resolved session or API token exposes the user.

    Sessions also expose their CSRF token; API tokens never carry one.
    """

    try:
        config = _runtime(request).effective()
    except SettingsValidationError:
        return AuthSessionOut(auth_enabled=True, authenticated=False)
    if not config.auth_enabled:
        return AuthSessionOut(auth_enabled=False, authenticated=False)
    if config.auth_misconfigured or _secret_unavailable(request):
        return AuthSessionOut(auth_enabled=True, authenticated=False)
    token: ResolvedApiToken | None = getattr(request.state, "auth_token", None)
    if token is not None:
        user = token.user
        return AuthSessionOut(
            auth_enabled=True,
            authenticated=True,
            user=AuthUserOut(
                email=user.email,
                name=user.name,
                preferred_username=user.preferred_username,
            ),
            csrf_token=None,
        )
    resolved: ResolvedSession | None = getattr(request.state, "auth_session", None)
    if resolved is None:
        return AuthSessionOut(auth_enabled=True, authenticated=False)
    user = resolved.user
    return AuthSessionOut(
        auth_enabled=True,
        authenticated=True,
        user=AuthUserOut(
            email=user.email,
            name=user.name,
            preferred_username=user.preferred_username,
        ),
        csrf_token=resolved.csrf_token,
    )


@router.get(
    "/api/auth/oidc/login",
    status_code=302,
    response_class=RedirectResponse,
    responses={**errors(404, 422, 502, 503)},
)
async def oidc_login(request: Request, next: str | None = None) -> Response:
    """Start authorization-code + PKCE; state cookie binds the callback."""

    config = _require_enabled(request)
    target = _validated_next(next)
    try:
        doc = await oidc.fetch_discovery(config.oidc_issuer_url)
    except oidc.OidcDiscoveryError as exc:
        logger.warning("OIDC discovery failed during login (%s)", type(exc).__name__)
        raise AuthRouteError("oidc_discovery_failed", "single sign-on is unavailable", 502) from exc
    key = _state_key(request)
    verifier, challenge = oidc.new_pkce_pair()
    state = secrets.token_urlsafe(32)
    nonce = secrets.token_urlsafe(32)
    cookie_value = oidc.encode_state_cookie(
        {
            "state": state,
            "verifier": verifier,
            "nonce": nonce,
            "next": target,
        },
        key,
        now=time.time(),
    )
    url = oidc.build_authorize_url(
        doc,
        client_id=config.oidc_client_id,
        redirect_uri=config.oidc_redirect_uri,
        state=state,
        nonce=nonce,
        challenge=challenge,
    )
    response = RedirectResponse(url=url, status_code=302)
    _set_state_cookie(response, request, cookie_value)
    return response


async def _complete_callback(
    request: Request,
    uow: Any,
    *,
    code: str | None,
    state: str | None,
    error: str | None,
) -> Response:
    config = _require_enabled(request)
    if error:
        raise _invalid_state()
    raw_cookie = request.cookies.get(oidc.OIDC_STATE_COOKIE, "")
    state_data = (
        oidc.decode_state_cookie(raw_cookie, _state_key(request), now=time.time())
        if raw_cookie
        else None
    )
    stored_state = state_data.get("state") if isinstance(state_data, dict) else None
    if (
        state_data is None
        or not isinstance(state, str)
        or not state
        or not isinstance(stored_state, str)
        or not stored_state
        or not constant_time_equals(state, stored_state)
    ):
        raise _invalid_state()
    verifier = state_data.get("verifier")
    nonce = state_data.get("nonce")
    if not isinstance(verifier, str) or not verifier or not isinstance(nonce, str) or not nonce:
        raise _invalid_state()
    if not isinstance(code, str) or not code:
        raise _invalid_state()
    next_raw = state_data.get("next")
    target = _validated_next(next_raw if isinstance(next_raw, str) else None)

    try:
        doc = await oidc.fetch_discovery(config.oidc_issuer_url)
    except oidc.OidcDiscoveryError as exc:
        logger.warning("OIDC discovery failed during callback (%s)", type(exc).__name__)
        raise AuthRouteError("oidc_unavailable", "single sign-on is unavailable", 502) from exc

    try:
        token_data = await oidc.exchange_code(
            doc,
            code=code,
            code_verifier=verifier,
            redirect_uri=config.oidc_redirect_uri,
            client_id=config.oidc_client_id,
            client_secret=config.oidc_client_secret.get_secret_value(),
        )
    except oidc.OidcTokenError as exc:
        logger.warning("OIDC token exchange failed (%s)", type(exc).__name__)
        raise AuthRouteError("oidc_unavailable", "single sign-on is unavailable", 502) from exc

    id_token = token_data.get("id_token")
    if not isinstance(id_token, str) or not id_token:
        raise AuthRouteError("oidc_invalid_token", "single sign-on failed", 401)
    try:
        claims = await oidc.validate_id_token(
            id_token,
            doc,
            nonce=nonce,
            client_id=config.oidc_client_id,
            now=time.time(),
        )
    except oidc.InvalidIdTokenError as exc:
        logger.warning("OIDC id_token validation failed (%s)", type(exc).__name__)
        raise AuthRouteError("oidc_invalid_token", "single sign-on failed", 401) from exc
    except oidc.OidcTokenError as exc:
        logger.warning("OIDC JWKS fetch failed (%s)", type(exc).__name__)
        raise AuthRouteError("oidc_unavailable", "single sign-on is unavailable", 502) from exc

    if not oidc.groups_allowed(claims, config.oidc_allowed_groups):
        logger.warning("OIDC login denied by allowed-groups gate")
        raise AuthRouteError("oidc_group_denied", "access is not permitted for this account", 403)

    access_token = token_data.get("access_token")
    try:
        merged = await oidc.merge_userinfo(
            doc,
            claims,
            access_token=access_token if isinstance(access_token, str) else None,
        )
    except oidc.OidcTokenError as exc:
        logger.warning("OIDC userinfo failed (%s)", type(exc).__name__)
        raise AuthRouteError("oidc_unavailable", "single sign-on is unavailable", 502) from exc

    subject = merged.get("sub")
    if not isinstance(subject, str) or not subject.strip():
        raise AuthRouteError("oidc_invalid_token", "single sign-on failed", 401)

    try:
        result = await AuthService(uow).login_complete(doc.issuer, subject, merged)
    except Exception as exc:  # noqa: BLE001 - fail closed on any DB/service failure
        logger.warning("OIDC login completion failed (%s)", type(exc).__name__)
        raise AuthRouteError(
            "auth_unavailable", "authentication service is unavailable", 503
        ) from exc

    response = RedirectResponse(url=target, status_code=302)
    _set_session_cookie(response, request, result.session_token)
    return response


@router.get(
    "/api/auth/oidc/callback",
    status_code=302,
    response_class=RedirectResponse,
    responses={**errors(400, 401, 403, 404, 422, 502, 503)},
)
async def oidc_callback(
    request: Request,
    uow: UoWDep,
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
) -> Response:
    """Finish the authorization-code flow; state cookie is always cleared."""

    try:
        response = await _complete_callback(request, uow, code=code, state=state, error=error)
    except AuthRouteError as exc:
        response = problem_response(
            request, status=exc.status_code, code=exc.code, detail=exc.message
        )
    except Exception as exc:  # noqa: BLE001 - fail closed with house envelope
        logger.warning("OIDC callback failed unexpectedly (%s)", type(exc).__name__)
        response = problem_response(
            request,
            status=503,
            code="auth_unavailable",
            detail="authentication service is unavailable",
        )
    _clear_state_cookie(response, request)
    return response


@router.post(
    "/api/auth/logout",
    status_code=204,
    response_class=Response,
    responses={**errors(401, 403, 503)},
)
async def auth_logout(request: Request, uow: UoWDep) -> Response:
    """Delete the current session row and clear the session cookie."""

    raw_token = request.cookies.get(SESSION_COOKIE)
    try:
        await AuthService(uow).logout(raw_token)
    except Exception as exc:  # noqa: BLE001 - fail closed with house envelope
        logger.warning("logout failed (%s)", type(exc).__name__)
        response: Response = problem_response(
            request,
            status=503,
            code="auth_unavailable",
            detail="authentication service is unavailable",
        )
    else:
        response = Response(status_code=204)
    _clear_session_cookie(response, request)
    return response


__all__ = ["AuthRouteError", "router"]
