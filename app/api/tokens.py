"""Session-only API-token management: create, list and revoke.

``/api/auth/tokens`` is reachable only with a browser session plus CSRF; a
Bearer token can never mint, list or revoke tokens (the gate refuses it with
403 ``scope_forbidden`` and :func:`require_session_auth` re-checks as defense
in depth). Creation returns the plaintext exactly once; every later read is
metadata only, and all responses are ``Cache-Control: no-store``.

When the optional OIDC gate is disabled there is no identity to own a token,
so the routes answer 404 (the same disabled-auth surface as the OIDC routes).
"""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request, Response

from app.api.auth import AuthRouteError
from app.api.deps import RuntimeSettingsDep, UoWDep
from app.api.schemas.errors import errors
from app.api.schemas.tokens import (
    ApiTokenCreate,
    ApiTokenCreatedOut,
    ApiTokenListOut,
    ApiTokenOut,
)
from app.core.exceptions import NotFoundError
from app.core.settings_errors import SettingsValidationError
from app.services.auth import ResolvedSession
from app.services.auth_tokens import (
    LIST_DEFAULT_LIMIT,
    LIST_MAX_LIMIT,
    AuthTokenService,
)

router = APIRouter(tags=["auth-tokens"])

_NO_STORE = {"Cache-Control": "no-store"}


async def require_session_auth(
    request: Request,
    runtime: RuntimeSettingsDep,
) -> ResolvedSession:
    """Session-only guard: 404 disabled, 503 misconfigured, 403 token callers."""

    try:
        config = runtime.effective()
    except SettingsValidationError:
        raise AuthRouteError(
            "auth_unavailable", "authentication service is unavailable", 503
        ) from None
    if not config.auth_enabled:
        raise AuthRouteError("oidc_not_configured", "OIDC authentication is not enabled", 404)
    if config.auth_misconfigured:
        raise AuthRouteError("auth_misconfigured", "OIDC authentication is misconfigured", 503)
    if getattr(request.state, "auth_token", None) is not None:
        raise AuthRouteError("scope_forbidden", "API tokens cannot manage API tokens", 403)
    resolved = getattr(request.state, "auth_session", None)
    if resolved is None:
        raise AuthRouteError("auth_required", "authentication required", 401)
    return resolved


SessionAuthDep = Annotated[ResolvedSession, Depends(require_session_auth)]


def _out(view: object) -> ApiTokenOut:
    return ApiTokenOut.model_validate(view)


@router.post(
    "/api/auth/tokens",
    response_model=ApiTokenCreatedOut,
    status_code=201,
    responses={**errors(401, 403, 404, 422, 503)},
)
async def create_api_token(
    payload: ApiTokenCreate,
    response: Response,
    uow: UoWDep,
    session: SessionAuthDep,
) -> ApiTokenCreatedOut:
    """Mint a token for the signed-in user; the plaintext is returned once."""

    created = await AuthTokenService(uow).create(
        user_id=session.user.id,
        name=payload.name,
        scopes=payload.scopes,
        expires_at=payload.expires_at,
    )
    response.headers.update(_NO_STORE)
    return ApiTokenCreatedOut(**_out(created.view).model_dump(), token=created.token)


@router.get(
    "/api/auth/tokens",
    response_model=ApiTokenListOut,
    responses={**errors(401, 403, 404, 422, 503)},
)
async def list_api_tokens(
    response: Response,
    uow: UoWDep,
    session: SessionAuthDep,
    limit: Annotated[int, Query(ge=1, le=LIST_MAX_LIMIT)] = LIST_DEFAULT_LIMIT,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> ApiTokenListOut:
    """One page of the caller's tokens, newest first; metadata only, never the hash."""

    page = await AuthTokenService(uow).list_for_user(session.user.id, limit=limit, offset=offset)
    response.headers.update(_NO_STORE)
    return ApiTokenListOut(
        items=[_out(view) for view in page.items],
        total=page.total,
        limit=page.limit,
        offset=page.offset,
    )


@router.delete(
    "/api/auth/tokens/{token_id}",
    status_code=204,
    response_class=Response,
    responses={**errors(401, 403, 404, 422, 503)},
)
async def revoke_api_token(
    token_id: UUID,
    uow: UoWDep,
    session: SessionAuthDep,
) -> Response:
    """Revoke one of the caller's tokens immediately; others' are 404."""

    revoked = await AuthTokenService(uow).revoke(user_id=session.user.id, token_id=token_id)
    if not revoked:
        raise NotFoundError("API token", token_id)
    return Response(status_code=204, headers=_NO_STORE)


__all__ = ["require_session_auth", "router"]
