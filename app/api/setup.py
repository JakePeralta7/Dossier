"""First-run setup routes: status, S3 probe, completion.

Thin transport layer over :mod:`app.services.setup`: the router owns the
Host/token guards and the error-envelope mapping, the service owns the
probe and the write order. ``/setup/*`` is loopback-Host-only during
bootstrap and locks out (404) once setup completes - see the gate
middleware in :mod:`app.api.middleware`. Re-setup and secret rotation
have no endpoint by design; they are host-side operations.

Request bodies (which carry secrets) are never logged here.

Setup-token attempt budget: the per-boot token, its invalidation latch
and the failed-attempt budget live in one ``SetupAuthState`` (one lock) in
:mod:`app.services.setup`, injected here through ``get_setup_auth_state``.
Neither the token nor a presented candidate is ever logged here - the
token itself is logged only by the service, once per mint.
"""

from __future__ import annotations

from typing import Annotated

import anyio
from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import JSONResponse

from app.api.deps import RuntimeSettingsDep, UoWDep, get_runtime_settings
from app.api.errors import PROBLEM_MEDIA_TYPE, problem_payload
from app.api.schemas.errors import errors
from app.api.schemas.setup import (
    OperatorSettingsOut,
    S3ConnectionTestOut,
    SetupCompleteOut,
    SetupCompleteRequest,
    SetupStatusOut,
    SetupTestS3Request,
)
from app.config import settings
from app.core.exceptions import InvalidOperationError
from app.core.settings_runtime import RuntimeSettings
from app.services import setup as setup_service
from app.services.model_download import ModelDownloadError
from app.services.setup import SetupAuthState, SetupProblem

router = APIRouter(tags=["setup"])


def get_setup_auth_state() -> SetupAuthState:
    """Process-wide setup auth state (one object, one lock)."""

    return setup_service.setup_auth_state()


SetupAuthStateDep = Annotated[SetupAuthState, Depends(get_setup_auth_state)]


def reset_setup_token_attempts() -> None:
    """Reset the failed-attempt budget (test isolation / fresh process)."""

    setup_service.reset_setup_token_attempts()


def _complete_live(request: Request) -> bool:
    """Completion fact from this request's versioned settings snapshot."""

    return get_runtime_settings(request).setup_complete


def _require_incomplete(request: Request) -> None:
    if _complete_live(request):
        # Gitea INSTALL_LOCK semantics: no setup surface after completion.
        raise HTTPException(status_code=404, detail="Not Found")


def _require_loopback(request: Request) -> None:
    if not setup_service.is_loopback_host(request.headers.get("host")):
        raise HTTPException(
            status_code=403,
            detail=("setup is only available from a loopback host; use localhost or an SSH tunnel"),
        )


def _require_token(request: Request, provided: str | None, auth: SetupAuthState) -> None:
    if _complete_live(request):
        raise HTTPException(status_code=404, detail="Not Found")
    # Mint on first need while incomplete (per-boot, in memory; logged
    # once by the service at mint). Returns None once invalidated, and
    # the getter then refuses to re-mint in this process.
    setup_service.ensure_token_when_incomplete(settings)
    candidate = provided if provided is not None else request.headers.get("x-setup-token")
    if not auth.verify(candidate):
        raise HTTPException(status_code=403, detail="invalid setup token")


async def _status_payload(runtime: RuntimeSettings) -> dict:
    """Status facts from this request's settings snapshot, never the singleton."""

    try:
        return await setup_service.build_status_async(runtime.effective())
    except ValueError:
        raise HTTPException(status_code=503, detail="setup configuration is unavailable") from None


def _problem_response(request: Request, problem: SetupProblem) -> JSONResponse:
    code = problem.code or ("ValidationError" if problem.status_code == 422 else "HTTPError")
    errors = (
        [
            {"field": field, "code": code, "detail": message}
            for field, message in problem.fields.items()
        ]
        if problem.fields
        else None
    )
    body = problem_payload(
        status=problem.status_code,
        code=code,
        detail=problem.detail,
        instance=request.url.path,
        errors=errors,
    )
    return JSONResponse(
        status_code=problem.status_code, content=body, media_type=PROBLEM_MEDIA_TYPE
    )


@router.get(
    "/setup/status",
    response_model=SetupStatusOut,
    responses={**errors(403, 404, 503)},
)
async def setup_status(request: Request, runtime: RuntimeSettingsDep) -> SetupStatusOut:
    _require_incomplete(request)
    # No token required, but while incomplete the status surface is
    # loopback-Host-only like the rest of the bootstrap.
    _require_loopback(request)
    setup_service.ensure_token_when_incomplete(settings)
    return SetupStatusOut.model_validate(await _status_payload(runtime))


@router.get(
    "/api/settings/s3",
    response_model=SetupStatusOut,
    responses={**errors(404, 503)},
)
async def s3_settings(request: Request, runtime: RuntimeSettingsDep) -> SetupStatusOut:
    """Post-setup read-only S3 facts for the Settings page.

    ``/setup/*`` locks out (404) after completion, so this separate
    surface carries the same secret-free status shape for the one page
    that displays configured facts. It never returns credential values.
    """

    if not _complete_live(request):
        raise HTTPException(
            status_code=503,
            detail="initial setup is required before the API is available",
        )
    return SetupStatusOut.model_validate(await _status_payload(runtime))


@router.get(
    "/api/settings/operator",
    response_model=OperatorSettingsOut,
    responses={**errors(503)},
)
async def operator_settings(request: Request, runtime: RuntimeSettingsDep) -> OperatorSettingsOut:
    """Post-setup read-only operator facts for the Settings page.

    Backend selection, effective matching thresholds, ASD/voice tuning and
    path/limit facts from this request's settings snapshot. Secret-free by
    construction: no credential values, no secret-file paths or contents.
    Calibrated model thresholds, when present, override the settings-layer
    values shown here at match time and are surfaced in Identity review.
    """

    if not _complete_live(request):
        raise HTTPException(
            status_code=503,
            detail="initial setup is required before the API is available",
        )
    return OperatorSettingsOut.model_validate(
        setup_service.build_operator_facts(runtime.effective())
    )


@router.post(
    "/api/settings/download-models",
    response_model=SetupStatusOut,
    responses={**errors(404, 422, 503)},
)
async def download_models(
    request: Request, runtime: RuntimeSettingsDep
) -> SetupStatusOut | JSONResponse:
    """Retry the pinned model download+upload against the live S3 config.

    Runs inline (awaited) through the same single-flight download the
    setup wizard uses; already-complete is idempotent (200 snapshot) and
    a concurrent run is a 422. Failures set the models state to
    ``failed`` with the closed error code and answer secret-free.
    """

    if setup_service.model_download_snapshot()["models_state"] == "complete":
        return SetupStatusOut.model_validate(await _status_payload(runtime))
    try:
        await setup_service.run_model_download()
    except InvalidOperationError:
        return _problem_response(request, SetupProblem(422, "model download already in progress"))
    except ModelDownloadError as exc:
        return _problem_response(
            request,
            SetupProblem(
                422,
                f"model download failed ({exc.code})",
                code=exc.code,
            ),
        )
    return SetupStatusOut.model_validate(await _status_payload(runtime))


@router.post(
    "/setup/test-s3",
    response_model=S3ConnectionTestOut,
    responses={**errors(403, 404, 422, 503)},
)
async def test_s3(
    payload: SetupTestS3Request,
    request: Request,
    runtime: RuntimeSettingsDep,
    auth: SetupAuthStateDep,
    setup_token: Annotated[str | None, Header()] = None,
) -> S3ConnectionTestOut:
    _require_incomplete(request)
    _require_loopback(request)
    _require_token(request, setup_token, auth)
    try:
        result = await anyio.to_thread.run_sync(
            lambda: setup_service.test_connection(
                runtime.effective(),
                endpoint_url=payload.s3_endpoint_url,
                bucket=payload.s3_bucket,
                region=payload.s3_region,
                addressing_style=payload.s3_addressing_style,
                access_key=payload.s3_access_key,
                secret_key=payload.s3_secret_key,
            )
        )
    except ValueError, OSError:
        raise HTTPException(status_code=503, detail="setup configuration is unavailable") from None
    return S3ConnectionTestOut.model_validate(result)


@router.post(
    "/setup/complete",
    response_model=SetupCompleteOut,
    responses={**errors(403, 404, 422, 503)},
)
async def complete_setup(
    payload: SetupCompleteRequest,
    request: Request,
    runtime: RuntimeSettingsDep,
    uow: UoWDep,
    auth: SetupAuthStateDep,
    setup_token: Annotated[str | None, Header()] = None,
) -> JSONResponse:
    _require_incomplete(request)
    _require_loopback(request)
    _require_token(request, setup_token, auth)
    try:
        # Awaited on the loop: secrets/settings without marker, then the
        # model download (status polls answer concurrently), then marker.
        result = await setup_service.complete_setup_async(
            runtime.effective(),
            endpoint_url=payload.s3_endpoint_url,
            bucket=payload.s3_bucket,
            region=payload.s3_region,
            addressing_style=payload.s3_addressing_style,
            access_key=payload.s3_access_key,
            secret_key=payload.s3_secret_key,
            force=payload.force,
            uow=uow,
        )
    except SetupProblem as problem:
        return _problem_response(request, problem)
    except ValueError, OSError:
        raise HTTPException(status_code=503, detail="setup configuration is unavailable") from None
    return JSONResponse(
        status_code=200,
        content=SetupCompleteOut(ok=True, **result).model_dump(),
    )


__all__ = ["router"]
