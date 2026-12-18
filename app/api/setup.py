"""First-run setup routes: status, S3 probe, completion.

Thin transport layer over :mod:`app.services.setup`: the router owns the
Host/token guards and the error-envelope mapping, the service owns the
probe and the write order. ``/setup/*`` is loopback-Host-only during
bootstrap and locks out (404) once setup completes - see the gate
middleware in :mod:`app.api.middleware`. Re-setup and secret rotation
have no endpoint by design; they are host-side operations.

Request bodies (which carry secrets) are never logged here.

Setup-token attempt budget: consecutive ``_require_token`` failures are
counted in process state; 10 failures invalidate the per-boot in-memory
token for this process (the service's invalidation latch blocks any
re-mint until restart, so the operator recovers by restarting the API,
which mints and logs a fresh ``setup_token=`` line). The counter resets on
a successful verification, on process restart, and whenever the token's
value changes (its SHA-256 digest keys the counter; neither the token nor
a presented candidate is ever logged here - the token itself is logged
only by the service, once per mint).
"""

from __future__ import annotations

import hashlib
import logging
import threading
from typing import Annotated

import anyio
from fastapi import APIRouter, Header, HTTPException, Request
from fastapi.responses import JSONResponse

from app.api.deps import UoWDep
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
from app.services import setup as setup_service
from app.services.model_download import ModelDownloadError
from app.services.setup import SetupProblem

logger = logging.getLogger("dossier.setup")

router = APIRouter(tags=["setup"])

# Failed-attempt budget for the setup token (process state; Dossier runs a
# single API process). At the budget the per-boot token is invalidated in
# the service, which latches: subsequent attempts fail closed and no lazy
# mint recreates it in this process - only a restart mints a fresh one.
SETUP_TOKEN_MAX_FAILED_ATTEMPTS = 10

_TOKEN_ATTEMPT_LOCK = threading.Lock()
_token_failed_attempts = 0
# SHA-256 digest of the current token the failures are counted against;
# a change means a new token was minted (e.g. after a restart-simulating
# reset) and the count restarts.
_token_attempt_fingerprint: str | None = None


def reset_setup_token_attempts() -> None:
    """Reset the failed-attempt budget (test isolation / fresh process)."""

    global _token_failed_attempts, _token_attempt_fingerprint
    with _TOKEN_ATTEMPT_LOCK:
        _token_failed_attempts = 0
        _token_attempt_fingerprint = None


def _complete_live() -> bool:
    """Live completion fact; a malformed file fails closed as 503."""

    try:
        return bool(settings.setup_complete)
    except ValueError:
        raise HTTPException(status_code=503, detail="setup configuration is unavailable") from None


def _require_incomplete() -> None:
    if _complete_live():
        # Gitea INSTALL_LOCK semantics: no setup surface after completion.
        raise HTTPException(status_code=404, detail="Not Found")


def _require_loopback(request: Request) -> None:
    if not setup_service.is_loopback_host(request.headers.get("host")):
        raise HTTPException(
            status_code=403,
            detail=("setup is only available from a loopback host; use localhost or an SSH tunnel"),
        )


def _require_token(request: Request, provided: str | None) -> None:
    global _token_failed_attempts, _token_attempt_fingerprint

    if _complete_live():
        raise HTTPException(status_code=404, detail="Not Found")
    # Mint on first need while incomplete (per-boot, in memory; logged
    # once by the service at mint). Returns None once invalidated, and
    # the getter then refuses to re-mint in this process.
    stored = setup_service.ensure_token_when_incomplete(settings)
    candidate = provided if provided is not None else request.headers.get("x-setup-token")
    # Digest only - the stored value itself is never kept or logged here.
    fingerprint = hashlib.sha256(stored.encode("utf-8")).hexdigest() if stored else None
    with _TOKEN_ATTEMPT_LOCK:
        if fingerprint != _token_attempt_fingerprint:
            # Token changed (new mint after restart/reset) or was
            # invalidated: the budget restarts against the new value.
            _token_failed_attempts = 0
            _token_attempt_fingerprint = fingerprint
        if setup_service.setup_token_matches(candidate):
            _token_failed_attempts = 0
            return
        _token_failed_attempts += 1
        attempts = _token_failed_attempts
        if attempts >= SETUP_TOKEN_MAX_FAILED_ATTEMPTS:
            setup_service.invalidate_setup_token()
            _token_failed_attempts = 0
            _token_attempt_fingerprint = None
            logger.warning(
                "setup token invalidated after %d consecutive failed "
                "attempts; restart the API to mint a new token",
                SETUP_TOKEN_MAX_FAILED_ATTEMPTS,
            )
        else:
            logger.warning(
                "setup token attempt failed (%d/%d consecutive failures)",
                attempts,
                SETUP_TOKEN_MAX_FAILED_ATTEMPTS,
            )
    raise HTTPException(status_code=403, detail="invalid setup token")


async def _status_payload() -> dict:
    try:
        return await setup_service.build_status_async(settings)
    except ValueError:
        raise HTTPException(status_code=503, detail="setup configuration is unavailable") from None


def _problem_response(request: Request, problem: SetupProblem) -> JSONResponse:
    body: dict = problem_payload(
        status=problem.status_code,
        code="ValidationError" if problem.status_code == 422 else "HTTPError",
        detail=problem.detail,
        instance=request.url.path,
        fields=problem.fields or None,
    )
    # Additive legacy key kept for the setup wizard's error_code consumers.
    if problem.error_code is not None:
        body["error_code"] = problem.error_code
    return JSONResponse(
        status_code=problem.status_code, content=body, media_type=PROBLEM_MEDIA_TYPE
    )


@router.get(
    "/setup/status",
    response_model=SetupStatusOut,
    responses={**errors(403, 404, 503)},
)
async def setup_status(request: Request) -> SetupStatusOut:
    _require_incomplete()
    # No token required, but while incomplete the status surface is
    # loopback-Host-only like the rest of the bootstrap.
    _require_loopback(request)
    setup_service.ensure_token_when_incomplete(settings)
    return SetupStatusOut.model_validate(await _status_payload())


@router.get(
    "/api/settings/s3",
    response_model=SetupStatusOut,
    responses={**errors(404, 503)},
)
async def s3_settings() -> SetupStatusOut:
    """Post-setup read-only S3 facts for the Settings page.

    ``/setup/*`` locks out (404) after completion, so this separate
    surface carries the same secret-free status shape for the one page
    that displays configured facts. It never returns credential values.
    """

    if not _complete_live():
        raise HTTPException(
            status_code=503,
            detail="initial setup is required before the API is available",
        )
    return SetupStatusOut.model_validate(await _status_payload())


@router.get(
    "/api/settings/operator",
    response_model=OperatorSettingsOut,
    responses={**errors(503)},
)
async def operator_settings() -> OperatorSettingsOut:
    """Post-setup read-only operator facts for the Settings page.

    Backend selection, effective matching thresholds, ASD/voice tuning and
    path/limit facts from the live settings. Secret-free by construction:
    no credential values, no secret-file paths or contents. Calibrated
    model thresholds, when present, override the settings-layer values
    shown here at match time and are surfaced in Identity review.
    """

    if not _complete_live():
        raise HTTPException(
            status_code=503,
            detail="initial setup is required before the API is available",
        )
    return OperatorSettingsOut.model_validate(setup_service.build_operator_facts(settings))


@router.post(
    "/api/settings/download-models",
    response_model=SetupStatusOut,
    responses={**errors(404, 422, 503)},
)
async def download_models(request: Request) -> SetupStatusOut | JSONResponse:
    """Retry the pinned model download+upload against the live S3 config.

    Runs inline (awaited) through the same single-flight download the
    setup wizard uses; already-complete is idempotent (200 snapshot) and
    a concurrent run is a 422. Failures set the models state to
    ``failed`` with the closed error code and answer secret-free.
    """

    if setup_service.model_download_snapshot()["models_state"] == "complete":
        return SetupStatusOut.model_validate(await _status_payload())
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
                error_code=exc.code,
            ),
        )
    return SetupStatusOut.model_validate(await _status_payload())


@router.post(
    "/setup/test-s3",
    response_model=S3ConnectionTestOut,
    responses={**errors(403, 404, 422, 503)},
)
async def test_s3(
    payload: SetupTestS3Request,
    request: Request,
    setup_token: Annotated[str | None, Header()] = None,
) -> S3ConnectionTestOut:
    _require_incomplete()
    _require_loopback(request)
    _require_token(request, setup_token)
    try:
        result = await anyio.to_thread.run_sync(
            lambda: setup_service.test_connection(
                settings,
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
    uow: UoWDep,
    setup_token: Annotated[str | None, Header()] = None,
) -> JSONResponse:
    _require_incomplete()
    _require_loopback(request)
    _require_token(request, setup_token)
    try:
        # Awaited on the loop: secrets/settings without marker, then the
        # model download (status polls answer concurrently), then marker.
        result = await setup_service.complete_setup_async(
            settings,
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
