"""Liveness and readiness endpoints.

``/health`` is liveness only: if the process can answer, it is alive.
``/readyz`` probes Postgres with ``SELECT 1`` and Valkey with ``PING`` and
returns 503 with per-dependency state when either is unavailable (or when
first-run setup / S3 configuration is incomplete). Every ``/readyz`` path
returns the canonical ``{status, checks}`` shape with
``Cache-Control: no-store`` and HTTP 200 only when ready; the pre-setup
and S3-not-configured paths additionally carry their legacy top-level
fields (``setup_complete``; ``s3_configured`` + ``reason``) as a frozen
superset, with setup/S3 state as legs inside ``checks``. Neither endpoint
is authenticated, and importing this module opens no connections.
"""

from __future__ import annotations

import logging
from typing import Annotated, Literal

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.api.deps import UoWDep
from app.config import settings
from app.core.settings_runtime import build_effective_settings
from app.db.session import engine
from app.services.health import (
    DependencyState,
    HealthProbes,
    database_probe,
    valkey_probe,
)
from app.services.settings_store import SettingsStoreService
from app.storage import resolve_s3_config

logger = logging.getLogger("dossier.health")

router = APIRouter(tags=["health"])

_NO_STORE_HEADERS = {"Cache-Control": "no-store"}


class HealthOut(BaseModel):
    status: Literal["ok"] = "ok"


class ReadyChecks(BaseModel):
    database: DependencyState = "not_configured"
    valkey: DependencyState = "not_configured"


class ReadyOut(BaseModel):
    status: Literal["ok", "degraded"] = "ok"
    checks: ReadyChecks = ReadyChecks()


class ReadyzSetupChecks(BaseModel):
    """Pre-setup ``checks``: only the setup leg is evaluated on this path."""

    setup: DependencyState = "not_configured"


class ReadyzIncompleteOut(BaseModel):
    """Pre-setup readiness body: canonical shape plus the legacy field.

    The API is up but not yet configured; ``setup_complete`` is the frozen
    legacy superset member, kept alongside ``status``/``checks``.
    """

    status: Literal["degraded"] = "degraded"
    checks: ReadyzSetupChecks = ReadyzSetupChecks()
    setup_complete: Literal[False] = False


class ReadyzS3Checks(BaseModel):
    """S3-not-configured ``checks``: setup is done, the S3 leg is not."""

    setup: DependencyState = "ok"
    s3: DependencyState = "not_configured"


class ReadyzS3NotConfiguredOut(BaseModel):
    """Post-setup readiness body when the live S3 config is incomplete.

    Fixed, secret-free text only: ``reason`` is a closed literal, never a
    setting value or a file path. ``setup_complete``/``s3_configured`` +
    ``reason`` are the frozen legacy superset members, kept alongside the
    canonical ``status``/``checks``.
    """

    status: Literal["degraded"] = "degraded"
    checks: ReadyzS3Checks = ReadyzS3Checks()
    setup_complete: Literal[True] = True
    s3_configured: Literal[False] = False
    reason: Literal["s3_not_configured"] = "s3_not_configured"


async def _check_database() -> DependencyState:
    """Default Postgres leg. Kept module-level: tests/test_request_id.py patches it."""
    return await database_probe(engine)


async def _check_valkey() -> DependencyState:
    """Default Valkey leg. Kept module-level: tests/test_request_id.py patches it."""
    return await valkey_probe(settings.valkey_url)


# The provider lives here, not in app.api.deps: this module imports UoWDep
# from app.api.deps, so deps importing the probes from here at module scope
# would be circular (and a lazy import there would be worse).
def get_health_probes() -> HealthProbes:
    """Resolve the default probes at request time so a monkeypatch still applies."""
    return HealthProbes(database=_check_database, valkey=_check_valkey)


HealthProbesDep = Annotated[HealthProbes, Depends(get_health_probes)]


@router.get("/health", response_model=HealthOut)
async def health() -> HealthOut:
    return HealthOut()


def _settings_store_unavailable() -> JSONResponse:
    """503 with a failed dependency leg when persisted settings cannot be read.

    Reuses the canonical ``{status, checks}`` shape: the settings store's
    PostgreSQL dependency is ``unavailable`` and the Valkey leg is honestly
    ``not_configured`` (never probed on this path). The pre-setup body would
    wrongly claim setup is merely incomplete.
    """

    payload = ReadyOut(
        status="degraded",
        checks=ReadyChecks(database="unavailable"),
    )
    return JSONResponse(
        status_code=503,
        content=payload.model_dump(),
        headers=_NO_STORE_HEADERS,
    )


async def _dependency_checks(probes: HealthProbes) -> JSONResponse:
    """The Postgres+Valkey probe shared by ``/readyz`` once setup completes.

    The injected :class:`~app.services.health.HealthProbes` owns the total
    bound over both legs. On timeout the pending leg degrades to
    ``unavailable`` while a leg that already finished keeps its result;
    the endpoint itself never raises for leg failures. Request
    cancellation propagates into both legs and is re-raised after they
    have been cancelled and awaited, so no leg is left detached.
    """

    database, valkey = await probes.check_dependencies()
    checks = ReadyChecks(database=database, valkey=valkey)
    ready_now = database == "ok" and valkey == "ok"
    payload = ReadyOut(status="ok" if ready_now else "degraded", checks=checks)
    return JSONResponse(
        status_code=200 if ready_now else 503,
        content=payload.model_dump(),
        headers=_NO_STORE_HEADERS,
    )


@router.get(
    "/readyz",
    response_model=ReadyOut,
    responses={
        200: {"model": ReadyOut},
        503: {
            "model": ReadyzIncompleteOut,
            "description": (
                "Initial setup incomplete, or post-setup S3 configuration "
                "incomplete (secret-free ``s3_not_configured`` reason). "
                "Degraded dependency legs use the ``ReadyOut`` shape. "
                "All schemas are the canonical ``{status, checks}`` shape; "
                "the setup/S3 variants also carry their frozen legacy fields."
            ),
        },
    },
    include_in_schema=True,
)
async def readyz(uow: UoWDep, probes: HealthProbesDep) -> JSONResponse:
    """Setup-aware readiness.

    Until first-run setup completes this answers 503 with the canonical
    ``{status, checks}`` shape (``checks.setup`` is ``not_configured``)
    plus the legacy ``setup_complete: false`` field (a malformed persisted
    file reads as not-ready here rather than raising). After setup it
    additionally requires the *live* S3 config to be configured (endpoint
    + bucket + both key files named - a local check, no network): a marker
    with a blank/broken endpoint answers 503 with ``checks.setup`` ok and
    ``checks.s3`` not_configured, the legacy ``setup_complete`` /
    ``s3_configured`` / ``s3_not_configured`` reason fields, instead of
    reporting ready while every storage route fails. With S3 configured
    it runs the dependency checks. Every path carries
    ``Cache-Control: no-store``. ``/health`` stays pure liveness either
    way so container healthchecks never flap during setup.
    """

    try:
        snapshot = await SettingsStoreService(uow).refresh_live(ensure_legacy=True, force=True)
        # Read this request's applied revision, not the mutable singleton:
        # another request may apply a newer snapshot while this one runs.
        complete = snapshot.setup_complete
        effective = build_effective_settings(snapshot.values, secrets=snapshot.secrets)
    except Exception as exc:  # noqa: BLE001 - store outage is a dependency failure
        # Not the pre-setup body: a store outage is a failed dependency, not
        # evidence that setup is incomplete. Log the type only (never values).
        logger.warning("readiness: settings store unavailable (%s)", type(exc).__name__)
        return _settings_store_unavailable()
    if not complete:
        return JSONResponse(
            status_code=503,
            content=ReadyzIncompleteOut().model_dump(),
            headers=_NO_STORE_HEADERS,
        )
    try:
        s3_configured = resolve_s3_config(effective).configured
    except ValueError:
        s3_configured = False
    if not s3_configured:
        return JSONResponse(
            status_code=503,
            content=ReadyzS3NotConfiguredOut().model_dump(),
            headers=_NO_STORE_HEADERS,
        )
    return await _dependency_checks(probes)
