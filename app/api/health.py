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

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Literal

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sqlalchemy import text

from app.api.deps import UoWDep
from app.config import settings
from app.db.session import engine
from app.services.settings_store import SettingsStoreService
from app.storage import resolve_s3_config

logger = logging.getLogger("dossier.health")

router = APIRouter(tags=["health"])

DependencyState = Literal["ok", "unavailable", "not_configured"]

# Total bound for one /readyz dependency evaluation. The Valkey socket
# timeouts (2s each, below) are nested inside this bound.
_READY_TIMEOUT_SECONDS = 2.0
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
    try:
        async with engine.connect() as connection:
            await connection.execute(text("SELECT 1"))
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001 - readiness reports, it never raises
        logger.warning("readiness: Postgres check failed", exc_info=True)
        return "unavailable"
    return "ok"


async def _check_valkey() -> DependencyState:
    from redis.asyncio import Redis

    client: Redis | None = None
    try:
        client = Redis.from_url(
            settings.valkey_url,
            socket_connect_timeout=2,
            socket_timeout=2,
        )
        await client.ping()
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001 - readiness reports, it never raises
        logger.warning("readiness: Valkey check failed", exc_info=True)
        return "unavailable"
    finally:
        if client is not None:
            await client.aclose()
    return "ok"


@router.get("/health", response_model=HealthOut)
async def health() -> HealthOut:
    return HealthOut()


async def _safe_leg(
    check: Callable[[], Awaitable[DependencyState]],
) -> DependencyState:
    """Run one leg: any exception becomes ``unavailable``, never a raise.

    ``CancelledError`` is re-raised untouched so a cancelled request (or
    the total-bound timeout) propagates into the leg instead of being
    swallowed as a leg result.
    """

    try:
        return await check()
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001 - readiness reports, it never raises
        logger.warning("readiness leg failed", exc_info=True)
        return "unavailable"


def _task_result(task: asyncio.Task[DependencyState]) -> DependencyState:
    """A finished leg's state, or ``unavailable`` if it did not finish cleanly."""

    if task.done() and not task.cancelled() and task.exception() is None:
        return task.result()
    return "unavailable"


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


async def _dependency_checks() -> JSONResponse:
    """The Postgres+Valkey probe shared by ``/readyz`` once setup completes.

    Total bound: ``asyncio.wait_for`` at ``_READY_TIMEOUT_SECONDS`` over
    ``asyncio.gather`` of both legs (each running as its own task via
    :func:`_safe_leg`). On timeout the pending leg degrades to
    ``unavailable`` while a leg that already finished keeps its result;
    the endpoint itself never raises for leg failures. Request
    cancellation propagates into both legs and is re-raised after they
    have been cancelled and awaited, so no leg is left detached.
    """

    database_task = asyncio.create_task(_safe_leg(_check_database))
    valkey_task = asyncio.create_task(_safe_leg(_check_valkey))
    try:
        database, valkey = await asyncio.wait_for(
            asyncio.gather(database_task, valkey_task),
            timeout=_READY_TIMEOUT_SECONDS,
        )
    except TimeoutError:
        logger.warning("readiness checks timed out after %ss", _READY_TIMEOUT_SECONDS)
        database_task.cancel()
        valkey_task.cancel()
        await asyncio.gather(database_task, valkey_task, return_exceptions=True)
        database = _task_result(database_task)
        valkey = _task_result(valkey_task)
    except asyncio.CancelledError:
        database_task.cancel()
        valkey_task.cancel()
        await asyncio.gather(database_task, valkey_task, return_exceptions=True)
        raise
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
async def readyz(uow: UoWDep) -> JSONResponse:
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
        await SettingsStoreService(uow).refresh_live(ensure_legacy=True, force=True)
        complete = bool(settings.setup_complete)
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
        s3_configured = resolve_s3_config(settings).configured
    except ValueError:
        s3_configured = False
    if not s3_configured:
        return JSONResponse(
            status_code=503,
            content=ReadyzS3NotConfiguredOut().model_dump(),
            headers=_NO_STORE_HEADERS,
        )
    return await _dependency_checks()
