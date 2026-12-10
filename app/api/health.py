"""Liveness and readiness endpoints.

``/health`` is liveness only: if the process can answer, it is alive. ``/ready``
probes Postgres with ``SELECT 1`` and Valkey with ``PING`` and returns 503 with
per-dependency state when either is unavailable. Neither endpoint is
authenticated, and importing this module opens no connections.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Literal

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sqlalchemy import text

from app.config import settings
from app.db.session import engine

logger = logging.getLogger("dossier.health")

router = APIRouter(tags=["health"])

DependencyState = Literal["ok", "unavailable", "not_configured"]


class HealthOut(BaseModel):
    status: Literal["ok"] = "ok"


class ReadyChecks(BaseModel):
    database: DependencyState = "not_configured"
    valkey: DependencyState = "not_configured"


class ReadyOut(BaseModel):
    status: Literal["ok", "degraded"] = "ok"
    checks: ReadyChecks = ReadyChecks()


class ReadyzIncompleteOut(BaseModel):
    """Pre-setup readiness body: the API is up but not yet configured."""

    setup_complete: Literal[False] = False


async def _check_database() -> DependencyState:
    try:
        async with engine.connect() as connection:
            await connection.execute(text("SELECT 1"))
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


@router.get(
    "/ready",
    response_model=ReadyOut,
    responses={503: {"model": ReadyOut}},
)
async def ready() -> JSONResponse:
    database, valkey = await asyncio.gather(_check_database(), _check_valkey())
    checks = ReadyChecks(database=database, valkey=valkey)
    ready_now = database == "ok" and valkey == "ok"
    payload = ReadyOut(status="ok" if ready_now else "degraded", checks=checks)
    return JSONResponse(
        status_code=200 if ready_now else 503,
        content=payload.model_dump(),
    )


@router.get(
    "/readyz",
    response_model=ReadyOut,
    responses={
        200: {"model": ReadyOut},
        503: {"model": ReadyzIncompleteOut, "description": "Initial setup incomplete"},
    },
    include_in_schema=True,
)
async def readyz() -> JSONResponse:
    """Setup-aware readiness.

    Until first-run setup completes this answers 503
    ``{"setup_complete": false}`` (a malformed persisted file reads as
    not-ready here rather than raising); afterwards it mirrors
    :func:`ready` exactly. ``/health`` stays pure liveness either way so
    container healthchecks never flap during setup.
    """

    try:
        complete = bool(settings.setup_complete)
    except ValueError:
        complete = False
    if not complete:
        return JSONResponse(
            status_code=503,
            content=ReadyzIncompleteOut().model_dump(),
        )
    return await ready()
