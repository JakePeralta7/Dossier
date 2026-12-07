"""Liveness and readiness endpoints.

``/health`` is liveness only. ``/ready`` is structured so the shape stays stable
when M1 wires the database and Valkey checks: individual dependencies report
``ok``, ``unavailable`` or ``not_configured``.
"""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel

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


@router.get("/health", response_model=HealthOut)
async def health() -> HealthOut:
    return HealthOut()


@router.get("/ready", response_model=ReadyOut)
async def ready() -> ReadyOut:
    # M0: neither dependency is wired into the API yet. Keep the endpoint
    # structured and honest instead of pretending to ping Postgres/Valkey.
    # TODO(M1): probe the async engine and the arq/Valkey pool here.
    return ReadyOut(status="ok", checks=ReadyChecks())
