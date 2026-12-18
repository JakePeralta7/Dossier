"""Readiness probes for /readyz: dependency I/O and its bounded evaluation.

The API layer only renders states. This module owns the two probe
implementations (Postgres ``SELECT 1`` over the shared engine, Valkey
``PING`` over a short-lived client) and the timeout/cancellation-safe
gather that used to live in ``app.api.health``, so the readiness state
machine is exercisable with fakes and without a database.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Literal

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

logger = logging.getLogger("dossier.health")

DependencyState = Literal["ok", "unavailable", "not_configured"]
Probe = Callable[[], Awaitable[DependencyState]]
READY_TIMEOUT_SECONDS = 2.0


async def database_probe(engine: AsyncEngine) -> DependencyState:
    """Postgres reachability: one ``SELECT 1`` on a pooled connection."""

    try:
        async with engine.connect() as connection:
            await connection.execute(text("SELECT 1"))
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001 - readiness reports, it never raises
        logger.warning("readiness: Postgres check failed", exc_info=True)
        return "unavailable"
    return "ok"


async def valkey_probe(valkey_url: str) -> DependencyState:
    """Valkey reachability: one ``PING`` with the existing 2s socket bounds."""

    from redis.asyncio import Redis

    client: Redis | None = None
    try:
        client = Redis.from_url(
            valkey_url,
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


class HealthProbes:
    """Evaluates both readiness legs under one total bound."""

    def __init__(
        self,
        *,
        database: Probe,
        valkey: Probe,
        timeout_s: float = READY_TIMEOUT_SECONDS,
    ) -> None:
        self._database = database
        self._valkey = valkey
        self._timeout_s = timeout_s

    async def check_dependencies(self) -> tuple[DependencyState, DependencyState]:
        """Probe both legs under ``timeout_s``; never raises for leg failures.

        On timeout the pending leg degrades to ``unavailable`` while a leg
        that already finished keeps its result. Request cancellation
        propagates into both legs and is re-raised after they have been
        cancelled and awaited, so no leg is left detached.
        """

        database_task = asyncio.create_task(self._safe_leg(self._database))
        valkey_task = asyncio.create_task(self._safe_leg(self._valkey))
        try:
            database, valkey = await asyncio.wait_for(
                asyncio.gather(database_task, valkey_task),
                timeout=self._timeout_s,
            )
        except TimeoutError:
            logger.warning("readiness checks timed out after %ss", self._timeout_s)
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
        return database, valkey

    async def _safe_leg(self, check: Probe) -> DependencyState:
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
