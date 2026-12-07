"""Per-device GPU locks on Valkey.

The lock protocol is deliberately tiny (``SET NX PX`` + ``GET`` + ``PEXPIRE`` +
``DEL``) so a test can substitute a dictionary-backed fake with the same
semantics. A GPU task wraps its body in :func:`gpu_lock`; acquisition failure is
fast and loud, and the job wrapper leaves the Postgres row ``failed``.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from typing import Any, Protocol

from app.config import settings

logger = logging.getLogger("dossier.locks")

LOCK_PREFIX = "lock:gpu:"


class GpuBusyError(RuntimeError):
    """Another job already holds the device lock."""


class LockClient(Protocol):
    """The subset of ``redis.asyncio.Redis`` the locks need."""

    async def set(
        self,
        name: str,
        value: str,
        *,
        nx: bool = False,
        px: int | None = None,
    ) -> bool | None: ...

    async def get(self, name: str) -> bytes | str | None: ...

    async def pexpire(self, name: str, time: int) -> bool: ...

    async def delete(self, *names: str) -> int: ...


@dataclass(slots=True)
class GpuLock:
    """One device lock owned by one job id."""

    client: LockClient
    device: str = "0"
    ttl_ms: int = 86_400_000

    @property
    def key(self) -> str:
        return f"{LOCK_PREFIX}{self.device}"

    async def holder(self) -> str | None:
        value = await self.client.get(self.key)
        if value is None:
            return None
        return value.decode() if isinstance(value, bytes) else str(value)

    async def acquire(self, job_id: str) -> bool:
        acquired = await self.client.set(
            self.key, job_id, nx=True, px=self.ttl_ms
        )
        return bool(acquired)

    async def extend(self, job_id: str) -> bool:
        """Refresh the TTL only while this job still owns the lock."""

        if await self.holder() != job_id:
            return False
        return bool(await self.client.pexpire(self.key, self.ttl_ms))

    async def release(self, job_id: str) -> bool:
        """Delete the lock only while this job still owns it.

        ``GET`` then ``DEL`` leaves a theoretical window between the two calls.
        The only way to lose the race is for the TTL to expire and another job to
        acquire between them; v1 accepts that microsecond window rather than
        requiring a Lua script that a fake cannot implement simply.
        """

        if await self.holder() != job_id:
            return False
        await self.client.delete(self.key)
        return True


async def _heartbeat(lock: GpuLock, job_id: str, interval_s: float) -> None:
    while True:
        await asyncio.sleep(interval_s)
        try:
            if not await lock.extend(job_id):
                logger.warning(
                    "lost GPU lock %s for job %s; another job owns it", lock.key, job_id
                )
                return
        except Exception:  # noqa: BLE001 - a heartbeat failure must not crash the task
            logger.exception("could not extend GPU lock %s", lock.key)
            return


@asynccontextmanager
async def gpu_lock(
    ctx: Mapping[str, Any],
    device: str = "0",
    *,
    client: LockClient | None = None,
    ttl_ms: int | None = None,
    heartbeat_s: float | None = None,
) -> AsyncIterator[GpuLock]:
    """Hold ``lock:gpu:<device>`` for the current arq job.

    Raises :class:`GpuBusyError` immediately when another job owns the device.
    The lock is always released, including when the task body raises.
    """

    redis = client if client is not None else ctx.get("redis")
    if redis is None:
        raise RuntimeError("no Valkey client in the task context")
    job_id = str(ctx.get("job_id") or "")
    if not job_id:
        raise RuntimeError("the task context has no job_id; cannot take a GPU lock")

    lock = GpuLock(
        client=redis,
        device=device,
        ttl_ms=settings.lock_ttl_ms if ttl_ms is None else ttl_ms,
    )
    if not await lock.acquire(job_id):
        holder = await lock.holder()
        raise GpuBusyError(
            f"GPU {device} is busy: lock:gpu:{device} is held by "
            f"{holder or 'another job'}"
        )

    heartbeat = asyncio.create_task(
        _heartbeat(
            lock,
            job_id,
            settings.lock_heartbeat_s if heartbeat_s is None else heartbeat_s,
        )
    )
    try:
        yield lock
    finally:
        heartbeat.cancel()
        with suppress(asyncio.CancelledError):
            await heartbeat
        await lock.release(job_id)


__all__ = ["GpuBusyError", "GpuLock", "LockClient", "gpu_lock"]
