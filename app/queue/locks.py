"""Per-device GPU locks on Valkey.

The lock protocol is ``SET NX PX`` to acquire and two Lua scripts for the
ownership-sensitive operations: compare-and-delete on release and
compare-and-pexpire on heartbeat. A plain ``GET`` + ``DEL``/``PEXPIRE`` has a
window where the lease expires and another job acquires the lock between the
two calls, which would let the old owner delete or extend the new owner's lock;
the scripts run atomically inside Valkey. A GPU task wraps its body in
:func:`gpu_lock`; acquisition failure is fast and loud, and the job wrapper
leaves the Postgres row ``failed``.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from typing import Any, Protocol

from app.config import settings

logger = logging.getLogger("dossier.locks")

LOCK_PREFIX = "lock:gpu:"

# KEYS[1] = lock key, ARGV[1] = owner token (the job id). Deleting only when the
# value still matches means a release after losing the lease is a no-op.
RELEASE_SCRIPT = """
if redis.call('get', KEYS[1]) == ARGV[1] then
    return redis.call('del', KEYS[1])
end
return 0
"""

# KEYS[1] = lock key, ARGV[1] = owner token, ARGV[2] = ttl in milliseconds.
EXTEND_SCRIPT = """
if redis.call('get', KEYS[1]) == ARGV[1] then
    return redis.call('pexpire', KEYS[1], ARGV[2])
end
return 0
"""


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

    async def eval(
        self, script: str, numkeys: int, *keys_and_args: str | int
    ) -> Any: ...


@dataclass(slots=True)
class GpuLock:
    """One device lock owned by one job id."""

    client: LockClient
    device: str = "0"
    ttl_ms: int = field(default_factory=lambda: settings.lock_ttl_ms)
    # Set by the heartbeat when the lease is gone. The body is never force
    # cancelled; a task that can check should stop at its next safe point.
    lost: bool = False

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

        extended = await self.client.eval(
            EXTEND_SCRIPT, 1, self.key, job_id, self.ttl_ms
        )
        return bool(extended)

    async def release(self, job_id: str) -> bool:
        """Delete the lock only while this job still owns it.

        The compare and the delete are one Lua script, so an expired lease
        re-acquired by another job can never be deleted by the old owner.
        """

        released = await self.client.eval(RELEASE_SCRIPT, 1, self.key, job_id)
        return bool(released)


async def _heartbeat(lock: GpuLock, job_id: str, interval_s: float) -> None:
    while True:
        await asyncio.sleep(interval_s)
        try:
            extended = await lock.extend(job_id)
        except Exception:  # noqa: BLE001 - a heartbeat failure must not crash the task
            lock.lost = True
            logger.exception(
                "could not extend GPU lock %s; stopping the heartbeat", lock.key
            )
            return
        if not extended:
            lock.lost = True
            logger.error(
                "lost GPU lock %s for job %s; another job owns it, no longer "
                "extending the lease",
                lock.key,
                job_id,
            )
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
    The lock is always released, including when the task body raises. If the
    heartbeat loses the lease it logs an error and sets ``lock.lost``; the body
    keeps running, so a body that can check should stop at the next safe point.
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
