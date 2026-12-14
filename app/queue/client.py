"""Thin adapter over the arq pool.

The API, the worker and the tests all talk to :class:`JobQueue`, so the arq
0.28 details (``_job_id``, ``_queue_name``, ``Job.abort``) stay in one place.
An API process creates the pool in the FastAPI lifespan; a worker uses arq's own
pool from ``ctx["redis"]``.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from typing import Any
from uuid import UUID

from arq.connections import ArqRedis
from arq.constants import (
    abort_jobs_ss,
    health_check_key_suffix,
    in_progress_key_prefix,
    job_key_prefix,
    result_key_prefix,
)
from arq.jobs import Job, ResultNotFound

from app.config import settings

logger = logging.getLogger("dossier.queue")


class JobQueue:
    """Enqueue and abort arq jobs addressable by the Postgres job UUID."""

    def __init__(self, pool: ArqRedis) -> None:
        self._pool = pool

    async def enqueue(
        self,
        *,
        kind: str,
        queue: str,
        job_id: UUID,
        params: Mapping[str, Any] | None = None,
    ) -> bool:
        """Enqueue one job. ``False`` means arq already knew this id."""

        kwargs = dict(params or {})
        # A cancelled run leaves its id in arq's abort set, and the worker
        # aborts the *next* run of that id before it starts. The Postgres row
        # is queued again here, so a marker from an earlier cancel is stale by
        # definition and is cleared first; otherwise a cancel followed by a
        # re-run (or a reconciler retry) silently burns the new attempt.
        await self._pool.zrem(abort_jobs_ss, str(job_id))
        # arq 0.28 renamed the queue keyword to ``_queue_name`` (it was
        # ``_queue`` in older releases); passing ``_queue`` is silently treated
        # as a task argument, so this is the one deviation worth documenting.
        job = await self._pool.enqueue_job(
            kind,
            _job_id=str(job_id),
            _queue_name=queue,
            **kwargs,
        )
        return job is not None

    async def status(self, *, job_id: UUID, queue: str) -> str:
        """The arq job status for one row id: deferred/queued/in_progress/complete/not_found.

        ``enqueue_job`` returns ``None`` both when an identical job is already
        queued and when a finished job's key was deleted; the status probe tells
        those apart so a caller never reports a live job as gone (or vice versa).
        """

        state = await Job(str(job_id), self._pool, _queue_name=queue).status()
        return state.value

    async def abort(self, *, job_id: UUID, queue: str) -> bool:
        """Best-effort abort; the Postgres row is already ``cancelled``.

        ``Job.abort`` waits for the result and needs a bounded timeout: without a
        worker (or after a result-less job vanished) it would poll forever.
        """

        try:
            return await Job(
                str(job_id), self._pool, _queue_name=queue
            ).abort(timeout=settings.job_cancel_timeout_s)
        except (TimeoutError, ResultNotFound):
            return False
        except Exception:  # noqa: BLE001 - cancel is durable; abort is best effort
            logger.warning("arq abort failed for job %s", job_id, exc_info=True)
            return False


    async def discard(self, *, job_id: UUID, queue: str) -> None:
        """Forget every arq trace of one job id on one queue.

        A stale ``arq:job``/``arq:result``/``arq:in-progress`` key (or a
        leftover queue/abort zset entry) makes ``enqueue_job`` return
        ``None`` and ``Job.status()`` report ``in_progress`` forever, so a
        stranded row can never be re-enqueued under the same id until the
        keys are gone. Callers only discard when the Postgres row proves
        no live incarnation should hold the id.
        """

        job_key = str(job_id)
        await self._pool.delete(
            job_key_prefix + job_key,
            result_key_prefix + job_key,
            in_progress_key_prefix + job_key,
        )
        await self._pool.zrem(abort_jobs_ss, job_key)
        await self._pool.zrem(queue, job_key)

    async def queue_ongoing(self, queue: str) -> int | None:
        """Jobs the queue's worker reports running, or ``None`` if unknown.

        Reads the arq health-check string (``j_ongoing=N``); a missing or
        unparseable key means no worker has reported recently, which
        callers treat like an idle queue.
        """

        raw = await self._pool.get(f"{queue}{health_check_key_suffix}")
        if raw is None:
            return None
        text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
        match = re.search(r"j_ongoing=(\d+)", text)
        return int(match.group(1)) if match else None


__all__ = ["JobQueue"]
