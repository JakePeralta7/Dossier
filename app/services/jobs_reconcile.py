"""Reconcile sweep for JobService.

Stage collaborator of the JobService facade (app.services.jobs).
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import TYPE_CHECKING
from uuid import UUID

from app.models.job import Job
from app.repositories.job import JobRepository
from app.repositories.unit_of_work import UnitOfWork

if TYPE_CHECKING:
    from app.queue.client import JobQueue
    from app.services.jobs_chain import JobsChain
    from app.services.jobs_routing import JobsRouting
    from app.services.task_catalog import TaskCatalog


from app.services.jobs_validation import (
    LIVE_ARQ_STATUSES,
    TERMINAL_STATUSES,
    _chain_job_id,
    _now,
    is_chain_root,
)

logger = logging.getLogger("dossier.jobs")


class JobsReconcile:
    """Stage collaborator of JobService."""

    def __init__(
        self,
        uow: UnitOfWork,
        *,
        chain: JobsChain,
        routing: JobsRouting,
        catalog: TaskCatalog,
        mark_failed: Callable[[UUID, str], Awaitable[bool]],
    ) -> None:
        self._uow = uow
        self._chain = chain
        self._routing = routing
        self._catalog = catalog
        self._mark_failed = mark_failed

    async def reconcile_jobs(
        self,
        queue: JobQueue,
        *,
        stale_after_s: float = 300.0,
        now: datetime | None = None,
    ) -> dict[str, int]:
        """Repair active rows that no arq job backs.

        A row is only touched by a compare-and-set transition, so running the
        reconciler twice (or two at once) is safe: the second pass finds either
        nothing stale, a live arq job, or a row that already left the active
        set. A stale ``queued`` row with a live arq job is left alone; one with
        no arq job is re-enqueued through :meth:`enqueue`, or marked ``failed``
        with a ``reconciler:`` message when that cannot succeed. A stale
        ``queued`` row whose only arq trace is a stranded in-progress key
        is discarded and re-enqueued; a stale ``running`` row in the same
        state on an idle queue is CAS-reset to ``queued``, discarded and
        re-enqueued. A ``running`` row whose arq job is gone
        (``not_found``/``complete``) is marked failed.
        """

        clock = now or _now()
        jobs = self._uow.repo(JobRepository)
        counts = {
            "queued_seen": 0,
            "reenqueued": 0,
            "queued_failed": 0,
            "running_failed": 0,
            "skipped": 0,
            "chain_pumped": 0,
            "chain_failed": 0,
            "chain_cancelled": 0,
        }

        for job in await jobs.active():
            if is_chain_root(job):
                # Roots are durable rows only: the generic queued/running
                # repair below would resurrect a phantom arq job (or fail a
                # healthy running root). The pump owns roots instead.
                try:
                    await self._chain._pump_chain_root(job, queue, counts)
                except Exception:  # noqa: BLE001 - one bad chain must not stop the sweep
                    logger.warning(
                        "chain pump failed for root %s; next sweep retries",
                        job.id,
                        exc_info=True,
                    )
                continue
            root_id = _chain_job_id(job)
            if root_id is not None:
                root = await jobs.get(root_id)
                if root is not None and is_chain_root(root) and root.status in TERMINAL_STATUSES:
                    # Stage of a terminal root (cancel raced child creation):
                    # cancel the child row instead of running proscribed work.
                    counts["chain_cancelled"] += await self._chain._cancel_chain_children(
                        root_id, queue
                    )
                    continue
            queue_name = self._routing.queue_for_kind(job.kind)
            if job.status == "queued":
                anchor = job.enqueued_at or job.created_at
                if (clock - anchor).total_seconds() < stale_after_s:
                    continue
                counts["queued_seen"] += 1
                state = await queue.status(job_id=job.id, queue=queue_name)
                if state in LIVE_ARQ_STATUSES and state != "in_progress":
                    counts["skipped"] += 1
                    continue
                missing = self._missing_required_params(job)
                if missing:
                    # The row does not store task params, so re-enqueueing
                    # would only make the worker fail on a TypeError.
                    counts["queued_failed"] += 1
                    await self._mark_failed(
                        job.id,
                        "reconciler: cannot reconstruct parameters for "
                        f"{job.kind}: {', '.join(missing)}",
                    )
                    continue
                if state == "in_progress":
                    # Row is queued in Postgres, so no live incarnation
                    # holds this id: the in-progress key is stranded.
                    await queue.discard(job_id=job.id, queue=queue_name)
                try:
                    updated = await self._routing.enqueue(job, queue)
                except Exception as exc:  # noqa: BLE001 - a bad row must not stop the sweep
                    counts["queued_failed"] += 1
                    await self._mark_failed(job.id, f"reconciler: could not re-enqueue: {exc}")
                    continue
                if updated.status == "queued":
                    counts["reenqueued"] += 1
                else:
                    # Cancelled or otherwise moved while we were enqueueing.
                    counts["skipped"] += 1
            elif job.status == "running":
                state = await queue.status(job_id=job.id, queue=queue_name)
                if state in ("not_found", "complete"):
                    if await self._mark_failed(job.id, "reconciler: no live arq job"):
                        counts["running_failed"] += 1
                    else:
                        counts["skipped"] += 1
                elif state == "in_progress":
                    # Stranded key repair: arq reports in_progress from the
                    # mere existence of the in-progress key, even when the
                    # worker that set it is long gone. A stale running row
                    # on an idle (or silent) queue has no live incarnation:
                    # CAS it back to queued, discard the stale keys, and
                    # enqueue fresh under the same id.
                    anchor = job.started_at or job.enqueued_at or job.created_at
                    if (clock - anchor).total_seconds() < stale_after_s:
                        continue
                    ongoing = await queue.queue_ongoing(queue_name)
                    if ongoing is not None and ongoing != 0:
                        continue
                    missing = self._missing_required_params(job)
                    if missing:
                        if await self._mark_failed(
                            job.id,
                            "reconciler: cannot reconstruct parameters for "
                            f"{job.kind}: {', '.join(missing)}",
                        ):
                            counts["running_failed"] += 1
                        else:
                            counts["skipped"] += 1
                        continue
                    async with self._uow.transaction():
                        reset = await jobs.transition(
                            job.id,
                            from_statuses=("running",),
                            status="queued",
                            started_at=None,
                            enqueued_at=None,
                            progress=0.0,
                            message="reconciler: worker lost; requeued",
                        )
                    if not reset:
                        counts["skipped"] += 1
                        continue
                    await queue.discard(job_id=job.id, queue=queue_name)
                    fresh = await jobs.require(job.id)
                    await self._uow.session.refresh(fresh)
                    try:
                        updated = await self._routing.enqueue(fresh, queue)
                    except Exception as exc:  # noqa: BLE001 - a bad row must not stop the sweep
                        counts["queued_failed"] += 1
                        await self._mark_failed(job.id, f"reconciler: could not re-enqueue: {exc}")
                        continue
                    if updated.status == "queued":
                        counts["reenqueued"] += 1
                    else:
                        counts["skipped"] += 1
        return counts

    def _missing_required_params(self, job: Job) -> list[str]:
        """Required task parameters this row cannot reconstruct.

        New rows store their params, so this is the backstop for a legacy row
        (``params = {}``) or a task that gained a required parameter after the
        row was written. The reconciler reports these instead of enqueuing a
        job the worker would reject with a ``TypeError`` on every attempt.
        """

        spec = self._catalog.try_get(job.kind)
        if spec is None:
            return []
        try:
            parameters = inspect.signature(spec.func).parameters
        except TypeError, ValueError:  # pragma: no cover - builtins have no signature
            return []
        supplied = self._routing.enqueue_kwargs(job)
        missing: list[str] = []
        for name, parameter in parameters.items():
            if name == "ctx":
                continue
            if parameter.kind in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ):
                continue
            if parameter.default is not inspect.Parameter.empty:
                continue
            if name not in supplied:
                missing.append(name)
        return missing
