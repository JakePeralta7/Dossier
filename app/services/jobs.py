"""Job use cases: idempotent creation, listing, cancellation and transitions.

The Postgres ``job`` row is the durable source of truth. arq's job id is the
row's UUID, so enqueue, cancel and status all address the same key. The worker
wrapper in :mod:`app.queue.settings` calls the ``mark_*`` methods from its
``finally`` path; tasks only report progress through :meth:`JobService.progress`.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from sqlalchemy.exc import IntegrityError

from app.config import settings
from app.core.exceptions import ConflictError
from app.models.job import Job
from app.queue.registry import TASK_REGISTRY, TaskSpec
from app.repositories.job import JobRepository
from app.services.base import BaseService, PageResult

ACTIVE_STATUSES = ("queued", "running")
TERMINAL_STATUSES = ("succeeded", "failed", "cancelled")
RETRYABLE_STATUSES = ("failed", "cancelled")
_MAX_MESSAGE = 4000


def _ensure_tasks() -> None:
    """Import the task modules for their registration side effects."""

    import app.queue.tasks  # noqa: F401  (populate TASK_REGISTRY)


def _registered_task(kind: str) -> TaskSpec:
    """Resolve a task kind, importing the task modules on first use.

    The API imports ``app.queue.tasks`` at startup; a service-only caller (a CLI
    or the smoke script) must not see an empty registry just because nothing
    imported the handlers yet. The import is local to avoid an import cycle
    (tasks import this module).
    """

    _ensure_tasks()
    return TASK_REGISTRY.get(kind)


def input_hash(episode_id: UUID | None, kind: str, config: Mapping[str, Any]) -> str:
    """Stable digest for idempotent enqueue.

    ``sort_keys`` and a fixed separator make the hash independent of mapping
    insertion order; ``default=str`` keeps values that are not JSON-native (for
    example a Path) deterministic enough for a retry.
    """

    payload = json.dumps(
        {
            "episode_id": str(episode_id) if episode_id is not None else None,
            "kind": kind,
            "config": dict(config),
        },
        sort_keys=True,
        separators=(",", ":"),
        default=str,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class JobService(BaseService):
    """Create, list, cancel and transition job rows."""

    # ------------------------------------------------------------------ create

    async def create(
        self,
        kind: str,
        *,
        episode_id: UUID | None = None,
        params: Mapping[str, Any] | None = None,
        rerun_succeeded: bool = False,
    ) -> Job:
        """Create or reuse the row for one input.

        An unknown ``kind`` raises :class:`UnknownRegistration`, which the API
        maps to 422. A queued/running/succeeded row is returned unchanged; a
        failed/cancelled row is reset to ``queued`` under the same id so the
        caller can enqueue it again without creating a duplicate.

        ``rerun_succeeded`` is for snapshot jobs such as label and Pensieve
        exports: asking again after the roster changed must produce a fresh run,
        not the stale ``succeeded`` row.
        """

        _registered_task(kind)  # validate before touching the database
        config = dict(params or {})
        digest = input_hash(episode_id, kind, config)
        jobs = self._uow.repo(JobRepository)

        existing = await jobs.by_input(episode_id, kind, digest)
        if existing is not None:
            return await self._reuse(
                jobs, existing, digest, rerun_succeeded=rerun_succeeded
            )

        try:
            async with self._uow.transaction():
                job = await jobs.add(
                    Job(
                        episode_id=episode_id,
                        kind=kind,
                        status="queued",
                        progress=0.0,
                        message="",
                        input_hash=digest,
                    )
                )
        except IntegrityError:
            # UnitOfWork.transaction() has already rolled back; the partial
            # unique index won the race, so return the winner.
            found = await jobs.by_input(episode_id, kind, digest)
            if found is None:
                raise
            return found
        return job

    async def _reuse(
        self,
        jobs: JobRepository,
        existing: Job,
        digest: str,
        *,
        rerun_succeeded: bool = False,
    ) -> Job:
        rerun = existing.status in RETRYABLE_STATUSES or (
            rerun_succeeded and existing.status == "succeeded"
        )
        if not rerun:
            return existing

        async with self._uow.transaction():
            reset = await jobs.transition(
                existing.id,
                from_statuses=(existing.status,),
                status="queued",
                progress=0.0,
                message="",
                input_hash=digest,
                started_at=None,
                finished_at=None,
            )
        if not reset:
            return existing
        fresh = await jobs.require(existing.id)
        await self._uow.session.refresh(fresh)
        return fresh

    # ------------------------------------------------------------------ read

    async def list_jobs(
        self,
        *,
        status: str | None = None,
        kind: str | None = None,
        episode_id: UUID | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> PageResult[Job]:
        jobs = self._uow.repo(JobRepository)
        return PageResult(
            items=await jobs.filtered(
                status=status,
                kind=kind,
                episode_id=episode_id,
                limit=limit,
                offset=offset,
            ),
            total=await jobs.count_filtered(
                status=status, kind=kind, episode_id=episode_id
            ),
        )

    async def detail(self, job_id: UUID) -> Job:
        return await self._uow.repo(JobRepository).require(job_id)

    async def recent(self, *, limit: int = 50) -> list[Job]:
        """Newest jobs of any status; the WebSocket's read-only feed."""

        return await self._uow.repo(JobRepository).list_recent(limit=limit)

    async def active(self) -> list[Job]:
        return await self._uow.repo(JobRepository).active()

    # ------------------------------------------------------------------ cancel

    async def cancel(self, job_id: UUID) -> Job:
        jobs = self._uow.repo(JobRepository)
        job = await jobs.require(job_id)
        if job.status not in ACTIVE_STATUSES:
            raise ConflictError(
                f"job {job_id} is {job.status}; only queued or running jobs can "
                "be cancelled"
            )

        async with self._uow.transaction():
            changed = await jobs.transition(
                job_id,
                from_statuses=ACTIVE_STATUSES,
                status="cancelled",
                message="cancelled",
                finished_at=_now(),
            )
        if not changed:
            raise ConflictError(f"job {job_id} changed state and cannot be cancelled")
        fresh = await jobs.require(job_id)
        await self._uow.session.refresh(fresh)
        return fresh

    # ------------------------------------------------------------------ transitions

    async def mark_running(self, job_id: UUID) -> bool:
        """queued -> running. A job cancelled before pickup stays cancelled."""

        jobs = self._uow.repo(JobRepository)
        async with self._uow.transaction():
            return await jobs.transition(
                job_id,
                from_statuses=("queued",),
                status="running",
                progress=0.0,
                message="",
                started_at=_now(),
                finished_at=None,
            )

    async def mark_succeeded(self, job_id: UUID) -> bool:
        jobs = self._uow.repo(JobRepository)
        async with self._uow.transaction():
            return await jobs.transition(
                job_id,
                from_statuses=("running",),
                status="succeeded",
                progress=1.0,
                message="",
                finished_at=_now(),
            )

    async def mark_failed(self, job_id: UUID, message: str) -> bool:
        jobs = self._uow.repo(JobRepository)
        async with self._uow.transaction():
            return await jobs.transition(
                job_id,
                from_statuses=ACTIVE_STATUSES,
                status="failed",
                message=message[:_MAX_MESSAGE],
                finished_at=_now(),
            )

    async def mark_cancelled(self, job_id: UUID) -> bool:
        jobs = self._uow.repo(JobRepository)
        async with self._uow.transaction():
            return await jobs.transition(
                job_id,
                from_statuses=ACTIVE_STATUSES,
                status="cancelled",
                message="cancelled",
                finished_at=_now(),
            )

    async def progress(self, job_id: UUID, progress: float, message: str = "") -> bool:
        """running-only progress update; a finished job is never resurrected."""

        jobs = self._uow.repo(JobRepository)
        async with self._uow.transaction():
            return await jobs.transition(
                job_id,
                from_statuses=("running",),
                progress=max(0.0, min(1.0, float(progress))),
                message=message[:_MAX_MESSAGE],
            )

    # ------------------------------------------------------------------ helpers

    def enqueue_kwargs(
        self, job: Job, params: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """Build the arq keyword arguments for one job.

        Episode-scoped tasks declare ``episode_id`` in their signature, but some
        callers (the generic ``POST /api/jobs`` route) only know the id on the
        job row. Injecting it here, generically, keeps every router free of
        per-kind argument tables and never overrides an explicit value.

        A task without an ``episode_id`` parameter is untouched, so kinds such
        as ``export_pensieve`` keep exactly the params their router built.
        """

        kwargs = dict(params or {})
        if job.episode_id is None or "episode_id" in kwargs:
            return kwargs

        _ensure_tasks()
        spec = TASK_REGISTRY.try_get(job.kind)
        if spec is None:
            return kwargs
        try:
            parameters = inspect.signature(spec.func).parameters
        except (TypeError, ValueError):  # pragma: no cover - builtins have no signature
            return kwargs
        if "episode_id" in parameters:
            kwargs["episode_id"] = str(job.episode_id)
        return kwargs

    @staticmethod
    def queue_for(kind: str) -> str:
        """The arq queue a kind is enqueued to (cancellation needs it too)."""

        _ensure_tasks()
        spec = TASK_REGISTRY.try_get(kind)
        return spec.queue if spec is not None else settings.queue_name


def _now() -> datetime:
    return datetime.now(UTC)


__all__ = [
    "ACTIVE_STATUSES",
    "JobService",
    "RETRYABLE_STATUSES",
    "TERMINAL_STATUSES",
    "input_hash",
]
