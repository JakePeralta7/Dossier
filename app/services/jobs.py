"""Job use cases: idempotent creation, listing, cancellation and transitions.

The Postgres ``job`` row is the durable source of truth. arq's job id is the
row's UUID, so enqueue, cancel and status all address the same key. The worker
wrapper in :mod:`app.queue.settings` calls the ``mark_*`` methods from its
``finally`` path; tasks only report progress through :meth:`JobService.progress`.
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Any
from uuid import UUID

from sqlalchemy.exc import IntegrityError

from app.config import settings
from app.core.exceptions import ConflictError
from app.models.job import Job
from app.repositories.episode import EpisodeRepository
from app.repositories.job import JobRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import BaseService, PageResult

if TYPE_CHECKING:
    from app.queue.client import JobQueue


from app.services.jobs_chain import JobsChain
from app.services.jobs_reconcile import JobsReconcile
from app.services.jobs_routing import JobsRouting
from app.services.jobs_validation import _MAX_MESSAGE as _MAX_MESSAGE
from app.services.jobs_validation import ACTIVE_STATUSES as ACTIVE_STATUSES
from app.services.jobs_validation import ANALYSIS_STAGES as ANALYSIS_STAGES
from app.services.jobs_validation import LIVE_ARQ_STATUSES as LIVE_ARQ_STATUSES
from app.services.jobs_validation import RERUN_SUCCEEDED_KINDS as RERUN_SUCCEEDED_KINDS
from app.services.jobs_validation import RETRYABLE_STATUSES as RETRYABLE_STATUSES
from app.services.jobs_validation import TERMINAL_STATUSES as TERMINAL_STATUSES
from app.services.jobs_validation import _now as _now
from app.services.jobs_validation import _validate_task_params as _validate_task_params
from app.services.jobs_validation import input_hash as input_hash
from app.services.jobs_validation import is_chain_root as is_chain_root
from app.services.task_catalog import TaskCatalog, TaskSpecView, default_task_catalog

logger = logging.getLogger("dossier.jobs")


class JobService(BaseService):
    """Create, list, cancel and transition job rows."""

    def __init__(self, uow: UnitOfWork, *, task_catalog: TaskCatalog | None = None) -> None:
        super().__init__(uow)
        self._catalog: TaskCatalog = (
            task_catalog if task_catalog is not None else default_task_catalog()
        )
        self._chain = JobsChain(self)
        self._reconcile = JobsReconcile(self)
        self._routing = JobsRouting(self)

    def task_spec(self, kind: str) -> TaskSpecView:
        return self._catalog.get(kind)

    def try_task_spec(self, kind: str) -> TaskSpecView | None:
        return self._catalog.try_get(kind)

    def queue_for_kind(self, kind: str) -> str:
        """queue_for using this service's catalog (static queue_for keeps the process one)."""

        return JobsRouting.queue_for(kind, _settings=settings, catalog=self._catalog)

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

        spec = self.task_spec(kind)  # validate before touching the database
        config = _validate_task_params(
            kind,
            spec,
            params if params is not None else {},
            episode_id=episode_id,
        )
        if episode_id is None:
            # Normalize params-style enqueues: callers that put the episode id
            # inside params (instead of the typed field) get the canonical
            # column attribution too, so episode-scoped queries find the job
            # and both styles dedupe to the same input hash. The stored
            # params drop the duplicate when the task declares the parameter;
            # enqueue re-injects it from the column.
            raw_episode_id = config.get("episode_id")
            if isinstance(raw_episode_id, str):
                try:
                    candidate = UUID(raw_episode_id)
                except ValueError:
                    candidate = None
                # The column is a foreign key: only adopt ids of episodes
                # that exist. Phantom ids keep the legacy params-only shape
                # instead of failing creation with an FK violation.
                if candidate is not None and (
                    await self._uow.repo(EpisodeRepository).get(candidate) is not None
                ):
                    episode_id = candidate
                    try:
                        declared = "episode_id" in inspect.signature(spec.func).parameters
                    except TypeError, ValueError:  # pragma: no cover
                        declared = False
                    if declared:
                        config.pop("episode_id", None)
        digest = input_hash(episode_id, kind, config)
        jobs = self._uow.repo(JobRepository)

        existing = await jobs.by_input(episode_id, kind, digest)
        if existing is not None:
            return await self._reuse(
                jobs,
                existing,
                digest,
                config,
                rerun_succeeded=rerun_succeeded,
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
                        params=config,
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
        config: dict[str, Any],
        *,
        rerun_succeeded: bool = False,
    ) -> Job:
        rerun = existing.status in RETRYABLE_STATUSES or (
            rerun_succeeded and existing.status == "succeeded"
        )
        if not rerun:
            # A legacy row may predate the params column (stored '{}' while its
            # digest already covers real params). The digest matched this
            # request, so healing the stored params is always consistent.
            if existing.params == config:
                return existing
            async with self._uow.transaction():
                healed = await jobs.transition(
                    existing.id,
                    from_statuses=(existing.status,),
                    params=config,
                )
            if not healed:
                return existing
            fresh = await jobs.require(existing.id)
            await self._uow.session.refresh(fresh)
            return fresh

        async with self._uow.transaction():
            reset = await jobs.transition(
                existing.id,
                from_statuses=(existing.status,),
                status="queued",
                progress=0.0,
                message="",
                input_hash=digest,
                params=config,
                enqueued_at=None,
                started_at=None,
                finished_at=None,
            )
        if not reset:
            return existing
        fresh = await jobs.require(existing.id)
        await self._uow.session.refresh(fresh)
        return fresh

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
            total=await jobs.count_filtered(status=status, kind=kind, episode_id=episode_id),
        )

    async def detail(self, job_id: UUID) -> Job:
        return await self._uow.repo(JobRepository).require(job_id)

    async def recent(self, *, limit: int = 50) -> list[Job]:
        """Newest jobs of any status; the WebSocket's read-only feed."""

        return await self._uow.repo(JobRepository).list_recent(limit=limit)

    async def active(self) -> list[Job]:
        return await self._uow.repo(JobRepository).active()

    async def _face_identity_available(self) -> bool:
        return await self._chain._face_identity_available()

    @staticmethod
    def _resolve_chain_stages(
        *, has_angles: bool, face_identity: bool, asd_enabled: bool
    ) -> list[str]:
        return JobsChain._resolve_chain_stages(
            has_angles=has_angles, face_identity=face_identity, asd_enabled=asd_enabled
        )

    async def create_analysis_chain(
        self,
        queue: JobQueue,
        episode_id: UUID,
        *,
        include_asd: bool | None = None,
    ) -> Job:
        return await self._chain.create_analysis_chain(queue, episode_id, include_asd=include_asd)

    async def enqueue_analysis_chain(
        self,
        queue: JobQueue,
        *,
        episode_id: UUID | None = None,
        params: Mapping[str, Any] | None = None,
    ) -> Job:
        return await self._chain.enqueue_analysis_chain(queue, episode_id=episode_id, params=params)

    async def resume_analysis_chain(self, queue: JobQueue, root_id: UUID) -> Job:
        return await self._chain.resume_analysis_chain(queue, root_id)

    @staticmethod
    def _resume_target(root: Job, rows: Sequence[Job]) -> tuple[int, str] | None:
        return JobsChain._resume_target(root, rows)

    async def _resume_failed_stage(self, root: Job, rows: Sequence[Job]) -> tuple[Job, Job] | None:
        return await self._chain._resume_failed_stage(root, rows)

    async def _ensure_chain_started(self, root: Job, queue: JobQueue) -> None:
        return await self._chain._ensure_chain_started(root, queue)

    async def _stage_row_for(self, root: Job, kind: str) -> Job:
        return await self._chain._stage_row_for(root, kind)

    async def _enqueue_stage_row(self, queue: JobQueue, stage: Job) -> Job:
        return await self._chain._enqueue_stage_row(queue, stage)

    async def advance_chain(
        self,
        queue: JobQueue,
        *,
        root: Job,
        finished: Job,
        failed: bool = False,
        error: str | None = None,
    ) -> Job:
        return await self._chain.advance_chain(
            queue, root=root, finished=finished, failed=failed, error=error
        )

    async def fail_chain(self, root: Job, stage: str, error: str) -> Job:
        return await self._chain.fail_chain(root, stage, error)

    async def _cancel_chain_children(self, root_id: UUID, queue: JobQueue | None) -> int:
        return await self._chain._cancel_chain_children(root_id, queue)

    async def _pump_chain_root(self, root: Job, queue: JobQueue, counts: dict[str, int]) -> None:
        return await self._chain._pump_chain_root(root, queue, counts)

    async def cancel(self, job_id: UUID, queue: JobQueue | None = None) -> Job:
        """Cancel one active row; for a chain root, cancel + abort its child.

        The root CAS is authoritative (the child stage's start-of-stage and
        advance checks refuse to resurrect a cancelled root). The child
        stage row is CAS-cancelled too and, when a queue is supplied,
        aborted via queue_for(child.kind); the root itself is never aborted
        because it holds no arq job. Without a queue the child row still
        cancels; abort stays the caller's job (episode deletion).
        """

        jobs = self._uow.repo(JobRepository)
        job = await jobs.require(job_id)
        if job.status not in ACTIVE_STATUSES:
            raise ConflictError(
                f"job {job_id} is {job.status}; only queued or running jobs can be cancelled"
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
        if is_chain_root(job):
            await self._cancel_chain_children(job_id, queue)
        fresh = await jobs.require(job_id)
        await self._uow.session.refresh(fresh)
        return fresh

    async def mark_running(self, job_id: UUID) -> bool:
        """queued -> running, or running -> running for an arq retry.

        A first attempt records ``started_at``. A retry keeps the original
        start time (it is the same run from the user's point of view) and only
        clears the transient fields. A job cancelled before pickup stays
        cancelled because neither source status matches.
        """

        jobs = self._uow.repo(JobRepository)
        async with self._uow.transaction():
            started = await jobs.transition(
                job_id,
                from_statuses=("queued",),
                status="running",
                progress=0.0,
                message="",
                started_at=_now(),
                finished_at=None,
            )
            if started:
                return True
            return await jobs.transition(
                job_id,
                from_statuses=("running",),
                status="running",
                progress=0.0,
                message="",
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

    async def reconcile_jobs(
        self,
        queue: JobQueue,
        *,
        stale_after_s: float = 300.0,
        now: datetime | None = None,
    ) -> dict[str, int]:
        return await self._reconcile.reconcile_jobs(queue, stale_after_s=stale_after_s, now=now)

    def _missing_required_params(self, job: Job) -> list[str]:
        return self._reconcile._missing_required_params(job)

    async def enqueue(
        self,
        job: Job,
        queue: JobQueue,
        params: Mapping[str, Any] | None = None,
    ) -> Job:
        return await self._routing.enqueue(job, queue, params)

    async def _stamp_enqueued(self, job_id: UUID) -> Job:
        return await self._routing._stamp_enqueued(job_id)

    def enqueue_kwargs(self, job: Job, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        return self._routing.enqueue_kwargs(job, params)

    @staticmethod
    def queue_for(kind: str) -> str:
        return JobsRouting.queue_for(kind, _settings=settings)


__all__ = [
    "ACTIVE_STATUSES",
    "ANALYSIS_STAGES",
    "JobService",
    "LIVE_ARQ_STATUSES",
    "RERUN_SUCCEEDED_KINDS",
    "RETRYABLE_STATUSES",
    "TERMINAL_STATUSES",
    "input_hash",
    "is_chain_root",
]
