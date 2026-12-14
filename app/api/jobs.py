"""Job routes: enqueue a registered task, list, inspect and cancel.

Routers never touch repositories or sessions. The service owns the idempotent
row, and :class:`~app.queue.client.JobQueue` owns arq enqueue/abort.
"""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query, status

from app.api.deps import JobQueueDep, JobServiceDep
from app.api.schemas.common import Page
from app.api.schemas.errors import errors
from app.api.schemas.jobs import JobCreate, JobOut, JobStatus
from app.services.jobs import RERUN_SUCCEEDED_KINDS, is_chain_root

router = APIRouter(tags=["jobs"])


@router.post(
    "/api/jobs",
    response_model=JobOut,
    status_code=status.HTTP_202_ACCEPTED,
    responses=errors(409, 422),
)
async def enqueue_job(
    payload: JobCreate,
    service: JobServiceDep,
    queue: JobQueueDep,
) -> JobOut:
    """Create (or reuse) the job row and enqueue it when it is queued.

    An unknown ``kind`` raises ``UnknownRegistration`` and becomes a 422 before
    anything is written. Repeating an identical request returns the existing
    job; a failed/cancelled row is reset to queued under the same id.
    """

    if payload.kind == "analyze_episode":
        # The root is a durable row only (never arq-enqueued); the service
        # special-case validates params and creates the chain + stage one.
        # While a root is active this returns it unchanged (no duplicate
        # chain); after success a new root is created; a failed root is
        # resumed in place from its failed stage (same root id).
        root = await service.enqueue_analysis_chain(
            queue, episode_id=payload.episode_id, params=payload.params
        )
        return JobOut.model_validate(root)
    job = await service.create(
        payload.kind,
        episode_id=payload.episode_id,
        params=payload.params,
        # An explicit action, not a cached result: a second request must run it
        # again instead of returning the succeeded row.
        rerun_succeeded=payload.kind in RERUN_SUCCEEDED_KINDS,
    )
    job = await service.enqueue(job, queue, payload.params)
    return JobOut.model_validate(job)


@router.get("/api/jobs", response_model=Page[JobOut], responses=errors(422))
async def list_jobs(
    service: JobServiceDep,
    job_status: Annotated[JobStatus | None, Query(alias="status")] = None,
    kind: Annotated[str | None, Query(max_length=100)] = None,
    episode_id: UUID | None = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> Page[JobOut]:
    result = await service.list_jobs(
        status=job_status,
        kind=kind,
        episode_id=episode_id,
        limit=limit,
        offset=offset,
    )
    return Page(
        items=[JobOut.model_validate(job) for job in result.items],
        total=result.total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/api/jobs/{job_id}", response_model=JobOut, responses=errors(404, 422)
)
async def get_job(job_id: UUID, service: JobServiceDep) -> JobOut:
    return JobOut.model_validate(await service.detail(job_id))


@router.post(
    "/api/jobs/{job_id}/cancel",
    response_model=JobOut,
    responses=errors(404, 409, 422),
)
async def cancel_job(
    job_id: UUID, service: JobServiceDep, queue: JobQueueDep
) -> JobOut:
    """Mark the row cancelled first, then ask arq to abort (best effort)."""

    job = await service.cancel(job_id, queue)
    if not is_chain_root(job):
        # A chain root holds no arq job (the service already aborted its
        # active child); every other row aborts under its own id.
        await queue.abort(job_id=job.id, queue=service.queue_for(job.kind))
    return JobOut.model_validate(job)


__all__ = ["router"]
