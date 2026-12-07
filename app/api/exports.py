"""Episode-scoped label export route.

The route only validates the episode, creates the durable job row and enqueues
``export_labels``; the worker calls :class:`~app.services.matches.MatchService`.
"""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, status

from app.api.deps import JobQueueDep, JobServiceDep, MatchServiceDep
from app.api.schemas.jobs import JobOut

router = APIRouter(tags=["exports"])


@router.post(
    "/api/episodes/{episode_id}/export",
    response_model=JobOut,
    status_code=status.HTTP_202_ACCEPTED,
)
async def export_episode(
    episode_id: UUID,
    service: MatchServiceDep,
    jobs: JobServiceDep,
    queue: JobQueueDep,
) -> JobOut:
    """Export confirmed labels to ``<episode>/labels/`` via the queue.

    Repeating the request returns the existing queued/running/succeeded job;
    a failed or cancelled export is reset so it can run again.
    """

    await service.require_episode(episode_id)
    params = {"episode_id": str(episode_id)}
    job = await jobs.create("export_labels", episode_id=episode_id, params=params)
    if job.status == "queued":
        await queue.enqueue(
            kind=job.kind,
            queue=jobs.queue_for(job.kind),
            job_id=job.id,
            params=params,
        )
    return JobOut.model_validate(job)


__all__ = ["router"]
