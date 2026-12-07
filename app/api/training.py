"""Training/eval run routes.

The router validates transport shapes, delegates the atomic model+job creation
to :class:`~app.services.models.TrainingRunService`, and enqueues the run to the
``train`` queue after the transaction commits. The train worker owns evaluation
and writes ``model.metrics``.
"""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query, status

from app.api.deps import JobQueueDep, JobServiceDep, TrainingRunServiceDep
from app.api.schemas.common import Page
from app.api.schemas.jobs import JobOut
from app.api.schemas.models import (
    ModelKind,
    ModelOut,
    TrainingRunCreate,
    TrainingRunOut,
)

router = APIRouter(tags=["training"])


@router.post(
    "/api/training/runs",
    response_model=TrainingRunOut,
    status_code=status.HTTP_202_ACCEPTED,
)
async def create_training_run(
    payload: TrainingRunCreate,
    service: TrainingRunServiceDep,
    jobs: JobServiceDep,
    queue: JobQueueDep,
) -> TrainingRunOut:
    """Create/reuse the model and job, then enqueue the run.

    Repeating an identical request returns the same model and job. A
    failed/cancelled run is reset to queued under the same id and enqueued
    again.
    """

    run = await service.create_run(
        kind=payload.kind,
        name=payload.name,
        version=payload.version,
        task=payload.task,
        episode_id=payload.episode_id,
        params=payload.params,
    )
    if run.job.status == "queued":
        await queue.enqueue(
            kind=run.job.kind,
            queue=service.queue_for(run.job.kind),
            job_id=run.job.id,
            params=jobs.enqueue_kwargs(run.job, run.task_params),
        )
    return TrainingRunOut(
        model=ModelOut.model_validate(run.model),
        job=JobOut.model_validate(run.job),
    )


@router.get("/api/training/runs", response_model=Page[ModelOut])
async def list_training_runs(
    service: TrainingRunServiceDep,
    kind: Annotated[ModelKind | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> Page[ModelOut]:
    result = await service.list_runs(kind=kind, limit=limit, offset=offset)
    return Page(
        items=[ModelOut.model_validate(model) for model in result.items],
        total=result.total,
        limit=limit,
        offset=offset,
    )


@router.get("/api/training/runs/{run_id}", response_model=ModelOut)
async def get_training_run(run_id: UUID, service: TrainingRunServiceDep) -> ModelOut:
    return ModelOut.model_validate(await service.detail(run_id))


__all__ = ["router"]
