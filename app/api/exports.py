"""Export routes.

The episode route exports confirmed labels; the show route writes the Dossier-
owned roster export bundle (roster mapping, thresholds, weights). Both only
validate the subject, create the durable job row and enqueue the registered
task; the worker calls the service that owns every file write.
"""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Body, status

from app.api.deps import (
    JobQueueDep,
    JobServiceDep,
    MatchServiceDep,
    RosterExportBundleServiceDep,
)
from app.api.schemas.errors import errors
from app.api.schemas.exports import RosterExportBundleRequest
from app.api.schemas.jobs import JobOut

router = APIRouter(tags=["exports"])


@router.post(
    "/api/episodes/{episode_id}/export",
    response_model=JobOut,
    status_code=status.HTTP_202_ACCEPTED,
    responses=errors(404, 409, 422),
)
async def export_episode(
    episode_id: UUID,
    service: MatchServiceDep,
    jobs: JobServiceDep,
    queue: JobQueueDep,
) -> JobOut:
    """Export confirmed labels to ``<episode>/labels/`` via the queue.

    Every cluster must be cleared first: a confirmed match with a person, an
    episode face track and a voiceprint. Otherwise the request is a 409 that
    names what is missing. Repeating the request returns the existing
    queued/running/succeeded job; a failed or cancelled export is reset so it
    can run again.
    """

    await service.require_episode(episode_id)
    await service.require_cleared(episode_id)
    params = {"episode_id": str(episode_id)}
    job = await jobs.create(
        "export_labels", episode_id=episode_id, params=params, rerun_succeeded=True
    )
    job = await jobs.enqueue(job, queue, params)
    return JobOut.model_validate(job)


@router.post(
    "/api/shows/{show_id}/export/roster-bundle",
    response_model=JobOut,
    status_code=status.HTTP_202_ACCEPTED,
    responses=errors(404, 409, 422),
)
async def export_show_roster_bundle(
    show_id: UUID,
    service: RosterExportBundleServiceDep,
    jobs: JobServiceDep,
    queue: JobQueueDep,
    payload: Annotated[RosterExportBundleRequest | None, Body()] = None,
) -> JobOut:
    """Write a Dossier roster export bundle (roster, thresholds, weights, manifest).

    The body is optional. Repeating an identical request reuses the job; a
    failed or cancelled one is reset so a re-export can run under the same id.
    Returns 409 when no person is exportable for ``roster_export`` consent.
    """

    await service.require_exportable(show_id)
    request = payload or RosterExportBundleRequest()
    params = {
        "show_id": str(show_id),
        "voice_model_id": (None if request.voice_model_id is None else str(request.voice_model_id)),
        "asd_model_id": (None if request.asd_model_id is None else str(request.asd_model_id)),
        "include_weights": request.include_weights,
    }
    job = await jobs.create("export_roster_bundle", params=params, rerun_succeeded=True)
    job = await jobs.enqueue(job, queue, params)
    return JobOut.model_validate(job)


__all__ = ["router"]
