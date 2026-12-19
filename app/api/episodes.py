"""Episode routes: CRUD, synchronous ingest and byte-range playback."""

from __future__ import annotations

import json
from typing import Annotated
from uuid import UUID

from fastapi import (
    APIRouter,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import Response

from app.api.deps import EpisodeServiceDep, JobServiceDep, MediaServiceDep
from app.api.responses import drop_implausible_range, file_response, store_file_response
from app.api.schemas.common import Page
from app.api.schemas.episodes import (
    EpisodeCreate,
    EpisodeDetailOut,
    EpisodeIngest,
    EpisodeOut,
    EpisodeSeasonUpdate,
    SourceKindUpdate,
    SourceOut,
)
from app.api.schemas.errors import errors
from app.api.schemas.jobs import JobOut
from app.core.enums import EpisodeStatus
from app.media.storage import UploadItem
from app.models.episode import Episode
from app.models.job import Job
from app.queue.client import JobQueue
from app.services.episode_dtos import episode_detail_dto, source_dto

router = APIRouter(tags=["episodes"])


@router.get(
    "/api/shows/{show_id}/episodes",
    response_model=Page[EpisodeOut],
    responses=errors(404, 422),
)
async def list_episodes(
    show_id: UUID,
    service: EpisodeServiceDep,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> Page[EpisodeOut]:
    result = await service.list_for_show(show_id, limit=limit, offset=offset)
    return Page(
        items=[EpisodeOut.from_dto(episode) for episode in result.items],
        total=result.total,
        limit=limit,
        offset=offset,
    )


@router.post(
    "/api/shows/{show_id}/episodes",
    response_model=EpisodeDetailOut,
    status_code=201,
    responses=errors(404, 409, 422),
)
async def create_episode(
    show_id: UUID,
    payload: EpisodeCreate,
    service: EpisodeServiceDep,
    jobs: JobServiceDep,
    request: Request,
) -> EpisodeDetailOut:
    episode = await service.create(show_id, payload.title, season_id=payload.season_id)
    await _enqueue_analysis(request, jobs, episode)
    return EpisodeDetailOut.from_dto(episode_detail_dto(episode))


@router.post(
    "/api/shows/{show_id}/episodes/upload",
    response_model=EpisodeDetailOut,
    status_code=201,
    responses=errors(404, 409, 422),
)
async def upload_episode(
    show_id: UUID,
    service: EpisodeServiceDep,
    jobs: JobServiceDep,
    request: Request,
    files: Annotated[list[UploadFile], File()],
    season_id: Annotated[UUID, Form()],
    title: Annotated[str, Form()] = "",
    paths: Annotated[str | None, Form()] = None,
) -> EpisodeDetailOut:
    """Upload a bundle from the browser.

    ``paths`` is a JSON array matching ``files`` one-for-one. It carries the
    browser's ``webkitRelativePath`` so a folder upload keeps its
    ``angles/``/``audio/`` layout on the server. When it is omitted the uploaded
    filenames are used.
    """

    relative_paths = _relative_paths(paths, files)
    uploads = [
        UploadItem(filename=relative, stream=file.file)
        for relative, file in zip(relative_paths, files, strict=True)
    ]
    try:
        episode, already_existed = await service.create_from_upload(
            show_id, title, uploads, season_id=season_id
        )
    finally:
        for file in files:
            await file.close()
    if not already_existed:
        await _enqueue_analysis(request, jobs, episode)
    return EpisodeDetailOut.from_dto(episode_detail_dto(episode), already_existed=already_existed)


@router.get(
    "/api/episodes/{episode_id}",
    response_model=EpisodeDetailOut,
    responses=errors(404, 422),
)
async def get_episode(episode_id: UUID, service: EpisodeServiceDep) -> EpisodeDetailOut:
    return EpisodeDetailOut.from_dto(await service.detail_view(episode_id))


@router.patch(
    "/api/episodes/{episode_id}/season",
    response_model=EpisodeDetailOut,
    responses=errors(404, 422),
)
async def move_episode_to_season(
    episode_id: UUID, payload: EpisodeSeasonUpdate, service: EpisodeServiceDep
) -> EpisodeDetailOut:
    """Assign the episode to a season of its show, or unassign it (null)."""

    episode = await service.move_to_season(episode_id, payload.season_id)
    return EpisodeDetailOut.from_dto(episode_detail_dto(episode))


@router.patch(
    "/api/episodes/{episode_id}/sources/{source_id}/kind",
    response_model=SourceOut,
    responses=errors(404, 422),
)
async def set_source_kind(
    episode_id: UUID,
    source_id: UUID,
    payload: SourceKindUpdate,
    service: EpisodeServiceDep,
) -> SourceOut:
    """Override the ingest mic/program-mix classification for one source."""

    source = await service.set_source_kind(episode_id, source_id, payload.kind)
    return SourceOut.from_dto(source_dto(source))


@router.delete(
    "/api/episodes/{episode_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    responses=errors(404, 422),
)
async def delete_episode(
    episode_id: UUID, service: EpisodeServiceDep, request: Request
) -> Response:
    """Hard-delete an episode and every object under its workspace prefix.

    Jobs are cancelled DB-first and aborted best-effort (the pool may be
    absent in tests without the lifespan, exactly like ``_enqueue_analysis``);
    the row is deleted last, after the bucket cleanup succeeds.
    """

    await service.delete(episode_id, queue=_job_queue(request))
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/api/episodes/{episode_id}/ingest",
    response_model=EpisodeDetailOut,
    responses=errors(404, 422),
)
async def ingest_episode(
    episode_id: UUID, payload: EpisodeIngest, service: EpisodeServiceDep
) -> EpisodeDetailOut:
    episode = await service.ingest(episode_id, rebuild=payload.rebuild_sources)
    return EpisodeDetailOut.from_dto(episode_detail_dto(episode))


@router.post(
    "/api/episodes/{episode_id}/analyze",
    response_model=JobOut,
    status_code=202,
    responses=errors(404, 409, 422, 503),
)
async def analyze_episode(
    episode_id: UUID,
    service: EpisodeServiceDep,
    jobs: JobServiceDep,
    request: Request,
) -> JobOut:
    """Run the automatic face, speaker and voiceprint analysis."""

    episode = await service.detail(episode_id)
    job = await _enqueue_analysis(request, jobs, episode, required=True)
    if job is None:  # pragma: no cover - required=True raises instead
        raise HTTPException(status_code=503, detail="the job queue is unavailable")
    return JobOut.model_validate(job)


@router.get(
    "/api/episodes/{episode_id}/media/{source_id}",
    responses=errors(404, 416, 422),
)
async def stream_source(
    episode_id: UUID,
    source_id: UUID,
    service: MediaServiceDep,
    request: Request,
) -> Response:
    handle = await service.resolve(episode_id, source_id)
    if handle.path is None and handle.store is not None and handle.key is not None:
        return await store_file_response(
            request,
            handle.store,
            handle.key,
            media_type=handle.content_type,
            size_bytes=handle.size,
            last_modified=handle.last_modified,
        )
    drop_implausible_range(request)
    assert handle.path is not None  # noqa: S101 - store handles returned above
    return file_response(handle.path, handle.content_type)


@router.head(
    "/api/episodes/{episode_id}/media/{source_id}",
    responses=errors(404, 422),
)
async def probe_source(
    episode_id: UUID,
    source_id: UUID,
    service: MediaServiceDep,
    request: Request,
) -> Response:
    handle = await service.resolve(episode_id, source_id)
    if handle.path is None and handle.store is not None and handle.key is not None:
        return await store_file_response(
            request,
            handle.store,
            handle.key,
            media_type=handle.content_type,
            size_bytes=handle.size,
            last_modified=handle.last_modified,
            header_only=True,
        )
    # Reuse FileResponse's header computation, but never run its body.
    assert handle.path is not None  # noqa: S101 - store handles returned above
    file = file_response(handle.path, handle.content_type)
    return Response(status_code=200, headers=dict(file.headers))


def _job_queue(request: Request) -> JobQueue | None:
    """The lifespan's arq pool as a queue, or None when there is no pool.

    Mirrors ``_enqueue_analysis``: API tests run without the lifespan, so the
    pool is absent and callers fall back to DB-only behaviour.
    """

    pool = getattr(request.app.state, "arq_pool", None)
    return JobQueue(pool) if pool is not None else None


async def _enqueue_analysis(
    request: Request,
    jobs: JobServiceDep,
    episode: Episode,
    *,
    required: bool = False,
) -> Job | None:
    """Queue the automatic analysis pipeline for a ready episode.

    The API tests use an ASGI transport without the lifespan, so there is no arq
    pool; in that case creation still succeeds and simply skips the background
    job. Production always has the pool.
    """

    if episode.status != EpisodeStatus.READY:
        return None
    pool = getattr(request.app.state, "arq_pool", None)
    if pool is None:
        if required:
            raise HTTPException(status_code=503, detail="the job queue is not available")
        return None
    # The root row is durable-only; create_analysis_chain enqueues stage
    # one and returns the root, so the 202 body is the root as before.
    return await jobs.create_analysis_chain(JobQueue(pool), episode.id)


def _relative_paths(paths: str | None, files: list[UploadFile]) -> list[str]:
    if paths is None or not paths.strip():
        return [file.filename or "" for file in files]
    try:
        decoded = json.loads(paths)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=422, detail="paths must be a JSON array") from exc
    if not isinstance(decoded, list) or not all(isinstance(item, str) for item in decoded):
        raise HTTPException(status_code=422, detail="paths must be a JSON array")
    if len(decoded) != len(files):
        raise HTTPException(status_code=422, detail="paths must match files one-for-one")
    return decoded
