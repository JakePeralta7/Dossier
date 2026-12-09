"""Episode routes: CRUD, synchronous ingest and byte-range playback."""

from __future__ import annotations

import json
import re
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response
from starlette.datastructures import MutableHeaders
from starlette.types import Message, Receive, Scope, Send

from app.api.deps import EpisodeServiceDep, JobServiceDep, MediaServiceDep
from app.api.schemas.common import Page
from app.api.schemas.episodes import (
    EpisodeCreate,
    EpisodeDetailOut,
    EpisodeIngest,
    EpisodeOut,
)
from app.api.schemas.errors import errors
from app.api.schemas.jobs import JobOut
from app.media.storage import UploadItem
from app.models.episode import Episode
from app.models.job import Job
from app.queue.client import JobQueue
from app.services.media import MediaHandle

router = APIRouter(tags=["episodes"])

# Only gate obviously malformed ``Range`` values: Starlette's FileResponse owns
# the real parsing (clamping, 206/416) but answers a syntactically broken header
# with 400, while HTTP allows ignoring it. Multi-range headers are dropped too:
# FileResponse answers a multi-range whose parts are not all satisfiable with
# 416, and the contract accepts a plain 200 for multi-range playback.
_PLAUSIBLE_RANGE = re.compile(r"\s*bytes=\s*(?:\d+-\d*|-\d+)\s*", re.IGNORECASE)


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
        items=[EpisodeOut.model_validate(episode) for episode in result.items],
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
    episode = await service.create(
        show_id,
        payload.title,
        source_path=payload.source_path,
        storage_root=payload.storage_root,
    )
    await _enqueue_analysis(request, jobs, episode)
    return EpisodeDetailOut.model_validate(episode)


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
        episode = await service.create_from_upload(show_id, title, uploads)
    finally:
        for file in files:
            await file.close()
    await _enqueue_analysis(request, jobs, episode)
    return EpisodeDetailOut.model_validate(episode)


@router.get(
    "/api/episodes/{episode_id}",
    response_model=EpisodeDetailOut,
    responses=errors(404, 422),
)
async def get_episode(
    episode_id: UUID, service: EpisodeServiceDep
) -> EpisodeDetailOut:
    episode = await service.detail(episode_id)
    return EpisodeDetailOut.model_validate(episode)


@router.post(
    "/api/episodes/{episode_id}/ingest",
    response_model=EpisodeDetailOut,
    responses=errors(404, 422),
)
async def ingest_episode(
    episode_id: UUID, payload: EpisodeIngest, service: EpisodeServiceDep
) -> EpisodeDetailOut:
    episode = await service.ingest(episode_id, source_path=payload.source_path)
    return EpisodeDetailOut.model_validate(episode)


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
    _drop_implausible_range(request)
    return _file_response(handle)


@router.head(
    "/api/episodes/{episode_id}/media/{source_id}",
    responses=errors(404, 422),
)
async def probe_source(
    episode_id: UUID,
    source_id: UUID,
    service: MediaServiceDep,
) -> Response:
    handle = await service.resolve(episode_id, source_id)
    # Reuse FileResponse's header computation, but never run its body.
    file = _file_response(handle)
    return Response(status_code=200, headers=dict(file.headers))


class MediaFileResponse(FileResponse):
    """A ``FileResponse`` whose 416 keeps the API's JSON error envelope.

    Starlette answers an unsatisfiable ``Range`` with an empty text body. The
    error contract says every failure is :class:`ErrorOut`, so the ASGI
    messages are intercepted: a 416 start is held back and re-sent with the
    JSON payload, preserving its ``Content-Range`` header.
    """

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await super().__call__(scope, receive, send)
            return

        held: Message | None = None

        async def send_with_envelope(message: Message) -> None:
            nonlocal held
            if message["type"] == "http.response.start":
                if message["status"] == 416:
                    held = message
                    return
                await send(message)
                return
            if held is None:
                await send(message)
                return
            headers = MutableHeaders(raw=list(held["headers"]))
            body = json.dumps(
                {
                    "code": "RangeNotSatisfiable",
                    "detail": "requested byte range not satisfiable",
                }
            ).encode()
            headers["content-type"] = "application/json"
            headers["content-length"] = str(len(body))
            await send(
                {"type": "http.response.start", "status": 416, "headers": headers.raw}
            )
            await send({"type": "http.response.body", "body": body, "more_body": False})
            held = None

        await super().__call__(scope, receive, send_with_envelope)


def _file_response(handle: MediaHandle) -> FileResponse:
    return MediaFileResponse(
        handle.path,
        media_type=handle.content_type,
        stat_result=handle.path.stat(),
        headers={"Content-Disposition": "inline"},
    )


def _drop_implausible_range(request: Request) -> None:
    """Hide a malformed or multi-range ``Range`` header so FileResponse ignores it (200)."""

    value = request.headers.get("range")
    if value is None or ("," not in value and _PLAUSIBLE_RANGE.fullmatch(value)):
        return
    request.scope["headers"] = [
        (name, header)
        for name, header in request.scope["headers"]
        if name.lower() != b"range"
    ]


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

    if episode.status != "ready":
        return None
    pool = getattr(request.app.state, "arq_pool", None)
    if pool is None:
        if required:
            raise HTTPException(
                status_code=503, detail="the job queue is not available"
            )
        return None
    job = await jobs.create(
        "analyze_episode", episode_id=episode.id, rerun_succeeded=True
    )
    return await jobs.enqueue(job, JobQueue(pool))


def _relative_paths(paths: str | None, files: list[UploadFile]) -> list[str]:
    if paths is None or not paths.strip():
        return [file.filename or "" for file in files]
    try:
        decoded = json.loads(paths)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=422, detail="paths must be a JSON array") from exc
    if not isinstance(decoded, list) or not all(
        isinstance(item, str) for item in decoded
    ):
        raise HTTPException(status_code=422, detail="paths must be a JSON array")
    if len(decoded) != len(files):
        raise HTTPException(
            status_code=422, detail="paths must match files one-for-one"
        )
    return decoded
