"""Episode routes: CRUD, synchronous ingest and byte-range playback."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import Response, StreamingResponse

from app.api.deps import EpisodeServiceDep, MediaServiceDep
from app.api.schemas.common import Page
from app.api.schemas.episodes import (
    EpisodeCreate,
    EpisodeDetailOut,
    EpisodeIngest,
    EpisodeOut,
)
from app.media.range import RangeNotSatisfiable, parse_range
from app.media.storage import UploadItem

router = APIRouter(tags=["episodes"])

_READ_CHUNK = 64 * 1024


@router.get("/api/shows/{show_id}/episodes", response_model=Page[EpisodeOut])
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
    "/api/shows/{show_id}/episodes", response_model=EpisodeDetailOut, status_code=201
)
async def create_episode(
    show_id: UUID, payload: EpisodeCreate, service: EpisodeServiceDep
) -> EpisodeDetailOut:
    episode = await service.create(
        show_id, payload.title, source_path=payload.source_path
    )
    return EpisodeDetailOut.model_validate(episode)


@router.post(
    "/api/shows/{show_id}/episodes/upload",
    response_model=EpisodeDetailOut,
    status_code=201,
)
async def upload_episode(
    show_id: UUID,
    service: EpisodeServiceDep,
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
    return EpisodeDetailOut.model_validate(episode)


@router.get("/api/episodes/{episode_id}", response_model=EpisodeDetailOut)
async def get_episode(
    episode_id: UUID, service: EpisodeServiceDep
) -> EpisodeDetailOut:
    episode = await service.detail(episode_id)
    return EpisodeDetailOut.model_validate(episode)


@router.post("/api/episodes/{episode_id}/ingest", response_model=EpisodeDetailOut)
async def ingest_episode(
    episode_id: UUID, payload: EpisodeIngest, service: EpisodeServiceDep
) -> EpisodeDetailOut:
    episode = await service.ingest(episode_id, source_path=payload.source_path)
    return EpisodeDetailOut.model_validate(episode)


@router.get("/api/episodes/{episode_id}/media/{source_id}")
async def stream_source(
    episode_id: UUID,
    source_id: UUID,
    service: MediaServiceDep,
    request: Request,
) -> Response:
    handle = await service.resolve(episode_id, source_id)
    try:
        window = parse_range(request.headers.get("range"), handle.size)
    except RangeNotSatisfiable:
        return Response(
            status_code=416,
            headers={
                "Accept-Ranges": "bytes",
                "Content-Range": f"bytes */{handle.size}",
            },
        )

    if window is None:
        return StreamingResponse(
            _read_file(handle.path, 0, handle.size),
            status_code=200,
            media_type=handle.content_type,
            headers={
                "Accept-Ranges": "bytes",
                "Content-Length": str(handle.size),
            },
        )

    return StreamingResponse(
        _read_file(handle.path, window.start, window.length),
        status_code=206,
        media_type=handle.content_type,
        headers={
            "Accept-Ranges": "bytes",
            "Content-Length": str(window.length),
            "Content-Range": (
                f"bytes {window.start}-{window.end}/{handle.size}"
            ),
        },
    )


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


def _read_file(path: Path, start: int, length: int) -> Iterator[bytes]:
    """Yield a byte window; Starlette runs a sync iterator in a worker thread."""

    remaining = length
    with path.open("rb") as handle:
        handle.seek(start)
        while remaining > 0:
            chunk = handle.read(min(_READ_CHUNK, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk
