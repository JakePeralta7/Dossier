"""Face-track and speaker-turn routes.

Thin transport only: the service owns episode authorisation, pagination and the
thumbnail lookup. The API image never decodes a frame, so a missing thumbnail is
a 404 rather than something this process generates.
"""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query
from fastapi.responses import FileResponse

from app.api.deps import TrackServiceDep
from app.api.schemas.common import Page
from app.api.schemas.errors import errors
from app.api.schemas.tracks import FaceTrackOut, SpeakerTurnOut

router = APIRouter(tags=["tracks"])


@router.get(
    "/api/episodes/{episode_id}/tracks",
    response_model=Page[FaceTrackOut],
    responses=errors(404, 422),
)
async def list_tracks(
    episode_id: UUID,
    service: TrackServiceDep,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> Page[FaceTrackOut]:
    result = await service.list_tracks(episode_id, limit=limit, offset=offset)
    return Page(
        items=[FaceTrackOut.model_validate(track) for track in result.items],
        total=result.total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/api/episodes/{episode_id}/turns",
    response_model=Page[SpeakerTurnOut],
    responses=errors(404, 422),
)
async def list_turns(
    episode_id: UUID,
    service: TrackServiceDep,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> Page[SpeakerTurnOut]:
    result = await service.list_turns(episode_id, limit=limit, offset=offset)
    return Page(
        items=[SpeakerTurnOut.model_validate(turn) for turn in result.items],
        total=result.total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/api/face-tracks/{track_id}/thumb",
    response_class=FileResponse,
    responses={200: {"content": {"image/jpeg": {}}}, **errors(404, 422)},
)
async def face_track_thumb(track_id: UUID, service: TrackServiceDep) -> FileResponse:
    path = await service.thumbnail_path(track_id)
    return FileResponse(
        path,
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=300"},
    )


__all__ = ["router"]
