"""Face-track and speaker-turn routes.

Thin transport only: the service owns episode authorisation, pagination and the
thumbnail lookup. The API image never decodes a frame, so a missing thumbnail is
a 404 rather than something this process generates.
"""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query, Request
from fastapi.responses import FileResponse, Response

from app.api.deps import TrackServiceDep
from app.api.responses import drop_implausible_range, file_response, store_file_response
from app.api.schemas.common import Page
from app.api.schemas.errors import errors
from app.api.schemas.tracks import (
    EvidenceCandidateOut,
    FaceTrackOut,
    SpeakerAuditOut,
    SpeakerOverrideRequest,
    SpeakerResolutionOut,
    SpeakerTurnOut,
    TranscriptOut,
    TurnSpeakerOverrideOut,
    UnattributedTurnOut,
)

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
        items=[SpeakerTurnOut(**item) for item in result.items],
        total=result.total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/api/episodes/{episode_id}/speaker-audit",
    response_model=Page[SpeakerAuditOut],
    responses=errors(404, 422),
)
async def list_speaker_audit(
    episode_id: UUID,
    service: TrackServiceDep,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> Page[SpeakerAuditOut]:
    result = await service.list_speaker_audit(episode_id, limit=limit, offset=offset)
    return Page(
        items=[SpeakerAuditOut(**item) for item in result.items],
        total=result.total,
        limit=limit,
        offset=offset,
    )


@router.post(
    "/api/episodes/{episode_id}/speaker-resolution",
    response_model=SpeakerResolutionOut,
    responses=errors(404, 422),
)
async def resolve_speakers(
    episode_id: UUID, service: TrackServiceDep
) -> SpeakerResolutionOut:
    outcome = await service.resolve_speaker_turns(episode_id)
    return SpeakerResolutionOut(
        episode_id=episode_id,
        run_id=outcome.run_id,
        total_turns=outcome.total_turns,
        attributed=outcome.total_turns - outcome.unattributed,
        unattributed=outcome.unattributed,
        by_kind=outcome.by_kind,
    )


@router.get(
    "/api/episodes/{episode_id}/unattributed-turns",
    response_model=Page[UnattributedTurnOut],
    responses=errors(404, 422),
)
async def list_unattributed_turns(
    episode_id: UUID,
    service: TrackServiceDep,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> Page[UnattributedTurnOut]:
    result = await service.list_unattributed_turns(
        episode_id, limit=limit, offset=offset
    )
    return Page(
        items=[
            UnattributedTurnOut(
                turn_id=item["turn_id"],
                cluster=item["cluster"],
                start_s=item["start_s"],
                end_s=item["end_s"],
                snippet=item["snippet"],
                candidates=[
                    EvidenceCandidateOut(**candidate)
                    for candidate in item["candidates"]
                ],
            )
            for item in result.items
        ],
        total=result.total,
        limit=limit,
        offset=offset,
    )


@router.post(
    "/api/episodes/{episode_id}/turns/{turn_id}/speaker-override",
    response_model=TurnSpeakerOverrideOut,
    responses=errors(404, 422),
)
async def override_turn_speaker(
    episode_id: UUID,
    turn_id: UUID,
    body: SpeakerOverrideRequest,
    service: TrackServiceDep,
) -> TurnSpeakerOverrideOut:
    outcome = await service.assign_turn_speaker(episode_id, turn_id, body.person_id)
    return TurnSpeakerOverrideOut(
        turn_id=outcome.turn_id,
        person_id=outcome.person_id,
        person_name=outcome.person_name,
        kind=outcome.kind,
        score=outcome.score,
        confidence=outcome.confidence,
        resolved_at=outcome.resolved_at,
    )

@router.get(
    "/api/episodes/{episode_id}/transcript",
    response_model=TranscriptOut,
    responses=errors(404, 422),
)
async def get_transcript(
    episode_id: UUID, service: TrackServiceDep
) -> TranscriptOut:
    # Passthrough of the stored producer payload; the service maps a
    # missing, malformed or mis-shaped artifact to a domain error.
    return TranscriptOut.model_validate(await service.get_transcript(episode_id))


@router.get(
    "/api/episodes/{episode_id}/captions.srt",
    response_class=Response,
    responses={200: {"content": {"text/plain": {}}}, **errors(404, 422)},
)
async def get_captions(episode_id: UUID, service: TrackServiceDep) -> Response:
    data = await service.get_captions(episode_id)
    return Response(
        content=data,
        media_type="text/plain; charset=utf-8",
        headers={
            "Content-Disposition": (
                f'attachment; filename="episode-{episode_id}-captions.srt"'
            )
        },
    )


@router.get(
    "/api/face-tracks/{track_id}/thumb",
    response_class=FileResponse,
    responses={200: {"content": {"image/jpeg": {}}}, **errors(404, 422)},
)
async def face_track_thumb(
    track_id: UUID, service: TrackServiceDep, request: Request
) -> Response:
    handle = await service.thumbnail_handle(track_id)
    if handle.path is None and handle.store is not None and handle.key is not None:
        return await store_file_response(
            request,
            handle.store,
            handle.key,
            media_type="image/jpeg",
            size_bytes=handle.size_bytes if handle.size_bytes is not None else 0,
            cache_control="private, max-age=300",
            last_modified=handle.last_modified,
            header_only=request.method == "HEAD",
        )
    assert handle.path is not None  # noqa: S101 - store handles returned above
    # Same range contract as every sibling file route: malformed and
    # multi-range headers drop to a plain 200, an unsatisfiable single
    # range answers the JSON 416 envelope (via MediaFileResponse).
    drop_implausible_range(request)
    return file_response(
        handle.path,
        media_type="image/jpeg",
        cache_control="private, max-age=300",
    )


__all__ = ["router"]
