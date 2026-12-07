"""Episode routes. Ingest and media streaming arrive in M2."""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query

from app.api.deps import EpisodeServiceDep
from app.api.schemas.common import Page
from app.api.schemas.episodes import EpisodeCreate, EpisodeDetailOut, EpisodeOut

router = APIRouter(tags=["episodes"])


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


@router.post("/api/shows/{show_id}/episodes", response_model=EpisodeOut, status_code=201)
async def create_episode(
    show_id: UUID, payload: EpisodeCreate, service: EpisodeServiceDep
) -> EpisodeOut:
    episode = await service.create(show_id, payload.title)
    return EpisodeOut.model_validate(episode)


@router.get("/api/episodes/{episode_id}", response_model=EpisodeDetailOut)
async def get_episode(
    episode_id: UUID, service: EpisodeServiceDep
) -> EpisodeDetailOut:
    episode = await service.detail(episode_id)
    return EpisodeDetailOut.model_validate(episode)
