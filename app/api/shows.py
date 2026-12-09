"""Show routes."""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query

from app.api.deps import ShowServiceDep
from app.api.schemas.common import Page
from app.api.schemas.errors import errors
from app.api.schemas.people import PersonOut
from app.api.schemas.shows import ShowCreate, ShowDetailOut, ShowOut

router = APIRouter(tags=["shows"])


@router.get("/api/shows", response_model=Page[ShowOut], responses=errors(422))
async def list_shows(
    service: ShowServiceDep,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> Page[ShowOut]:
    result = await service.list(limit=limit, offset=offset)
    return Page(
        items=[ShowOut.model_validate(show) for show in result.items],
        total=result.total,
        limit=limit,
        offset=offset,
    )


@router.post("/api/shows", response_model=ShowOut, status_code=201, responses=errors(409, 422))
async def create_show(payload: ShowCreate, service: ShowServiceDep) -> ShowOut:
    show = await service.create(payload.name, payload.language)
    return ShowOut.model_validate(show)


@router.get("/api/shows/{show_id}", response_model=ShowDetailOut, responses=errors(404, 422))
async def get_show(show_id: UUID, service: ShowServiceDep) -> ShowDetailOut:
    show = await service.detail(show_id)
    return ShowDetailOut.model_validate(show)


@router.get(
    "/api/shows/{show_id}/people",
    response_model=Page[PersonOut],
    responses=errors(404, 422),
)
async def list_show_people(
    show_id: UUID,
    service: ShowServiceDep,
    search: Annotated[str | None, Query(max_length=200)] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> Page[PersonOut]:
    result = await service.people(show_id, search=search, limit=limit, offset=offset)
    return Page(
        items=[PersonOut.model_validate(person) for person in result.items],
        total=result.total,
        limit=limit,
        offset=offset,
    )
