"""Season routes, nested under their show."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Response, status

from app.api.deps import SeasonServiceDep
from app.api.schemas.errors import errors
from app.api.schemas.seasons import SeasonCreate, SeasonOut, SeasonUpdate
from app.services.season_dtos import season_dto

router = APIRouter(tags=["seasons"])


@router.post(
    "/api/shows/{show_id}/seasons",
    response_model=SeasonOut,
    status_code=201,
    responses=errors(404, 409, 422),
)
async def create_season(
    show_id: UUID, payload: SeasonCreate, service: SeasonServiceDep
) -> SeasonOut:
    season, episode_count = await service.create(show_id, payload.name)
    return SeasonOut.from_dto(season_dto(season, episode_count))


@router.get(
    "/api/shows/{show_id}/seasons",
    response_model=list[SeasonOut],
    responses=errors(404, 422),
)
async def list_seasons(show_id: UUID, service: SeasonServiceDep) -> list[SeasonOut]:
    return [SeasonOut.from_dto(dto) for dto in await service.list_for_show(show_id)]


@router.patch(
    "/api/shows/{show_id}/seasons/{season_id}",
    response_model=SeasonOut,
    responses=errors(404, 409, 422),
)
async def rename_season(
    show_id: UUID,
    season_id: UUID,
    payload: SeasonUpdate,
    service: SeasonServiceDep,
) -> SeasonOut:
    season, episode_count = await service.rename(show_id, season_id, payload.name)
    return SeasonOut.from_dto(season_dto(season, episode_count))


@router.delete(
    "/api/shows/{show_id}/seasons/{season_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    responses=errors(404, 422),
)
async def delete_season(show_id: UUID, season_id: UUID, service: SeasonServiceDep) -> Response:
    """Delete a season; its episodes become unseasoned, never deleted."""

    await service.delete(show_id, season_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
