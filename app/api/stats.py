"""Statistics routes: episode stats and season/show rollups."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter

from app.api.deps import StatsServiceDep
from app.api.schemas.errors import errors
from app.api.schemas.stats import EpisodeStatsOut, RollupStatsOut

router = APIRouter(tags=["stats"])


@router.get(
    "/api/episodes/{episode_id}/stats",
    response_model=EpisodeStatsOut,
    responses=errors(404, 422),
)
async def get_episode_stats(
    episode_id: UUID, service: StatsServiceDep
) -> EpisodeStatsOut:
    return EpisodeStatsOut.model_validate(await service.episode_stats(episode_id))


@router.get(
    "/api/shows/{show_id}/seasons/{season_id}/stats",
    response_model=RollupStatsOut,
    responses=errors(404, 422),
)
async def get_season_stats(
    show_id: UUID, season_id: UUID, service: StatsServiceDep
) -> RollupStatsOut:
    return RollupStatsOut.model_validate(
        await service.season_stats(show_id, season_id)
    )


@router.get(
    "/api/shows/{show_id}/stats",
    response_model=RollupStatsOut,
    responses=errors(404, 422),
)
async def get_show_stats(
    show_id: UUID, service: StatsServiceDep
) -> RollupStatsOut:
    return RollupStatsOut.model_validate(await service.show_stats(show_id))