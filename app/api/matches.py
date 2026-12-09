"""Cluster mapping routes: overview and the human upsert/confirm action."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter

from app.api.deps import IdentityServiceDep, MatchServiceDep
from app.api.schemas.errors import errors
from app.api.schemas.matches import (
    IdentitySuggestionsOut,
    MatchMerge,
    MatchMergeOut,
    MatchOut,
    MatchOverviewOut,
    MatchSplit,
    MatchSplitOut,
    MatchUpsert,
)

router = APIRouter(tags=["matches"])


@router.get(
    "/api/episodes/{episode_id}/matches",
    response_model=list[MatchOverviewOut],
    responses=errors(404, 422),
)
async def list_matches(
    episode_id: UUID, service: MatchServiceDep
) -> list[MatchOverviewOut]:
    rows = await service.overview(episode_id)
    return [MatchOverviewOut.model_validate(row) for row in rows]


@router.post(
    "/api/episodes/{episode_id}/clusters/merge",
    response_model=MatchMergeOut,
    responses=errors(404, 409, 422),
)
async def merge_clusters(
    episode_id: UUID, payload: MatchMerge, service: MatchServiceDep
) -> MatchMergeOut:
    moved = await service.merge_clusters(
        episode_id, payload.from_cluster, payload.into_cluster
    )
    return MatchMergeOut(
        from_cluster=payload.from_cluster,
        into_cluster=payload.into_cluster,
        moved_turns=moved,
    )


@router.get(
    "/api/episodes/{episode_id}/matches/suggestions",
    response_model=IdentitySuggestionsOut,
    responses=errors(404, 422),
)
async def suggest_matches(
    episode_id: UUID, service: IdentityServiceDep
) -> IdentitySuggestionsOut:
    """Advisory voice/face candidates; never writes or clears a match."""

    return IdentitySuggestionsOut.model_validate(
        await service.suggest(episode_id)
    )


@router.post(
    "/api/episodes/{episode_id}/matches/{cluster}/split",
    response_model=MatchSplitOut,
    responses=errors(404, 409, 422),
)
async def split_cluster(
    episode_id: UUID,
    cluster: str,
    payload: MatchSplit,
    service: MatchServiceDep,
) -> MatchSplitOut:
    """Move selected turns out of ``cluster`` into a new cluster."""

    result = await service.split_cluster(
        episode_id, cluster, payload.turn_ids, payload.new_cluster
    )
    return MatchSplitOut(cluster=result.cluster, moved=result.moved)


@router.post(
    "/api/episodes/{episode_id}/match",
    response_model=MatchOut,
    responses=errors(404, 409, 422),
)
async def upsert_match(
    episode_id: UUID, payload: MatchUpsert, service: MatchServiceDep
) -> MatchOut:
    match = await service.upsert(
        episode_id,
        payload.cluster,
        person_id=payload.person_id,
        face_track_id=payload.face_track_id,
        confirmed=payload.confirmed,
    )
    return MatchOut.model_validate(match)


__all__ = ["router"]
