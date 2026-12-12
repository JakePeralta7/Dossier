"""Cluster mapping routes: overview and the human upsert/confirm action."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter

from app.api.deps import IdentityServiceDep, MatchServiceDep
from app.api.schemas.errors import errors
from app.api.schemas.matches import (
    FaceClusterAssign,
    FaceClusterMerge,
    FaceClusterOut,
    FaceClustersOut,
    FaceClusterSplit,
    FaceConflictOut,
    FaceTrackExclude,
    IdentitySuggestionsOut,
    MatchMerge,
    MatchMergeOut,
    MatchOut,
    MatchOverviewOut,
    MatchSplit,
    MatchSplitOut,
    MatchUpsert,
)
from app.services.matches import FaceClusterOverview, FaceClustersOverview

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


def _face_cluster_out(row: FaceClusterOverview) -> FaceClusterOut:
    return FaceClusterOut(
        key=row.key,
        track_ids=list(row.track_ids),
        representative_track_id=row.representative_track_id,
        person_id=row.person_id,
        person_name=row.person_name,
        confirmed=row.confirmed,
        mixed=row.mixed,
        embedding_ready=row.embedding_ready,
        source_keys=list(row.source_keys),
    )


def _face_clusters_out(overview: FaceClustersOverview) -> FaceClustersOut:
    return FaceClustersOut(
        clusters=[_face_cluster_out(row) for row in overview.clusters],
        suggestions=[
            {
                "left_key": item.left_key,
                "right_key": item.right_key,
                "avg_cos": item.avg_cos,
                "min_cos": item.min_cos,
                "reasons": list(item.reasons),
            }
            for item in overview.suggestions
        ],
        conflicts=[
            FaceConflictOut(track_ids=list(pair)) for pair in overview.conflicts
        ],
        excluded_track_ids=list(overview.excluded_track_ids),
    )


@router.get(
    "/api/episodes/{episode_id}/face-clusters",
    response_model=FaceClustersOut,
    responses=errors(404, 422),
)
async def list_face_clusters(
    episode_id: UUID, service: MatchServiceDep
) -> FaceClustersOut:
    """Cross-camera face identity clusters with person assignments."""

    return _face_clusters_out(await service.face_clusters(episode_id))


@router.post(
    "/api/episodes/{episode_id}/face-clusters/merge",
    response_model=FaceClusterOut,
    responses=errors(404, 409, 422),
)
async def merge_face_clusters(
    episode_id: UUID, payload: FaceClusterMerge, service: MatchServiceDep
) -> FaceClusterOut:
    """Must-link two face clusters; grouping only, never assigns a person."""

    row = await service.merge_face_clusters(
        episode_id, payload.from_key, payload.into_key
    )
    return _face_cluster_out(row)


@router.post(
    "/api/episodes/{episode_id}/face-clusters/split",
    response_model=FaceClusterOut,
    responses=errors(404, 409, 422),
)
async def split_face_cluster(
    episode_id: UUID, payload: FaceClusterSplit, service: MatchServiceDep
) -> FaceClusterOut:
    """Split selected tracks out of a face cluster into their own group."""

    row = await service.split_face_cluster(
        episode_id, payload.cluster_key, payload.track_ids
    )
    return _face_cluster_out(row)


@router.post(
    "/api/episodes/{episode_id}/face-clusters/{cluster_key}/assign",
    response_model=FaceClusterOut,
    responses=errors(404, 409, 422),
)
async def assign_face_cluster(
    episode_id: UUID,
    cluster_key: str,
    payload: FaceClusterAssign,
    service: MatchServiceDep,
) -> FaceClusterOut:
    """Attach a whole face cluster to a person, separately from voice."""

    row = await service.assign_face_cluster(
        episode_id,
        cluster_key,
        person_id=payload.person_id,
        confirmed=payload.confirmed,
    )
    return _face_cluster_out(row)


@router.post(
    "/api/episodes/{episode_id}/face-tracks/{track_id}/exclude",
    response_model=FaceClustersOut,
    responses=errors(404, 409, 422),
)
async def exclude_face_track(
    episode_id: UUID,
    track_id: UUID,
    payload: FaceTrackExclude,
    service: MatchServiceDep,
) -> FaceClustersOut:
    """Exclude a phantom face track from clustering, or re-include it."""

    return _face_clusters_out(
        await service.set_face_track_excluded(
            episode_id, track_id, payload.excluded
        )
    )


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
