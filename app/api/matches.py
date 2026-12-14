"""Cluster mapping routes: overview and the human upsert/confirm action."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter

from app.api.deps import IdentityServiceDep, MatchServiceDep
from app.api.schemas.errors import errors
from app.api.schemas.matches import (
    AutoAssignFitOut,
    AutoAssignResultOut,
    AutoAssignRunOut,
    CarryoverConfirmIn,
    CarryoverConfirmOut,
    CarryoverPreviewOut,
    DerivedSeatOut,
    DerivedSeatRemovedOut,
    DeriveSeatsOut,
    FaceClusterAssign,
    FaceClusterEnrol,
    FaceClusterEnrolOut,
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
    SeedCandidateOut,
    SeedProposalOut,
    SeedProposalsOut,
)
from app.services.matches import (
    CarryoverSelection,
    FaceClusterOverview,
    FaceClustersOverview,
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



@router.get(
    "/api/episodes/{episode_id}/matches/carryover-preview",
    response_model=CarryoverPreviewOut,
    responses=errors(404, 422),
)
async def carryover_preview(
    episode_id: UUID, service: MatchServiceDep
) -> CarryoverPreviewOut:
    """Preview mic carry-over from the latest prior episode; never writes."""

    return CarryoverPreviewOut.model_validate(await service.preview_carryover(episode_id))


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
        assignment_method=row.assignment_method,
        auto_score=row.auto_score,
        auto_margin=row.auto_margin,
        mic_lift=row.mic_lift,
        asd_votes=row.asd_votes,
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



@router.post(
    "/api/episodes/{episode_id}/matches/carryover-confirm",
    response_model=CarryoverConfirmOut,
    responses=errors(404, 409, 422),
)
async def carryover_confirm(
    episode_id: UUID, payload: CarryoverConfirmIn, service: MatchServiceDep
) -> CarryoverConfirmOut:
    """Confirm selected mic pairs atomically; attestation is required."""

    result = await service.confirm_carryover(
        episode_id,
        [
            CarryoverSelection(cluster=item.cluster, person_id=item.person_id)
            for item in payload.selections
        ],
        attested=payload.attested,
    )
    return CarryoverConfirmOut(
        episode_id=episode_id,
        template_episode_id=result.template_episode_id,
        matches=[MatchOut.model_validate(match) for match in result.matches],
    )


@router.get(
    "/api/episodes/{episode_id}/face-clusters/seed-proposals",
    response_model=SeedProposalsOut,
    responses=errors(404, 422),
)
async def seed_proposals(
    episode_id: UUID, service: MatchServiceDep
) -> SeedProposalsOut:
    """Ranked exemplar (seed) clusters per person, by mic-timing lift."""

    proposals = await service.seed_proposals(episode_id)
    return SeedProposalsOut(
        episode_id=episode_id,
        proposals=[
            SeedProposalOut(
                person_id=item.person_id,
                person_name=item.person_name,
                mic_cluster=item.mic_cluster,
                candidates=[
                    SeedCandidateOut(
                        cluster_key=c.cluster_key,
                        mic_lift=c.mic_lift,
                        samples=c.samples,
                        assigned_person_id=c.assigned_person_id,
                        assigned_person_name=c.assigned_person_name,
                    )
                    for c in item.candidates
                ],
            )
            for item in proposals
        ],
    )


@router.post(
    "/api/episodes/{episode_id}/face-clusters/{cluster_key}/enrol",
    response_model=FaceClusterEnrolOut,
    responses=errors(404, 409, 422),
)
async def enrol_face_exemplar(
    episode_id: UUID,
    cluster_key: str,
    payload: FaceClusterEnrol,
    service: MatchServiceDep,
) -> FaceClusterEnrolOut:
    """Enrol a cluster as the person's face exemplar; idempotent."""

    result = await service.enrol_face_exemplar(
        episode_id, cluster_key, person_id=payload.person_id
    )
    return FaceClusterEnrolOut(
        cluster=_face_cluster_out(result.cluster),
        faceprint_id=result.faceprint_id,
        faceprint_created=result.faceprint_created,
        deduped=result.deduped,
    )


@router.post(
    "/api/episodes/{episode_id}/face-clusters/auto-assign/fit",
    response_model=AutoAssignFitOut,
    responses=errors(404, 409, 422),
)
async def fit_auto_assign(
    episode_id: UUID, service: MatchServiceDep
) -> AutoAssignFitOut:
    """Fit floor+margin on labelled clusters; store on the face model."""

    fit = await service.fit_auto_assign_thresholds(episode_id)
    return AutoAssignFitOut(
        episode_id=episode_id,
        face_floor=fit.floor,
        face_margin=fit.margin,
        model_id=fit.model_id,
        genuine_n=fit.genuine_n,
        genuine_distinct_n=fit.genuine_distinct_n,
        impostor_n=fit.impostor_n,
        genuine_min=fit.genuine_min,
        impostor_max=fit.impostor_max,
        genuine_margin_min=fit.genuine_margin_min,
        fit_precision=fit.fit_precision,
        fit_recall=fit.fit_recall,
        separable=fit.separable,
        preliminary=True,
        enabled=fit.enabled,
        caveat=(
            "preliminary same-episode fit; precision unmeasured until an "
            "independent golden check"
        ),
    )


@router.post(
    "/api/episodes/{episode_id}/face-clusters/auto-assign",
    response_model=AutoAssignRunOut,
    responses=errors(404, 409, 422),
)
async def auto_assign_faces(
    episode_id: UUID, service: MatchServiceDep
) -> AutoAssignRunOut:
    """Assign unassigned clusters at the fitted bar; the rest stay queued."""

    run = await service.auto_assign_faces(episode_id)
    return AutoAssignRunOut(
        episode_id=episode_id,
        enabled=run.enabled,
        floor=run.floor,
        margin=run.margin,
        threshold_source=run.threshold_source,
        results=[
            AutoAssignResultOut(
                cluster_key=row.cluster_key,
                route=row.route,
                person_id=row.person_id,
                person_name=row.person_name,
                score=row.score,
                margin=row.margin,
                runner_up_person_id=row.runner_up_person_id,
                runner_up_person_name=row.runner_up_person_name,
                runner_up_score=row.runner_up_score,
                mic_lift=row.mic_lift,
                asd_votes=row.asd_votes,
                asd_available=row.asd_available,
                effective_floor=row.effective_floor,
                reason=row.reason,
            )
            for row in run.results
        ],
    )


@router.post(
    "/api/episodes/{episode_id}/seats/derive",
    response_model=DeriveSeatsOut,
    responses=errors(404, 409, 422),
)
async def derive_seats(
    episode_id: UUID, service: MatchServiceDep
) -> DeriveSeatsOut:
    """Derive seat rows per (person, camera) from confirmed clusters."""

    result = await service.derive_seats(episode_id)
    return DeriveSeatsOut(
        episode_id=episode_id,
        seats=[
            DerivedSeatOut(
                person_id=seat.person_id,
                person_name=seat.person_name,
                camera_key=seat.camera_key,
                cx=seat.cx,
                cy=seat.cy,
                confidence=seat.confidence,
                samples=seat.samples,
                created=seat.created,
            )
            for seat in result.seats
        ],
        removed=[
            DerivedSeatRemovedOut(
                person_id=seat.person_id,
                person_name=seat.person_name,
                camera_key=seat.camera_key,
            )
            for seat in result.removed
        ],
    )

__all__ = ["router"]
