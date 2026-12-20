"""Identity tools: matches, face clusters, carryover and seat derivation."""

from __future__ import annotations

from typing import Any

from dossier_client.models import (
    CarryoverConfirmIn,
    FaceClusterAssign,
    FaceClusterEnrol,
    FaceClusterMerge,
    FaceClusterSplit,
    FaceTrackExclude,
    MatchMerge,
    MatchSplit,
    MatchUpsert,
)

from dossier_mcp import runtime
from dossier_mcp.helpers._shared import array, one, write
from dossier_mcp.results import ArrayResult
from dossier_mcp.schema import ClusterKey, Confirm, EpisodeId, TrackId

__all__ = [
    "identity_assign_face_cluster",
    "identity_auto_assign_faces",
    "identity_carryover_confirm",
    "identity_carryover_preview",
    "identity_derive_seats",
    "identity_enrol_face_exemplar",
    "identity_exclude_face_track",
    "identity_face_clusters",
    "identity_fit_auto_assign",
    "identity_matches",
    "identity_merge_clusters",
    "identity_merge_face_clusters",
    "identity_seed_proposals",
    "identity_split_cluster",
    "identity_split_face_cluster",
    "identity_suggest_matches",
    "identity_upsert_match",
    "register_writes",
]


@runtime.dossier_errors
def identity_matches(episode_id: EpisodeId) -> ArrayResult:
    """List an episode's match overview rows (bare array, capped)."""
    return array(
        runtime.get_client(),
        "identity_matches",
        path_params={"episode_id": str(episode_id)},
    )


@runtime.dossier_errors
def identity_carryover_preview(episode_id: EpisodeId) -> dict[str, Any]:
    """Preview carrying identities over from the previous episode."""
    return one(
        runtime.get_client(),
        "identity_carryover_preview",
        path_params={"episode_id": str(episode_id)},
    )


@runtime.dossier_errors
def identity_face_clusters(episode_id: EpisodeId) -> dict[str, Any]:
    """List an episode's face clusters."""
    return one(
        runtime.get_client(),
        "identity_face_clusters",
        path_params={"episode_id": str(episode_id)},
    )


@runtime.dossier_errors
def identity_suggest_matches(episode_id: EpisodeId) -> dict[str, Any]:
    """Suggest person matches for an episode's clusters."""
    return one(
        runtime.get_client(),
        "identity_suggest_matches",
        path_params={"episode_id": str(episode_id)},
    )


@runtime.dossier_errors
def identity_seed_proposals(episode_id: EpisodeId) -> dict[str, Any]:
    """Propose seed clusters for an episode."""
    return one(
        runtime.get_client(),
        "identity_seed_proposals",
        path_params={"episode_id": str(episode_id)},
    )


@runtime.dossier_errors
def identity_merge_face_clusters(
    episode_id: EpisodeId, body: FaceClusterMerge, confirm: Confirm = False
) -> dict[str, Any]:
    """Merge one face cluster into another (requires confirm=true)."""
    runtime.require_confirm(confirm, "identity_merge_face_clusters")
    return write(
        runtime.get_client(),
        "identity_merge_face_clusters",
        path_params={"episode_id": str(episode_id)},
        body=body,
    )


@runtime.dossier_errors
def identity_split_face_cluster(
    episode_id: EpisodeId, body: FaceClusterSplit, confirm: Confirm = False
) -> dict[str, Any]:
    """Split tracks out of a face cluster (requires confirm=true)."""
    runtime.require_confirm(confirm, "identity_split_face_cluster")
    return write(
        runtime.get_client(),
        "identity_split_face_cluster",
        path_params={"episode_id": str(episode_id)},
        body=body,
    )


@runtime.dossier_errors
def identity_assign_face_cluster(
    episode_id: EpisodeId, cluster_key: ClusterKey, body: FaceClusterAssign
) -> dict[str, Any]:
    """Assign a face cluster to a person (or clear it)."""
    return write(
        runtime.get_client(),
        "identity_assign_face_cluster",
        path_params={"episode_id": str(episode_id), "cluster_key": cluster_key},
        body=body,
    )


@runtime.dossier_errors
def identity_exclude_face_track(
    episode_id: EpisodeId, track_id: TrackId, body: FaceTrackExclude
) -> dict[str, Any]:
    """Include or exclude one face track from clustering."""
    return write(
        runtime.get_client(),
        "identity_exclude_face_track",
        path_params={"episode_id": str(episode_id), "track_id": str(track_id)},
        body=body,
    )


@runtime.dossier_errors
def identity_merge_clusters(
    episode_id: EpisodeId, body: MatchMerge, confirm: Confirm = False
) -> dict[str, Any]:
    """Merge one match cluster into another (requires confirm=true)."""
    runtime.require_confirm(confirm, "identity_merge_clusters")
    return write(
        runtime.get_client(),
        "identity_merge_clusters",
        path_params={"episode_id": str(episode_id)},
        body=body,
    )


@runtime.dossier_errors
def identity_split_cluster(
    episode_id: EpisodeId,
    cluster: ClusterKey,
    body: MatchSplit,
    confirm: Confirm = False,
) -> dict[str, Any]:
    """Split turns out of a match cluster (requires confirm=true)."""
    runtime.require_confirm(confirm, "identity_split_cluster")
    return write(
        runtime.get_client(),
        "identity_split_cluster",
        path_params={"episode_id": str(episode_id), "cluster": cluster},
        body=body,
    )


@runtime.dossier_errors
def identity_upsert_match(episode_id: EpisodeId, body: MatchUpsert) -> dict[str, Any]:
    """Create or update a cluster's person match."""
    return write(
        runtime.get_client(),
        "identity_upsert_match",
        path_params={"episode_id": str(episode_id)},
        body=body,
    )


@runtime.dossier_errors
def identity_carryover_confirm(
    episode_id: EpisodeId, body: CarryoverConfirmIn, confirm: Confirm = False
) -> dict[str, Any]:
    """Apply attested carryover selections (requires confirm=true)."""
    runtime.require_confirm(confirm, "identity_carryover_confirm")
    return write(
        runtime.get_client(),
        "identity_carryover_confirm",
        path_params={"episode_id": str(episode_id)},
        body=body,
    )


@runtime.dossier_errors
def identity_enrol_face_exemplar(
    episode_id: EpisodeId,
    cluster_key: ClusterKey,
    body: FaceClusterEnrol,
    confirm: Confirm = False,
) -> dict[str, Any]:
    """Enroll a face exemplar for a person (biometric; requires confirm=true)."""
    runtime.require_confirm(confirm, "identity_enrol_face_exemplar")
    return write(
        runtime.get_client(),
        "identity_enrol_face_exemplar",
        path_params={"episode_id": str(episode_id), "cluster_key": cluster_key},
        body=body,
    )


@runtime.dossier_errors
def identity_fit_auto_assign(episode_id: EpisodeId) -> dict[str, Any]:
    """Fit the automatic face-assignment threshold for an episode (no writes)."""
    return write(
        runtime.get_client(),
        "identity_fit_auto_assign",
        path_params={"episode_id": str(episode_id)},
    )


@runtime.dossier_errors
def identity_auto_assign_faces(episode_id: EpisodeId, confirm: Confirm = False) -> dict[str, Any]:
    """Bulk auto-assign faces to people (requires confirm=true)."""
    runtime.require_confirm(confirm, "identity_auto_assign_faces")
    return write(
        runtime.get_client(),
        "identity_auto_assign_faces",
        path_params={"episode_id": str(episode_id)},
    )


@runtime.dossier_errors
def identity_derive_seats(episode_id: EpisodeId) -> dict[str, Any]:
    """Derive seat positions from an episode's face tracks."""
    return write(
        runtime.get_client(),
        "identity_derive_seats",
        path_params={"episode_id": str(episode_id)},
    )


def register_writes() -> None:
    """Register this domain's write tools (called only when writes are enabled)."""
    for fn, operation_id in (
        (identity_merge_face_clusters, "identity_merge_face_clusters"),
        (identity_split_face_cluster, "identity_split_face_cluster"),
        (identity_assign_face_cluster, "identity_assign_face_cluster"),
        (identity_exclude_face_track, "identity_exclude_face_track"),
        (identity_merge_clusters, "identity_merge_clusters"),
        (identity_split_cluster, "identity_split_cluster"),
        (identity_upsert_match, "identity_upsert_match"),
        (identity_carryover_confirm, "identity_carryover_confirm"),
        (identity_enrol_face_exemplar, "identity_enrol_face_exemplar"),
        (identity_fit_auto_assign, "identity_fit_auto_assign"),
        (identity_auto_assign_faces, "identity_auto_assign_faces"),
        (identity_derive_seats, "identity_derive_seats"),
    ):
        runtime.register_tool(fn, operation_id)


runtime.register_tool(identity_matches, "identity_matches")
runtime.register_tool(identity_carryover_preview, "identity_carryover_preview")
runtime.register_tool(identity_face_clusters, "identity_face_clusters")
runtime.register_tool(identity_suggest_matches, "identity_suggest_matches")
runtime.register_tool(identity_seed_proposals, "identity_seed_proposals")
