"""Typed resources for ``identity``."""

from __future__ import annotations

from collections.abc import Callable
from uuid import UUID

from ..executor import OperationResult
from ..models import (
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

__all__ = ["IdentityResource"]


class IdentityResource:
    """Typed wrappers for the `identity.*` operations."""

    operation_ids: tuple[str, ...] = (
        "identity_matches",
        "identity_carryover_preview",
        "identity_face_clusters",
        "identity_merge_face_clusters",
        "identity_split_face_cluster",
        "identity_assign_face_cluster",
        "identity_exclude_face_track",
        "identity_merge_clusters",
        "identity_suggest_matches",
        "identity_split_cluster",
        "identity_upsert_match",
        "identity_carryover_confirm",
        "identity_seed_proposals",
        "identity_enrol_face_exemplar",
        "identity_fit_auto_assign",
        "identity_auto_assign_faces",
        "identity_derive_seats",
    )

    def __init__(self, execute: Callable[..., OperationResult]) -> None:
        self._execute = execute

    def matches(self, episode_id: UUID | str) -> OperationResult:
        """Identity Matches (`identity_matches`)."""
        return self._execute(
            "identity_matches",
            path_params={"episode_id": episode_id},
        )

    def carryover_preview(self, episode_id: UUID | str) -> OperationResult:
        """Identity Carryover Preview (`identity_carryover_preview`)."""
        return self._execute(
            "identity_carryover_preview",
            path_params={"episode_id": episode_id},
        )

    def face_clusters(self, episode_id: UUID | str) -> OperationResult:
        """Identity Face Clusters (`identity_face_clusters`)."""
        return self._execute(
            "identity_face_clusters",
            path_params={"episode_id": episode_id},
        )

    def merge_face_clusters(
        self, episode_id: UUID | str, body: FaceClusterMerge
    ) -> OperationResult:
        """Identity Merge Face Clusters (`identity_merge_face_clusters`)."""
        return self._execute(
            "identity_merge_face_clusters",
            path_params={"episode_id": episode_id},
            body=body,
        )

    def split_face_cluster(self, episode_id: UUID | str, body: FaceClusterSplit) -> OperationResult:
        """Identity Split Face Cluster (`identity_split_face_cluster`)."""
        return self._execute(
            "identity_split_face_cluster",
            path_params={"episode_id": episode_id},
            body=body,
        )

    def assign_face_cluster(
        self, episode_id: UUID | str, cluster_key: str, body: FaceClusterAssign
    ) -> OperationResult:
        """Identity Assign Face Cluster (`identity_assign_face_cluster`)."""
        return self._execute(
            "identity_assign_face_cluster",
            path_params={"episode_id": episode_id, "cluster_key": cluster_key},
            body=body,
        )

    def exclude_face_track(
        self, episode_id: UUID | str, track_id: UUID | str, body: FaceTrackExclude
    ) -> OperationResult:
        """Identity Exclude Face Track (`identity_exclude_face_track`)."""
        return self._execute(
            "identity_exclude_face_track",
            path_params={"episode_id": episode_id, "track_id": track_id},
            body=body,
        )

    def merge_clusters(self, episode_id: UUID | str, body: MatchMerge) -> OperationResult:
        """Identity Merge Clusters (`identity_merge_clusters`)."""
        return self._execute(
            "identity_merge_clusters",
            path_params={"episode_id": episode_id},
            body=body,
        )

    def suggest_matches(self, episode_id: UUID | str) -> OperationResult:
        """Identity Suggest Matches (`identity_suggest_matches`)."""
        return self._execute(
            "identity_suggest_matches",
            path_params={"episode_id": episode_id},
        )

    def split_cluster(
        self, episode_id: UUID | str, cluster: str, body: MatchSplit
    ) -> OperationResult:
        """Identity Split Cluster (`identity_split_cluster`)."""
        return self._execute(
            "identity_split_cluster",
            path_params={"episode_id": episode_id, "cluster": cluster},
            body=body,
        )

    def upsert_match(self, episode_id: UUID | str, body: MatchUpsert) -> OperationResult:
        """Identity Upsert Match (`identity_upsert_match`)."""
        return self._execute(
            "identity_upsert_match",
            path_params={"episode_id": episode_id},
            body=body,
        )

    def carryover_confirm(
        self, episode_id: UUID | str, body: CarryoverConfirmIn
    ) -> OperationResult:
        """Identity Carryover Confirm (`identity_carryover_confirm`)."""
        return self._execute(
            "identity_carryover_confirm",
            path_params={"episode_id": episode_id},
            body=body,
        )

    def seed_proposals(self, episode_id: UUID | str) -> OperationResult:
        """Identity Seed Proposals (`identity_seed_proposals`)."""
        return self._execute(
            "identity_seed_proposals",
            path_params={"episode_id": episode_id},
        )

    def enrol_face_exemplar(
        self, episode_id: UUID | str, cluster_key: str, body: FaceClusterEnrol
    ) -> OperationResult:
        """Identity Enrol Face Exemplar (`identity_enrol_face_exemplar`)."""
        return self._execute(
            "identity_enrol_face_exemplar",
            path_params={"episode_id": episode_id, "cluster_key": cluster_key},
            body=body,
        )

    def fit_auto_assign(self, episode_id: UUID | str) -> OperationResult:
        """Identity Fit Auto Assign (`identity_fit_auto_assign`)."""
        return self._execute(
            "identity_fit_auto_assign",
            path_params={"episode_id": episode_id},
        )

    def auto_assign_faces(self, episode_id: UUID | str) -> OperationResult:
        """Identity Auto Assign Faces (`identity_auto_assign_faces`)."""
        return self._execute(
            "identity_auto_assign_faces",
            path_params={"episode_id": episode_id},
        )

    def derive_seats(self, episode_id: UUID | str) -> OperationResult:
        """Identity Derive Seats (`identity_derive_seats`)."""
        return self._execute(
            "identity_derive_seats",
            path_params={"episode_id": episode_id},
        )
