"""Typed resources for exports, jobs, tracks, turns, transcript and training."""

from __future__ import annotations

from collections.abc import Callable
from uuid import UUID

from ..executor import OperationResult
from ..models import (
    JobCreate,
    RosterExportBundleRequest,
    SpeakerOverrideRequest,
    TrainingRunCreate,
)

__all__ = [
    "ExportsResource",
    "JobsResource",
    "TracksResource",
    "TurnsResource",
    "TranscriptResource",
    "TrainingResource",
]


class ExportsResource:
    """Typed wrappers for the `exports.*` operations."""

    operation_ids: tuple[str, ...] = (
        "exports_episode",
        "exports_show_roster_bundle",
    )

    def __init__(self, execute: Callable[..., OperationResult]) -> None:
        self._execute = execute

    def episode(self, episode_id: UUID | str) -> OperationResult:
        """Exports Episode (`exports_episode`)."""
        return self._execute(
            "exports_episode",
            path_params={"episode_id": episode_id},
        )

    def export_show_roster_bundle(
        self, show_id: UUID | str, body: RosterExportBundleRequest | None = None
    ) -> OperationResult:
        """Export Show Roster Bundle (`exports_show_roster_bundle`)."""
        return self._execute(
            "exports_show_roster_bundle",
            path_params={"show_id": show_id},
            body=body,
        )


class JobsResource:
    """Typed wrappers for the `jobs.*` operations."""

    operation_ids: tuple[str, ...] = (
        "jobs_enqueue",
        "jobs_list",
        "jobs_get",
        "jobs_cancel",
    )

    def __init__(self, execute: Callable[..., OperationResult]) -> None:
        self._execute = execute

    def enqueue(self, body: JobCreate) -> OperationResult:
        """Jobs Enqueue (`jobs_enqueue`)."""
        return self._execute(
            "jobs_enqueue",
            body=body,
        )

    def list(
        self,
        *,
        status: str | None = None,
        kind: str | None = None,
        episode_id: UUID | str | None = None,
        limit: int | None = None,
        offset: int | None = None,
    ) -> OperationResult:
        """Jobs List (`jobs_list`)."""
        return self._execute(
            "jobs_list",
            query={
                "status": status,
                "kind": kind,
                "episode_id": episode_id,
                "limit": limit,
                "offset": offset,
            },
        )

    def get(self, job_id: UUID | str) -> OperationResult:
        """Jobs Get (`jobs_get`)."""
        return self._execute(
            "jobs_get",
            path_params={"job_id": job_id},
        )

    def cancel(self, job_id: UUID | str) -> OperationResult:
        """Jobs Cancel (`jobs_cancel`)."""
        return self._execute(
            "jobs_cancel",
            path_params={"job_id": job_id},
        )


class TracksResource:
    """Typed wrappers for the `tracks.*` operations."""

    operation_ids: tuple[str, ...] = ("tracks_list",)

    def __init__(self, execute: Callable[..., OperationResult]) -> None:
        self._execute = execute

    def list(
        self, episode_id: UUID | str, *, limit: int | None = None, offset: int | None = None
    ) -> OperationResult:
        """Tracks List (`tracks_list`)."""
        return self._execute(
            "tracks_list",
            path_params={"episode_id": episode_id},
            query={"limit": limit, "offset": offset},
        )


class TurnsResource:
    """Typed wrappers for the `turns.*` operations."""

    operation_ids: tuple[str, ...] = (
        "turns_list",
        "turns_speaker_audit",
        "turns_resolve_speakers",
        "turns_list_unattributed",
        "turns_override_speaker",
    )

    def __init__(self, execute: Callable[..., OperationResult]) -> None:
        self._execute = execute

    def list(
        self, episode_id: UUID | str, *, limit: int | None = None, offset: int | None = None
    ) -> OperationResult:
        """Turns List (`turns_list`)."""
        return self._execute(
            "turns_list",
            path_params={"episode_id": episode_id},
            query={"limit": limit, "offset": offset},
        )

    def speaker_audit(
        self, episode_id: UUID | str, *, limit: int | None = None, offset: int | None = None
    ) -> OperationResult:
        """Turns Speaker Audit (`turns_speaker_audit`)."""
        return self._execute(
            "turns_speaker_audit",
            path_params={"episode_id": episode_id},
            query={"limit": limit, "offset": offset},
        )

    def resolve_speakers(self, episode_id: UUID | str) -> OperationResult:
        """Turns Resolve Speakers (`turns_resolve_speakers`)."""
        return self._execute(
            "turns_resolve_speakers",
            path_params={"episode_id": episode_id},
        )

    def list_unattributed(
        self, episode_id: UUID | str, *, limit: int | None = None, offset: int | None = None
    ) -> OperationResult:
        """Turns List Unattributed (`turns_list_unattributed`)."""
        return self._execute(
            "turns_list_unattributed",
            path_params={"episode_id": episode_id},
            query={"limit": limit, "offset": offset},
        )

    def override_speaker(
        self, episode_id: UUID | str, turn_id: UUID | str, body: SpeakerOverrideRequest
    ) -> OperationResult:
        """Turns Override Speaker (`turns_override_speaker`)."""
        return self._execute(
            "turns_override_speaker",
            path_params={"episode_id": episode_id, "turn_id": turn_id},
            body=body,
        )


class TranscriptResource:
    """Typed wrappers for the `transcript.*` operations."""

    operation_ids: tuple[str, ...] = ("transcript_get",)

    def __init__(self, execute: Callable[..., OperationResult]) -> None:
        self._execute = execute

    def get(self, episode_id: UUID | str) -> OperationResult:
        """Transcript Get (`transcript_get`)."""
        return self._execute(
            "transcript_get",
            path_params={"episode_id": episode_id},
        )


class TrainingResource:
    """Typed wrappers for the `training.*` operations."""

    operation_ids: tuple[str, ...] = (
        "training_create_run",
        "training_list_runs",
        "training_get_run",
    )

    def __init__(self, execute: Callable[..., OperationResult]) -> None:
        self._execute = execute

    def create_run(self, body: TrainingRunCreate) -> OperationResult:
        """Training Create Run (`training_create_run`)."""
        return self._execute(
            "training_create_run",
            body=body,
        )

    def list_runs(
        self, *, kind: str | None = None, limit: int | None = None, offset: int | None = None
    ) -> OperationResult:
        """Training List Runs (`training_list_runs`)."""
        return self._execute(
            "training_list_runs",
            query={"kind": kind, "limit": limit, "offset": offset},
        )

    def get_run(self, run_id: UUID | str) -> OperationResult:
        """Training Get Run (`training_get_run`)."""
        return self._execute(
            "training_get_run",
            path_params={"run_id": run_id},
        )
