"""Typed resources for ``shows``, ``stats``, ``episodes``, ``resources``, ``seasons``."""

from __future__ import annotations

from collections.abc import Callable
from uuid import UUID

from ..executor import OperationResult
from ..models import (
    EpisodeCreate,
    EpisodeIngest,
    EpisodeSeasonUpdate,
    ResourceUpdate,
    SeasonCreate,
    SeasonUpdate,
    ShowCreate,
    SourceKindUpdate,
)

__all__ = [
    "ShowsResource",
    "StatsResource",
    "EpisodesResource",
    "ResourcesResource",
    "SeasonsResource",
]


class ShowsResource:
    """Typed wrappers for the `shows.*` operations."""

    operation_ids: tuple[str, ...] = (
        "shows_list",
        "shows_create",
        "shows_get",
        "shows_list_people",
    )

    def __init__(self, execute: Callable[..., OperationResult]) -> None:
        self._execute = execute

    def list(self, *, limit: int | None = None, offset: int | None = None) -> OperationResult:
        """Shows List (`shows_list`)."""
        return self._execute(
            "shows_list",
            query={"limit": limit, "offset": offset},
        )

    def create(self, body: ShowCreate) -> OperationResult:
        """Shows Create (`shows_create`)."""
        return self._execute(
            "shows_create",
            body=body,
        )

    def get(self, show_id: UUID | str) -> OperationResult:
        """Shows Get (`shows_get`)."""
        return self._execute(
            "shows_get",
            path_params={"show_id": show_id},
        )

    def list_people(
        self,
        show_id: UUID | str,
        *,
        search: str | None = None,
        limit: int | None = None,
        offset: int | None = None,
    ) -> OperationResult:
        """Shows List People (`shows_list_people`)."""
        return self._execute(
            "shows_list_people",
            path_params={"show_id": show_id},
            query={"search": search, "limit": limit, "offset": offset},
        )


class StatsResource:
    """Typed wrappers for the `stats.*` operations."""

    operation_ids: tuple[str, ...] = (
        "stats_episode",
        "stats_season",
        "stats_show",
    )

    def __init__(self, execute: Callable[..., OperationResult]) -> None:
        self._execute = execute

    def episode(self, episode_id: UUID | str) -> OperationResult:
        """Stats Episode (`stats_episode`)."""
        return self._execute(
            "stats_episode",
            path_params={"episode_id": episode_id},
        )

    def season(self, show_id: UUID | str, season_id: UUID | str) -> OperationResult:
        """Stats Season (`stats_season`)."""
        return self._execute(
            "stats_season",
            path_params={"show_id": show_id, "season_id": season_id},
        )

    def show(self, show_id: UUID | str) -> OperationResult:
        """Stats Show (`stats_show`)."""
        return self._execute(
            "stats_show",
            path_params={"show_id": show_id},
        )


class EpisodesResource:
    """Typed wrappers for the `episodes.*` operations."""

    operation_ids: tuple[str, ...] = (
        "episodes_list",
        "episodes_create",
        "episodes_get",
        "episodes_delete",
        "episodes_move_to_season",
        "episodes_set_source_kind",
        "episodes_ingest",
        "episodes_analyze",
    )

    def __init__(self, execute: Callable[..., OperationResult]) -> None:
        self._execute = execute

    def list(
        self, show_id: UUID | str, *, limit: int | None = None, offset: int | None = None
    ) -> OperationResult:
        """Episodes List (`episodes_list`)."""
        return self._execute(
            "episodes_list",
            path_params={"show_id": show_id},
            query={"limit": limit, "offset": offset},
        )

    def create(self, show_id: UUID | str, body: EpisodeCreate) -> OperationResult:
        """Episodes Create (`episodes_create`)."""
        return self._execute(
            "episodes_create",
            path_params={"show_id": show_id},
            body=body,
        )

    def get(self, episode_id: UUID | str) -> OperationResult:
        """Episodes Get (`episodes_get`)."""
        return self._execute(
            "episodes_get",
            path_params={"episode_id": episode_id},
        )

    def delete(self, episode_id: UUID | str) -> OperationResult:
        """Episodes Delete (`episodes_delete`)."""
        return self._execute(
            "episodes_delete",
            path_params={"episode_id": episode_id},
        )

    def move_to_season(self, episode_id: UUID | str, body: EpisodeSeasonUpdate) -> OperationResult:
        """Episodes Move To Season (`episodes_move_to_season`)."""
        return self._execute(
            "episodes_move_to_season",
            path_params={"episode_id": episode_id},
            body=body,
        )

    def set_source_kind(
        self, episode_id: UUID | str, source_id: UUID | str, body: SourceKindUpdate
    ) -> OperationResult:
        """Episodes Set Source Kind (`episodes_set_source_kind`)."""
        return self._execute(
            "episodes_set_source_kind",
            path_params={"episode_id": episode_id, "source_id": source_id},
            body=body,
        )

    def ingest(self, episode_id: UUID | str, body: EpisodeIngest) -> OperationResult:
        """Episodes Ingest (`episodes_ingest`)."""
        return self._execute(
            "episodes_ingest",
            path_params={"episode_id": episode_id},
            body=body,
        )

    def analyze(self, episode_id: UUID | str) -> OperationResult:
        """Episodes Analyze (`episodes_analyze`)."""
        return self._execute(
            "episodes_analyze",
            path_params={"episode_id": episode_id},
        )


class ResourcesResource:
    """Typed wrappers for the `resources.*` operations."""

    operation_ids: tuple[str, ...] = (
        "resources_list",
        "resources_update",
        "resources_archive",
        "resources_restore",
    )

    def __init__(self, execute: Callable[..., OperationResult]) -> None:
        self._execute = execute

    def list(
        self,
        show_id: UUID | str,
        *,
        kind: str | None = None,
        include_archived: bool | None = None,
        limit: int | None = None,
        offset: int | None = None,
    ) -> OperationResult:
        """Resources List (`resources_list`)."""
        return self._execute(
            "resources_list",
            path_params={"show_id": show_id},
            query={
                "kind": kind,
                "include_archived": include_archived,
                "limit": limit,
                "offset": offset,
            },
        )

    def update(
        self, show_id: UUID | str, resource_id: UUID | str, body: ResourceUpdate
    ) -> OperationResult:
        """Resources Update (`resources_update`)."""
        return self._execute(
            "resources_update",
            path_params={"show_id": show_id, "resource_id": resource_id},
            body=body,
        )

    def archive(self, show_id: UUID | str, resource_id: UUID | str) -> OperationResult:
        """Resources Archive (`resources_archive`)."""
        return self._execute(
            "resources_archive",
            path_params={"show_id": show_id, "resource_id": resource_id},
        )

    def restore(self, show_id: UUID | str, resource_id: UUID | str) -> OperationResult:
        """Resources Restore (`resources_restore`)."""
        return self._execute(
            "resources_restore",
            path_params={"show_id": show_id, "resource_id": resource_id},
        )


class SeasonsResource:
    """Typed wrappers for the `seasons.*` operations."""

    operation_ids: tuple[str, ...] = (
        "seasons_create",
        "seasons_list",
        "seasons_rename",
        "seasons_delete",
    )

    def __init__(self, execute: Callable[..., OperationResult]) -> None:
        self._execute = execute

    def create(self, show_id: UUID | str, body: SeasonCreate) -> OperationResult:
        """Seasons Create (`seasons_create`)."""
        return self._execute(
            "seasons_create",
            path_params={"show_id": show_id},
            body=body,
        )

    def list(self, show_id: UUID | str) -> OperationResult:
        """Seasons List (`seasons_list`)."""
        return self._execute(
            "seasons_list",
            path_params={"show_id": show_id},
        )

    def rename(
        self, show_id: UUID | str, season_id: UUID | str, body: SeasonUpdate
    ) -> OperationResult:
        """Seasons Rename (`seasons_rename`)."""
        return self._execute(
            "seasons_rename",
            path_params={"show_id": show_id, "season_id": season_id},
            body=body,
        )

    def delete(self, show_id: UUID | str, season_id: UUID | str) -> OperationResult:
        """Seasons Delete (`seasons_delete`)."""
        return self._execute(
            "seasons_delete",
            path_params={"show_id": show_id, "season_id": season_id},
        )
