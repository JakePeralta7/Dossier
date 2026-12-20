"""Typed resources for ``people``."""

from __future__ import annotations

from collections.abc import Callable
from uuid import UUID

from ..executor import OperationResult
from ..models import (
    EnrollRequest,
    PersonCreate,
    PersonUpdate,
    SeatUpsert,
)

__all__ = ["PeopleResource"]


class PeopleResource:
    """Typed wrappers for the `people.*` operations."""

    operation_ids: tuple[str, ...] = (
        "people_list",
        "people_create",
        "people_get",
        "people_update",
        "people_delete",
        "people_list_voiceprints",
        "people_set_seat",
        "people_enroll",
    )

    def __init__(self, execute: Callable[..., OperationResult]) -> None:
        self._execute = execute

    def list(
        self,
        *,
        show_id: UUID | str | None = None,
        search: str | None = None,
        limit: int | None = None,
        offset: int | None = None,
    ) -> OperationResult:
        """People List (`people_list`)."""
        return self._execute(
            "people_list",
            query={"show_id": show_id, "search": search, "limit": limit, "offset": offset},
        )

    def create(self, body: PersonCreate) -> OperationResult:
        """People Create (`people_create`)."""
        return self._execute(
            "people_create",
            body=body,
        )

    def get(self, person_id: UUID | str) -> OperationResult:
        """People Get (`people_get`)."""
        return self._execute(
            "people_get",
            path_params={"person_id": person_id},
        )

    def update(self, person_id: UUID | str, body: PersonUpdate) -> OperationResult:
        """People Update (`people_update`)."""
        return self._execute(
            "people_update",
            path_params={"person_id": person_id},
            body=body,
        )

    def delete(self, person_id: UUID | str) -> OperationResult:
        """People Delete (`people_delete`)."""
        return self._execute(
            "people_delete",
            path_params={"person_id": person_id},
        )

    def list_voiceprints(self, person_id: UUID | str) -> OperationResult:
        """People List Voiceprints (`people_list_voiceprints`)."""
        return self._execute(
            "people_list_voiceprints",
            path_params={"person_id": person_id},
        )

    def set_seat(self, person_id: UUID | str, camera_key: str, body: SeatUpsert) -> OperationResult:
        """People Set Seat (`people_set_seat`)."""
        return self._execute(
            "people_set_seat",
            path_params={"person_id": person_id, "camera_key": camera_key},
            body=body,
        )

    def enroll(self, person_id: UUID | str, body: EnrollRequest) -> OperationResult:
        """People Enroll (`people_enroll`)."""
        return self._execute(
            "people_enroll",
            path_params={"person_id": person_id},
            body=body,
        )
