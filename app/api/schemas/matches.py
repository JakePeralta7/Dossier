"""Mapping, enrollment and export request/response models."""

from __future__ import annotations

from uuid import UUID

from pydantic import Field

from app.api.schemas.common import APIModel


class MatchOverviewOut(APIModel):
    cluster: str
    match_id: UUID | None = None
    person_id: UUID | None = None
    person_name: str | None = None
    face_track_id: UUID | None = None
    score: float
    margin: float
    method: str
    confirmed: bool
    turn_count: int
    duration_s: float


class MatchUpsert(APIModel):
    """Replace the match for ``cluster``.

    ``person_id``/``face_track_id`` are assignments as a whole: omitting or
    sending ``null`` clears that side. ``confirmed=true`` requires a person.
    """

    cluster: str = Field(min_length=1, max_length=200)
    person_id: UUID | None = None
    face_track_id: UUID | None = None
    confirmed: bool = False


class MatchOut(APIModel):
    id: UUID
    episode_id: UUID
    cluster: str
    person_id: UUID | None = None
    face_track_id: UUID | None = None
    score: float
    margin: float
    method: str
    confirmed: bool


class EnrollRequest(APIModel):
    episode_id: UUID
    cluster: str = Field(min_length=1, max_length=200)


__all__ = [
    "EnrollRequest",
    "MatchOut",
    "MatchOverviewOut",
    "MatchUpsert",
]
