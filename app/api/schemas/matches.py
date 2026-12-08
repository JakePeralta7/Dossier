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
    voiceprint: bool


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


class MatchMerge(APIModel):
    """Move every turn from one cluster into another."""

    from_cluster: str = Field(min_length=1, max_length=200)
    into_cluster: str = Field(min_length=1, max_length=200)


class MatchMergeOut(APIModel):
    from_cluster: str
    into_cluster: str
    moved_turns: int


class MatchSplit(APIModel):
    """Move selected turns of a cluster into a new (or named) cluster."""

    turn_ids: list[UUID] = Field(min_length=1)
    new_cluster: str | None = Field(default=None, min_length=1, max_length=200)


class MatchSplitOut(APIModel):
    cluster: str
    moved: int


class EnrollRequest(APIModel):
    episode_id: UUID
    cluster: str = Field(min_length=1, max_length=200)


__all__ = [
    "EnrollRequest",
    "MatchMerge",
    "MatchMergeOut",
    "MatchOut",
    "MatchOverviewOut",
    "MatchSplit",
    "MatchSplitOut",
    "MatchUpsert",
]
