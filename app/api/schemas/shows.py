"""Show request and response models."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import Field

from app.api.schemas.common import APIModel
from app.api.schemas.people import PersonOut


class ShowCreate(APIModel):
    name: str = Field(min_length=1, max_length=200)
    language: str = Field(default="he", max_length=16)


class ShowOut(APIModel):
    id: UUID
    name: str
    language: str
    created_at: datetime
    updated_at: datetime


class ShowDetailOut(ShowOut):
    people: list[PersonOut]
