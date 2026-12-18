"""Job transport schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import Field, field_validator

from app.api.schemas.common import APIModel
from app.core.enums import JobStatus as CoreJobStatus

JobStatus = Literal[
    CoreJobStatus.QUEUED,
    CoreJobStatus.RUNNING,
    CoreJobStatus.SUCCEEDED,
    CoreJobStatus.FAILED,
    CoreJobStatus.CANCELLED,
]


class JobCreate(APIModel):
    """Enqueue one registered task kind.

    ``params`` are passed to the task as keyword arguments. The input hash is
    built from the kind, the episode id and these params, so repeating the same
    request returns the existing job instead of creating a duplicate row.
    """

    kind: str = Field(min_length=1, max_length=100)
    episode_id: UUID | None = None
    params: dict[str, Any] = Field(default_factory=dict)

    @field_validator("params")
    @classmethod
    def _validate_params(cls, value: dict[str, Any]) -> dict[str, Any]:
        for key in value:
            if not key.isidentifier():
                raise ValueError(f"params key {key!r} is not an identifier")
            if key.startswith("_"):
                raise ValueError(f"params key {key!r} is reserved by arq; do not start with '_'")
        return value


class JobOut(APIModel):
    id: UUID
    episode_id: UUID | None = None
    kind: str
    status: JobStatus
    progress: float
    message: str
    # The validated task kwargs stored on the row; a retry re-enqueues these
    # exactly. Always an object (the column is NOT NULL with a '{}' default).
    params: dict[str, Any]
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None


__all__ = ["JobCreate", "JobOut", "JobStatus"]
