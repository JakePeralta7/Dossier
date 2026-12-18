"""Training/eval run request and response models."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import Field

from app.api.schemas.common import APIModel
from app.api.schemas.jobs import JobOut
from app.core.enums import ModelKind as CoreModelKind

ModelKind = Literal[CoreModelKind.VOICE, CoreModelKind.FACE, CoreModelKind.ASD]
RunTask = Literal["eval", "train"]


class ModelOut(APIModel):
    """A model/run row. Metrics are the train worker's report, verbatim."""

    id: UUID
    kind: ModelKind
    name: str
    version: str
    path: str
    dim: int | None = None
    normalized: bool
    metrics: dict[str, Any]
    created_at: datetime


class TrainingRunCreate(APIModel):
    """Start an eval or train run.

    ``params`` is passed to the train worker unchanged. Eval needs either
    ``episode_id`` or ``params.dataset_dir`` (a bucket-relative workspace
    prefix, not a local directory); the worker fails clearly when it
    has neither. Training support is per kind: voice and asd only. The
    local directory params ``datasets_dir``/``runs_dir``/``models_dir`` are
    rejected: the bucket is authoritative.
    """

    kind: ModelKind
    name: str = Field(min_length=1, max_length=200)
    version: str = Field(min_length=1, max_length=100)
    task: RunTask = "eval"
    episode_id: UUID | None = None
    params: dict[str, Any] = Field(default_factory=dict)


class TrainingRunOut(APIModel):
    """The accepted run: the durable model row and its queue job."""

    model: ModelOut
    job: JobOut


__all__ = [
    "ModelKind",
    "ModelOut",
    "RunTask",
    "TrainingRunCreate",
    "TrainingRunOut",
]
