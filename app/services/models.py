"""Training/eval run use cases.

A run is a ``model`` row plus one queue job. The model row carries the run
identity ``(kind, name, version)`` and the metrics the train worker writes; the
job row is the durable queue handle. Both are created in one transaction, and
the job input hash makes repeating the same request idempotent.

This module is transport-neutral: it raises domain errors and never imports
FastAPI. Queue enqueue is the router's concern, using the task params returned
here.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from sqlalchemy.exc import IntegrityError

from app.core.exceptions import ConflictError, InvalidOperationError
from app.core.ids import new_uuid7
from app.models.episode import Episode
from app.models.job import Job
from app.models.model import Model
from app.repositories.model import ModelRepository
from app.services.base import BaseService, PageResult
from app.services.jobs import JobService

RUN_KINDS = ("voice", "face", "asd")
RUN_TASKS = ("eval", "train")
TRAIN_JOB_KINDS = ("train_voice", "train_asd")

# Supported combinations. Eval covers every model kind; training is limited to
# the two recipes that exist (face fine-tuning is deliberately deferred to v2).
_TASK_KINDS: dict[str, dict[str, str]] = {
    "eval": {"voice": "eval_run", "face": "eval_run", "asd": "eval_run"},
    "train": {"voice": "train_voice", "asd": "train_asd"},
}


@dataclass(frozen=True, slots=True)
class TrainingRun:
    """A created/reused model row, its job, and the kwargs arq needs."""

    model: Model
    job: Job
    task_params: dict[str, Any]


class TrainingRunService(BaseService):
    """Create, list and inspect training/eval runs."""

    async def create_run(
        self,
        *,
        kind: str,
        name: str,
        version: str,
        task: str = "eval",
        episode_id: UUID | None = None,
        params: Mapping[str, Any] | None = None,
    ) -> TrainingRun:
        """Create (or reuse) the model and job for one run request.

        ``task``/``kind`` combinations outside :data:`_TASK_KINDS` are a 422.
        A model with the same unique identity is reused; the job is reused when
        the task input (model id, episode and params) is identical.
        """

        job_kind = self._task_for(task, kind)
        clean_name = name.strip()
        clean_version = version.strip()
        if not clean_name:
            raise InvalidOperationError("a run needs a non-empty name")
        if not clean_version:
            raise InvalidOperationError("a run needs a non-empty version")

        if episode_id is not None:
            await self._uow.repository(Episode).require(episode_id)

        run_params = dict(params or {})
        # Local directory params are validated-then-discarded by the worker
        # (the bucket is authoritative; runs/models stage in scratch), so
        # reject them here instead of silently ignoring the caller's values.
        for dead in ("datasets_dir", "runs_dir", "models_dir"):
            if dead in run_params:
                raise InvalidOperationError(
                    f"training param {dead!r} is not supported; datasets, "
                    "runs and models live in the object store"
                )
        models = self._uow.repo(ModelRepository)
        jobs = JobService(self._uow)

        try:
            model, job = await self._create_atomically(
                models,
                jobs,
                job_kind=job_kind,
                kind=kind,
                name=clean_name,
                version=clean_version,
                episode_id=episode_id,
                run_params=run_params,
            )
        except IntegrityError:
            # Two identical requests raced on the unique identity. The
            # transaction is already rolled back; reuse the winner and retry
            # just the job half.
            existing = await models.by_identity(kind, clean_name, clean_version)
            if existing is None:
                raise
            job = await self._job_for(
                jobs,
                model=existing,
                job_kind=job_kind,
                episode_id=episode_id,
                run_params=run_params,
            )
            model = existing

        return TrainingRun(
            model=model,
            job=job,
            task_params=self._task_params(model, episode_id, run_params),
        )

    async def _create_atomically(
        self,
        models: ModelRepository,
        jobs: JobService,
        *,
        job_kind: str,
        kind: str,
        name: str,
        version: str,
        episode_id: UUID | None,
        run_params: dict[str, Any],
    ) -> tuple[Model, Job]:
        async with self._uow.transaction():
            model = await models.by_identity(kind, name, version)
            if model is None:
                model = await models.add(
                    Model(
                        id=new_uuid7(),
                        kind=kind,
                        name=name,
                        version=version,
                        path=_model_path(run_params),
                        dim=_optional_int(run_params.get("dim"), "dim"),
                        normalized=_optional_bool(
                            run_params.get("normalized"), "normalized", default=True
                        ),
                        metrics={},
                    )
                )
            elif job_kind in TRAIN_JOB_KINDS and model.metrics:
                # A registered artifact's metrics (including lineage) are
                # immutable. Re-running the same identity would overwrite them,
                # so the caller must bump the version. Eval runs may still be
                # repeated against an existing row.
                raise ConflictError(
                    f"{kind}/{name}/{version} already has recorded metrics; "
                    "bump the version to register a new artifact"
                )
            job = await self._job_for(
                jobs,
                model=model,
                job_kind=job_kind,
                episode_id=episode_id,
                run_params=run_params,
            )
        return model, job

    async def _job_for(
        self,
        jobs: JobService,
        *,
        model: Model,
        job_kind: str,
        episode_id: UUID | None,
        run_params: dict[str, Any],
    ) -> Job:
        return await jobs.create(
            job_kind,
            episode_id=episode_id,
            params=self._task_params(model, episode_id, run_params),
        )

    @staticmethod
    def _task_params(
        model: Model, episode_id: UUID | None, run_params: dict[str, Any]
    ) -> dict[str, Any]:
        """The arq kwargs; also the job input hash (model id is its identity)."""

        return {
            "model_id": str(model.id),
            "episode_id": None if episode_id is None else str(episode_id),
            "params": dict(run_params),
        }

    @staticmethod
    def _task_for(task: str, kind: str) -> str:
        kinds = _TASK_KINDS.get(task)
        if kinds is None:
            raise InvalidOperationError(
                f"unknown run task {task!r}; expected eval or train"
            )
        job_kind = kinds.get(kind)
        if job_kind is None:
            supported = ", ".join(sorted(kinds))
            raise InvalidOperationError(
                f"{task} runs do not support kind {kind!r}; expected one of "
                f"{supported}"
            )
        return job_kind

    # ------------------------------------------------------------------ reads

    async def list_runs(
        self, *, kind: str | None = None, limit: int = 100, offset: int = 0
    ) -> PageResult[Model]:
        if kind is not None and kind not in RUN_KINDS:
            raise InvalidOperationError(
                f"unknown model kind {kind!r}; expected one of "
                f"{', '.join(RUN_KINDS)}"
            )
        models = self._uow.repo(ModelRepository)
        return PageResult(
            items=await models.filtered(kind=kind, limit=limit, offset=offset),
            total=await models.count_filtered(kind=kind),
        )

    async def detail(self, model_id: UUID) -> Model:
        return await self._uow.repo(ModelRepository).require(model_id)

    @staticmethod
    def queue_for(kind: str) -> str:
        return JobService.queue_for(kind)


def _model_path(params: Mapping[str, Any]) -> str:
    value = params.get("model_path")
    if value is None:
        return ""
    if not isinstance(value, str):
        raise InvalidOperationError("params.model_path must be a string")
    return value


def _optional_int(value: Any, label: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidOperationError(f"params.{label} must be an integer")
    return value


def _optional_bool(value: Any, label: str, *, default: bool) -> bool:
    if value is None:
        return default
    if not isinstance(value, bool):
        raise InvalidOperationError(f"params.{label} must be a boolean")
    return value


__all__ = ["RUN_KINDS", "RUN_TASKS", "TrainingRun", "TrainingRunService"]
