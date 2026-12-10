"""arq worker settings, task wrapping and startup wiring.

Importing this module registers every task (``app.queue.tasks`` is imported for
its side effects), so ``functions`` is derived from ``TASK_REGISTRY`` and adding a
task never edits this file. Import never connects to Postgres or Valkey;
``on_startup`` runs the registry checks, freezes the registries (including the
detection/embedding backend registries) and resolves the configured backend
names without loading any model.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any
from uuid import UUID

from arq.connections import RedisSettings
from arq.typing import WorkerCoroutine
from arq.worker import Function, func

from app.checks import (
    freeze_registries,
    validate_backends,
    validate_registries,
    validate_tasks,
)
from app.checks import (
    run as run_checks,
)
from app.config import settings
from app.core.redact import redact_paths
from app.db.session import engine
from app.edit.runner import FilmCraftRunner
from app.queue import tasks as _tasks  # noqa: F401  (populate TASK_REGISTRY)
from app.queue.registry import TASK_REGISTRY, TaskSpec
from app.services.jobs import JobService
from app.services.uow import open_uow

logger = logging.getLogger("dossier.worker")


def _job_id(ctx: dict[Any, Any]) -> UUID | None:
    raw = ctx.get("job_id")
    if not raw:
        return None
    try:
        return UUID(str(raw))
    except ValueError:
        logger.warning("task context has a non-UUID job_id %r; no job row", raw)
        return None


async def _transition(job_id: UUID, outcome: str, message: str = "") -> None:
    """Move the Postgres row without failing the task on a logging hiccup."""

    try:
        async with open_uow() as uow:
            service = JobService(uow)
            if outcome == "running":
                await service.mark_running(job_id)
            elif outcome == "succeeded":
                await service.mark_succeeded(job_id)
            elif outcome == "failed":
                await service.mark_failed(job_id, message)
            else:  # pragma: no cover - internal misuse
                raise ValueError(f"unknown job outcome {outcome!r}")
    except Exception:  # noqa: BLE001 - the task result matters more than the row
        logger.exception("could not mark job %s %s", job_id, outcome)


def wrap_task(kind: str, spec: TaskSpec) -> WorkerCoroutine:
    """Wrap one registered task so every run transitions its Postgres row.

    queued -> running -> succeeded on success. A failed attempt marks the row
    ``failed`` only on the final try (``ctx["job_try"] >= spec.max_tries``);
    earlier attempts leave it ``running`` so arq's retry can transition
    running -> running and the row is not reported dead while it will run again.
    A cancellation never transitions the row: the API's cancel endpoint has
    already compare-and-set it to ``cancelled`` when the user asked, and a
    worker shutdown must leave it active for a retry or the reconciler. Only the
    wrapper writes transitions; the task body reports progress through
    ``JobService``.
    """

    async def wrapped(ctx: dict[Any, Any], *args: Any, **kwargs: Any) -> Any:
        job_id = _job_id(ctx)
        if job_id is not None:
            await _transition(job_id, "running")
        try:
            result = await spec.func(ctx, *args, **kwargs)
        except asyncio.CancelledError:
            logger.info(
                "task %s cancelled (job %s); leaving the row for the cancel "
                "endpoint or a retry",
                kind,
                job_id,
            )
            raise
        except Exception as exc:
            attempt = int(ctx.get("job_try", 1))
            # The job row and the retry log line are operator/API-visible, so
            # they never carry a host path an exception message may embed
            # (a model path, a FilmCraft staging path in a stderr tail).
            # Centralizing the redaction here covers every task kind; the
            # sanctioned detail stays in the workspace diagnostics files.
            detail = f"{type(exc).__name__}: {redact_paths(str(exc))}"
            if job_id is not None and attempt >= spec.max_tries:
                await _transition(job_id, "failed", detail)
            elif job_id is not None:
                logger.warning(
                    "task %s attempt %d/%d failed (job %s); retry pending: %s",
                    kind,
                    attempt,
                    spec.max_tries,
                    job_id,
                    detail,
                )
            raise
        else:
            if job_id is not None:
                await _transition(job_id, "succeeded")
            return result

    wrapped.__qualname__ = f"task_{kind}"
    return wrapped


def worker_functions() -> list[Function]:
    """The arq function list for this worker's registry snapshot."""

    return [
        func(
            wrap_task(kind, spec),
            name=kind,
            timeout=spec.timeout_s,
            max_tries=spec.max_tries,
            keep_result=spec.keep_result_s,
        )
        for kind, spec in TASK_REGISTRY.items()
    ]


async def on_startup(ctx: dict[str, Any]) -> None:
    """Validate, freeze and resolve once per worker process.

    Dev runs the same full ``app.checks.run()`` as the API (registry + schema).
    Prod trusts the one-shot ``migrate`` service for schema and validates the
    model/repository/task registries here. Backend names are validated through
    ``app.checks.validate_backends()``, which is the M3b seam.
    """

    if settings.queue_name not in settings.queue_name_set:
        raise RuntimeError(
            f"DOSSIER_QUEUE_NAME {settings.queue_name!r} is not one of "
            f"{sorted(settings.queue_name_set)}"
        )

    # Only the edit worker may spawn the FilmCraft CLI: a missing or wrong
    # binary must fail startup, not the first render. Every other queue stays
    # independent of the 100 MB CLI and its image.
    if settings.queue_name == "edit":
        await FilmCraftRunner(settings.filmcraft_cli_path).ensure_version(
            settings.filmcraft_expected_version
        )

    if settings.env == "dev":
        if run_checks() != 0:
            raise RuntimeError("worker startup checks failed")
    else:
        from app.media.roots import validate_media_roots

        errors = (
            validate_registries()
            + validate_tasks()
            + validate_backends()
            + validate_media_roots()
        )
        if errors:
            raise RuntimeError("worker registry check failed: " + "; ".join(errors))

    # Model download cache (Phase 5): with the models backend on s3 the
    # bucket is authoritative, so fill ``models_dir`` before any job can
    # construct a backend from a settings path. A missing/unreadable bucket
    # copy fails startup here - fail closed, never a half-loaded worker.
    # Local mode skips this entirely (files on the volume, as today). Setup
    # mode also skips it: backend=s3 with no bucket configured yet (the
    # wizard has not run) must not crash-loop the worker - the live resolver
    # picks the persisted config up on the next factory construction.
    if settings.storage_backend_models == "s3":
        from app.core.exceptions import StorageError
        from app.storage import models_store_or_none, resolve_s3_config
        from app.storage.models import ensure_configured_models

        if not resolve_s3_config(settings).configured:
            logger.warning(
                "model download cache: s3 models backend requested but no "
                "bucket is configured yet (setup incomplete); skipping "
                "materialization"
            )
        else:
            store = models_store_or_none(settings)
            if store is None:  # pragma: no cover - the s3 branch always builds
                raise RuntimeError("model download cache: object store unavailable")
            try:
                materialized = await ensure_configured_models(store, settings)
            except StorageError as exc:
                raise RuntimeError(f"model download cache: {exc.message}") from None
            logger.info(
                "model download cache ready: %d file(s) materialized", len(materialized)
            )

    freeze_registries()
    ctx["queue_name"] = settings.queue_name
    logger.info(
        "worker ready: queue=%s tasks=%d",
        settings.queue_name,
        len(TASK_REGISTRY),
    )


async def on_shutdown(_ctx: dict[str, Any]) -> None:
    await engine.dispose()


class WorkerSettings:
    functions = worker_functions()
    queue_name = settings.queue_name
    redis_settings = RedisSettings.from_dsn(settings.valkey_url)
    on_startup = on_startup
    on_shutdown = on_shutdown
    allow_abort_jobs = True
    max_jobs = settings.worker_max_jobs
    keep_result = 0
    job_completion_wait = 30


__all__ = [
    "WorkerSettings",
    "on_shutdown",
    "on_startup",
    "wrap_task",
    "worker_functions",
]
