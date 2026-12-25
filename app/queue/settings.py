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
from app.core.logging import install_json_logging
from app.core.plugin_registry import PluginSpec
from app.core.redact import redact_paths
from app.db.session import engine
from app.edit.runner import FilmCraftRunner
from app.queue import tasks as _tasks  # noqa: F401  (populate TASK_REGISTRY)
from app.queue.registry import TASK_REGISTRY, TaskSpec
from app.services.jobs import JobService
from app.services.settings_store import (
    initialize_settings_store,
    refresh_runtime_settings_async,
)
from app.services.uow import open_uow

logger = logging.getLogger("dossier.worker")

# DT8 JSON logging: route the root sink through the JSON formatter now
# (covers run_worker-style launches); on_startup re-runs it after arq's
# CLI dictConfig, which is applied after this module is imported.
install_json_logging()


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


def wrap_task(kind: str, spec: TaskSpec | PluginSpec) -> WorkerCoroutine:
    """Wrap one task spec so every run transitions its Postgres row.

    ``PluginSpec`` wrappers (the composed catalog path) invoke the handler
    through ``PluginCatalog.create``; a direct ``TaskSpec`` from tests invokes
    through ``PluginCatalog.create_spec``. Both run inside the same handler
    seam, so no call site invokes ``spec.func`` directly.

    queued -> running -> succeeded on success. A failed attempt marks the row
    ``failed`` only on the final try (``ctx["job_try"] >= max_tries``); earlier
    attempts leave it ``running`` so arq's retry can transition running ->
    running and the row is not reported dead while it will run again. A
    cancellation never transitions the row: the API's cancel endpoint has
    already compare-and-set it to ``cancelled`` when the user asked, and a
    worker shutdown must leave it active for a retry or the reconciler. Only the
    wrapper writes transitions; the task body reports progress through
    ``JobService``.
    """

    max_tries = spec.retry.max_tries if isinstance(spec, PluginSpec) else spec.max_tries

    async def _invoke(ctx: dict[Any, Any], *args: Any, **kwargs: Any) -> Any:
        from app.composition import create_task, create_task_spec

        if isinstance(spec, PluginSpec):
            return await create_task(kind, ctx, *args, **kwargs)
        live = TASK_REGISTRY.try_get(kind)
        if live is spec or (live is not None and live.func is spec.func):
            return await create_task(kind, ctx, *args, **kwargs)
        return await create_task_spec(kind, spec, ctx, *args, **kwargs)

    async def wrapped(ctx: dict[Any, Any], *args: Any, **kwargs: Any) -> Any:
        await refresh_runtime_settings_async(settings, ensure_legacy=False)
        job_id = _job_id(ctx)
        if job_id is not None:
            await _transition(job_id, "running")
        try:
            result = await _invoke(ctx, *args, **kwargs)
        except asyncio.CancelledError:
            logger.info(
                "task %s cancelled (job %s); leaving the row for the cancel endpoint or a retry",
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
            if job_id is not None and attempt >= max_tries:
                await _transition(job_id, "failed", detail)
            elif job_id is not None:
                logger.warning(
                    "task %s attempt %d/%d failed (job %s); retry pending: %s",
                    kind,
                    attempt,
                    max_tries,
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
    """The arq function list for this worker's composed task catalog snapshot."""

    from app.composition import get_catalog

    functions: list[Function] = []
    for kind, spec in get_catalog("tasks").items():
        functions.append(
            func(
                wrap_task(kind, spec),
                name=kind,
                timeout=spec.resources.timeout_s if spec.resources.timeout_s is not None else 3600,
                max_tries=spec.retry.max_tries,
                keep_result=(
                    spec.resources.keep_result_s if spec.resources.keep_result_s is not None else 0
                ),
            )
        )
    return functions


async def on_startup(ctx: dict[str, Any]) -> None:
    """Validate, freeze and resolve once per worker process.

    Dev runs the same full ``app.checks.run()`` as the API (registry + schema).
    Prod trusts the one-shot ``migrate`` service for schema and validates the
    model/repository/task registries here. Backend names are validated through
    ``app.checks.validate_backends()``, which is the M3b seam.
    """

    # After arq's CLI dictConfig (DT8): re-route its handler to JSON.
    install_json_logging()
    await initialize_settings_store(settings)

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
        errors = validate_registries() + validate_tasks() + validate_backends()
        if errors:
            raise RuntimeError("worker registry check failed: " + "; ".join(errors))

    # Model download cache: the bucket is authoritative, so fill
    # ``models_dir`` before any job can construct a backend from a settings
    # path. A missing/unreadable bucket copy fails startup here - fail
    # closed, never a half-loaded worker. Setup mode skips it: with no
    # bucket configured yet (the wizard has not run) the worker must not
    # crash-loop - the live resolver picks the persisted config up on the
    # next factory construction.
    from app.core.exceptions import StorageError
    from app.storage import models_store, resolve_s3_config
    from app.storage.models import ensure_configured_models

    if not resolve_s3_config(settings).configured:
        logger.warning(
            "model download cache: no bucket is configured yet "
            "(setup incomplete); skipping materialization"
        )
    else:
        store = models_store(settings)
        try:
            materialized = await ensure_configured_models(store, settings)
        except StorageError as exc:
            raise RuntimeError(f"model download cache: {exc.message}") from None
        logger.info("model download cache ready: %d file(s) materialized", len(materialized))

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
