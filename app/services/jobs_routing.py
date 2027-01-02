"""Enqueue routing for JobService: enqueue, enqueue_kwargs, queue_for.

Stage collaborator of the JobService facade (app.services.jobs).
queue_for takes the facade module's settings object explicitly so
patching app.services.jobs.settings keeps routing exactly as before.
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any
from uuid import UUID

from app.asr.base import cuda_requested
from app.config import Settings, settings
from app.core.exceptions import ConflictError
from app.models.job import Job
from app.repositories.job import JobRepository
from app.repositories.unit_of_work import UnitOfWork

if TYPE_CHECKING:
    from app.queue.client import JobQueue

from app.services.jobs_validation import (
    _DEVICE_KINDS,
    _UNCONDITIONAL_DEVICE_KINDS,
    LIVE_ARQ_STATUSES,
    _now,
    is_chain_root,
)
from app.services.task_catalog import TaskCatalog, default_task_catalog

logger = logging.getLogger("dossier.jobs")


def _catalog_queue(kind: str) -> str | None:
    """Queue from the plugin-catalog spec for kind (None means fall back).

    The composition catalog is built lazily on first use; importing it here
    (inside the call, after the task catalog resolves the kind) avoids an
    import cycle between the queue task modules and app.services. Every spec
    field access happens inside the try, so a malformed spec (e.g.
    resources=None or a queue that is not a non-empty string) returns None
    exactly like a missing spec or a catalog failure: the caller then falls
    back to the live TaskSpec queue instead of raising where the pre-existing
    logic returned a queue.
    """

    try:
        from app.composition import get_task_spec

        catalog_spec = get_task_spec(kind)
        if catalog_spec is None:
            return None
        queue = catalog_spec.resources.queue
    except Exception:  # noqa: BLE001 - catalog trouble must never change routing
        logger.debug("plugin catalog unavailable for %s; using legacy routing", kind)
        return None
    if not isinstance(queue, str) or not queue:
        return None
    return queue


class JobsRouting:
    """Stage collaborator of JobService."""

    def __init__(self, uow: UnitOfWork, *, catalog: TaskCatalog, settings: Settings) -> None:
        self._uow = uow
        self._catalog = catalog
        self._settings = settings

    def queue_for_kind(self, kind: str) -> str:
        """The arq queue for one kind, using this part's settings and catalog."""

        return self.queue_for(kind, _settings=self._settings, catalog=self._catalog)

    async def enqueue(
        self,
        job: Job,
        queue: JobQueue,
        params: Mapping[str, Any] | None = None,
    ) -> Job:
        """Enqueue a queued row and return the row the caller should report.

        ``enqueue_job`` returning ``None`` is ambiguous: an identical job may
        already be held by arq, or a previous finished job may have left the
        row behind. The arq status probe resolves it. The method never returns
        a ``queued`` row that no queue holds: that case is a
        :class:`ConflictError` (HTTP 409).
        """

        if job.status != "queued":
            return job
        if is_chain_root(job):
            # Defense in depth: a chain root must never reach arq, whichever
            # caller hands it over. The pump owns roots; stages enqueue.
            logger.warning("refusing to enqueue chain root %s to arq", job.id)
            return job
        queue_name = self.queue_for_kind(job.kind)
        enqueued = await queue.enqueue(
            kind=job.kind,
            queue=queue_name,
            job_id=job.id,
            params=self.enqueue_kwargs(job, params),
        )
        if enqueued:
            return await self._stamp_enqueued(job.id)
        state = await queue.status(job_id=job.id, queue=queue_name)
        if state in LIVE_ARQ_STATUSES:
            if job.enqueued_at is not None:
                # A live arq job already holds this id; record that fact once.
                return job
            # Fresh/reset row: a LIVE probe here is a stranded stale key
            # (an arq:in-progress:<id> key alone reports in_progress), not
            # a running incarnation - this row was never stamped enqueued.
            # Discard the stale traces and retry once.
            await queue.discard(job_id=job.id, queue=queue_name)
            retried = await queue.enqueue(
                kind=job.kind,
                queue=queue_name,
                job_id=job.id,
                params=self.enqueue_kwargs(job, params),
            )
            if retried:
                return await self._stamp_enqueued(job.id)
            state = await queue.status(job_id=job.id, queue=queue_name)
            if state in LIVE_ARQ_STATUSES:
                # A concurrent caller won the repopulated id; treat as held.
                return await self._stamp_enqueued(job.id)
        raise ConflictError(f"job {job.id} could not be enqueued; the queue no longer holds it")

    async def _stamp_enqueued(self, job_id: UUID) -> Job:
        """Record that a queue holds the row, then return the refreshed row."""

        jobs = self._uow.repo(JobRepository)
        async with self._uow.transaction():
            await jobs.transition(job_id, from_statuses=("queued",), enqueued_at=_now())
        fresh = await jobs.require(job_id)
        await self._uow.session.refresh(fresh)
        return fresh

    def enqueue_kwargs(self, job: Job, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Build the arq keyword arguments for one job.

        ``params`` defaults to the row's stored ``job.params``, which is what
        lets the reconciler re-enqueue without the route's transient data.
        Episode-scoped tasks declare ``episode_id`` in their signature, but some
        callers only know the id on the job row. Injecting it here, generically,
        keeps every router free of per-kind argument tables and never overrides
        an explicit value.

        A task without an ``episode_id`` parameter is untouched, so kinds such
        as ``export_roster_bundle`` keep exactly the params their router built.
        """

        # A transient None (an unrefreshed row) means "no stored params", while
        # an explicit {} is the caller asking for none; both become {}.
        source = job.params if params is None else params
        kwargs = dict(source or {})
        if job.episode_id is None or "episode_id" in kwargs:
            return kwargs

        spec = self._catalog.try_get(job.kind)
        if spec is None:
            return kwargs
        try:
            parameters = inspect.signature(spec.func).parameters
        except TypeError, ValueError:  # pragma: no cover - builtins have no signature
            return kwargs
        if "episode_id" in parameters:
            kwargs["episode_id"] = str(job.episode_id)
        return kwargs

    @staticmethod
    def queue_for(
        kind: str,
        *,
        _settings: Any | None = None,
        catalog: TaskCatalog | None = None,
    ) -> str:
        """The arq queue a kind is enqueued to (cancellation needs it too).

        With ``route_by_device`` enabled (experiment), the device setting
        decides: a kind with a device knob goes to ``gpu:0`` only when the
        knob selects a non-CPU device; otherwise it stays on ``cpu``. A
        GPU-queue kind without a device knob (its backends are CPU ONNX)
        falls back to ``cpu`` as well. On a CPU-only deployment every device
        is ``cpu``, so everything routes to ``cpu``. ``transcribe`` and
        the ``detect_asd*`` kinds are the exceptions: they are always device-routed
        (below), independent of the experiment flag.
        """

        effective_settings = _settings if _settings is not None else settings
        task_catalog = catalog if catalog is not None else default_task_catalog()
        spec = task_catalog.try_get(kind)
        if spec is None:
            return effective_settings.queue_name
        if kind == "transcribe":
            # An explicit CUDA device on the faster-whisper backend goes to
            # the GPU worker; everything else stays on the cpu queue. A
            # CPU-only deployment keeps asr_device=cpu (the default), so its
            # transcribe jobs never wait on a gpu:0 consumer that does not
            # exist. Sherpa stays on cpu: its CUDA provider is unverified
            # and it already batch-decodes there.
            if str(effective_settings.asr_backend) == "faster-whisper" and cuda_requested(
                str(effective_settings.asr_device)
            ):
                return "gpu:0"
            return "cpu"
        if kind in _UNCONDITIONAL_DEVICE_KINDS:
            # ASD scoring is the one stage with a real CUDA path, driven by
            # asd_device: non-cpu goes to the gpu:0 worker, cpu stays on the
            # cpu queue instead of serializing behind max_jobs=1 for nothing.
            unconditional_field = _DEVICE_KINDS[kind]
            device = str(getattr(effective_settings, unconditional_field, "cpu")).strip().lower()
            return "gpu:0" if device != "cpu" else "cpu"
        # Plugin-catalog consultation (spec-primary): when a catalog spec
        # is present its queue decides the generic tail; the live TaskSpec
        # queue is consulted only on a missing/malformed/unavailable spec
        # (_catalog_queue returns None in those cases). The transcribe and
        # unconditional branches above are deliberately untouched. Real
        # specs are derived equal to TaskSpec.queue, so this is zero-change
        # for every real kind; a disagreeing spec now actually routes.
        effective_queue = _catalog_queue(kind) or spec.queue
        if not effective_settings.route_by_device:
            return effective_queue
        device_field = _DEVICE_KINDS.get(kind)
        if device_field is not None:
            device = str(getattr(effective_settings, device_field, "cpu")).strip().lower()
            return "gpu:0" if device != "cpu" else "cpu"
        if effective_queue.startswith("gpu"):
            return "cpu"
        return effective_queue
