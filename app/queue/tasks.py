"""Queue task handlers.

Every handler is ``async def (ctx, ...)``, opens its own UnitOfWork through the
service-layer factory and calls a service. No handler imports a repository or
builds SQL. Registration is the only wiring: ``WorkerSettings`` derives its arq
function list from :data:`~app.queue.registry.TASK_REGISTRY`.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any
from uuid import UUID

from app.config import settings
from app.media.probe import ProbeResult, probe_async
from app.media.storage import resolve_under
from app.queue.registry import register_task
from app.services.ingest import IngestService
from app.services.jobs import JobService
from app.services.uow import open_uow

logger = logging.getLogger("dossier.tasks")


async def report_progress(
    ctx: dict[str, Any], progress: float, message: str = ""
) -> None:
    """Write progress through the service layer.

    A failed progress write must not kill an otherwise healthy long task, so it
    is logged rather than raised; the wrapper's final transition is the durable
    record.
    """

    job_id = ctx.get("job_id")
    if not job_id:
        return
    try:
        async with open_uow() as uow:
            await JobService(uow).progress(UUID(str(job_id)), progress, message)
    except Exception:  # noqa: BLE001 - progress is diagnostic, not the result
        logger.warning("could not record progress for job %s", job_id, exc_info=True)


@register_task("noop", queue="cpu", timeout_s=60, max_tries=1)
async def noop(ctx: dict[str, Any], tag: str | None = None) -> dict[str, object]:
    """Trivial task used by the worker smoke test and the API tests.

    ``tag`` only feeds the input hash, so repeated smoke runs are distinct.
    """

    await report_progress(ctx, 0.5, "noop running")
    return {"ok": True, "tag": tag}


@register_task("probe_source", queue="cpu", timeout_s=300, max_tries=2)
async def probe_source(ctx: dict[str, Any], path: str) -> dict[str, object]:
    """Cheap ffprobe of one file beneath the datasets directory."""

    try:
        target = resolve_under(Path(settings.datasets_dir), path)
    except ValueError as exc:
        raise ValueError(f"invalid source path {path!r}: {exc}") from exc

    await report_progress(ctx, 0.1, f"probing {path}")
    result = await probe_async(target)
    await report_progress(ctx, 1.0, f"probed {path}")
    return _probe_payload(path, result)


@register_task("ingest_episode", queue="cpu", timeout_s=6 * 3600, max_tries=1)
async def ingest_episode(
    ctx: dict[str, Any],
    episode_id: str,
    source_path: str | None = None,
) -> dict[str, object]:
    """Re-run ingest for a pending/failed episode through the M2 service."""

    await report_progress(ctx, 0.05, "ingest started")
    async with open_uow() as uow:
        episode = await IngestService(uow).ingest(
            UUID(str(episode_id)), source_path=source_path
        )
        return {
            "episode_id": str(episode.id),
            "status": episode.status,
            "source_count": len(episode.sources),
        }


def _probe_payload(path: str, result: ProbeResult) -> dict[str, object]:
    video = result.video
    audio = result.audio
    return {
        "path": path,
        "format": result.format_name,
        "duration_s": result.duration_s,
        "size_bytes": result.size_bytes,
        "video": (
            None
            if video is None
            else {
                "codec": video.codec,
                "width": video.width,
                "height": video.height,
                "fps": video.fps,
            }
        ),
        "audio": (
            None
            if audio is None
            else {
                "codec": audio.codec,
                "sample_rate": audio.sample_rate,
                "channels": audio.channels,
            }
        ),
        "warnings": list(result.warnings),
    }


__all__ = ["ingest_episode", "noop", "probe_source", "report_progress"]
