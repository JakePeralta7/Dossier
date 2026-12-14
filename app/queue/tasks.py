"""Queue task handlers.

Every handler is ``async def (ctx, ...)``, opens its own UnitOfWork through the
service-layer factory and calls a service. No handler imports a repository or
builds SQL. Registration is the only wiring: ``WorkerSettings`` derives its arq
function list from :data:`~app.queue.registry.TASK_REGISTRY`.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any
from uuid import UUID

from app.asr.base import cuda_requested
from app.config import settings
from app.queue.client import JobQueue
from app.queue.locks import gpu_lock
from app.queue.registry import register_task
from app.services.edit_build import EditBuildService
from app.services.edit_exports import EditExportService
from app.services.gc import ExportGcService, ResourceGcService
from app.services.jobs import JobService
from app.services.matches import MatchService
from app.services.pensieve import PensieveExportService
from app.services.tracks import TrackService
from app.services.transcribe import TranscribeService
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


def _reporter(
    ctx: dict[str, Any],
) -> Callable[[float, str], Awaitable[None]]:
    async def report(value: float, message: str = "") -> None:
        await report_progress(ctx, value, message)

    return report


@register_task("detect_faces", queue="cpu", timeout_s=3600, max_tries=1)
async def detect_faces(
    ctx: dict[str, Any],
    episode_id: str,
    source_id: str | None = None,
) -> dict[str, object]:
    """Sample the angles, cluster faces and write thumbnails (CPU only)."""

    await report_progress(ctx, 0.01, "face detection started")
    async with open_uow() as uow:
        service = TrackService(uow)
        tracks = await service.detect_faces(
            UUID(str(episode_id)),
            source_id=None if source_id is None else UUID(str(source_id)),
            progress=_reporter(ctx),
        )
        await service.refresh_speaker_resolution(UUID(str(episode_id)))
        return {
            "episode_id": str(episode_id),
            "track_count": len(tracks),
        }


@register_task("diarize_episode", queue="cpu", timeout_s=3600, max_tries=1)
async def diarize_episode(
    ctx: dict[str, Any], episode_id: str
) -> dict[str, object]:
    await report_progress(ctx, 0.01, "diarization started")
    async with open_uow() as uow:
        turns = await TrackService(uow).diarize(
            UUID(str(episode_id)), progress=_reporter(ctx)
        )
        return {
            "episode_id": str(episode_id),
            "turn_count": len(turns),
        }


@register_task("embed_voices", queue="cpu", timeout_s=3600, max_tries=1)
async def embed_voices(
    ctx: dict[str, Any], episode_id: str
) -> dict[str, object]:
    await report_progress(ctx, 0.01, "voice embedding started")
    async with open_uow() as uow:
        service = TrackService(uow)
        entries = await service.embed_voices(
            UUID(str(episode_id)), progress=_reporter(ctx)
        )
        await service.refresh_speaker_resolution(UUID(str(episode_id)))
        return {
            "episode_id": str(episode_id),
            "cluster_count": len(entries),
        }


@register_task("detect_asd", queue="gpu:0", timeout_s=6 * 3600, max_tries=1)
async def detect_asd(ctx: dict[str, Any], episode_id: str) -> dict[str, object]:
    """Score active speakers for one episode (no retries).

    The spec queue stays ``gpu:0``; ``JobService.queue_for`` routes by
    ``settings.asd_device`` (cpu -> cpu queue, non-cpu -> gpu:0) and the GPU
    lock is taken exactly on the non-cpu path, where the gpu:0 worker's
    max_jobs=1 already serializes and the fail-fast lock is the backstop.
    A cpu-device run never blocks the GPU lane.
    """

    return await _asd_task_body(ctx, episode_id, scope="all", refresh=True)


@register_task("detect_asd_program", queue="gpu:0", timeout_s=2 * 3600, max_tries=1)
async def detect_asd_program(ctx: dict[str, Any], episode_id: str) -> dict[str, object]:
    """Score and fuse the program angle only, then refresh resolution.

    Chain-internal companion of detect_asd (not a standalone UI kind):
    the program pass publishes the program entries and the fused turn
    scores so review-ready attribution is visible before the others
    tail runs. Device-aware routing and the conditional GPU lock are
    exactly as for detect_asd.
    """

    return await _asd_task_body(ctx, episode_id, scope="program", refresh=True)


@register_task("detect_asd_others", queue="gpu:0", timeout_s=4 * 3600, max_tries=1)
async def detect_asd_others(ctx: dict[str, Any], episode_id: str) -> dict[str, object]:
    """Score the non-program angles and merge their entries into asd.json.

    No fusion and no resolution refresh: fusion reads the program
    angle only, so the program pass already published the final turn
    values and a refresh here would be a no-op rewrite. Device-aware
    routing and the conditional GPU lock are exactly as for
    detect_asd.
    """

    return await _asd_task_body(ctx, episode_id, scope="others", refresh=False)


def _asd_uses_gpu() -> bool:
    """Whether this run scores on a non-cpu ASD device (and needs the lock)."""

    return str(settings.asd_device).strip().lower() != "cpu"


async def _asd_task_body(
    ctx: dict[str, Any], episode_id: str, *, scope: str, refresh: bool
) -> dict[str, object]:
    """Run one ASD scope under the GPU lock exactly on the non-cpu path."""

    if _asd_uses_gpu():
        async with gpu_lock(ctx, "0"):
            return await _run_detect_asd(ctx, episode_id, scope=scope, refresh=refresh)
    return await _run_detect_asd(ctx, episode_id, scope=scope, refresh=refresh)


async def _run_detect_asd(
    ctx: dict[str, Any],
    episode_id: str,
    *,
    scope: str = "all",
    refresh: bool = True,
) -> dict[str, object]:
    await report_progress(ctx, 0.01, "active-speaker scoring started")
    async with open_uow() as uow:
        service = TrackService(uow)
        scores = await service.detect_asd(
            UUID(str(episode_id)), progress=_reporter(ctx), scope=scope
        )
        if refresh:
            await service.refresh_speaker_resolution(UUID(str(episode_id)))
        return {
            "episode_id": str(episode_id),
            "scored_count": len(scores),
        }


@register_task("backfill_asd_tracks", queue="cpu", timeout_s=600, max_tries=1)
async def backfill_asd_tracks(
    ctx: dict[str, Any], episode_id: str
) -> dict[str, object]:
    """Re-link turns to face tracks from the stored ASD frame scores (CPU only)."""

    await report_progress(ctx, 0.01, "ASD backfill started")
    async with open_uow() as uow:
        service = TrackService(uow)
        linked = await service.backfill_asd_face_tracks(UUID(str(episode_id)))
        await service.refresh_speaker_resolution(UUID(str(episode_id)))
        await report_progress(ctx, 1.0, "ASD backfill complete")
        return {
            "episode_id": str(episode_id),
            "turn_count": linked,
        }


@register_task("embed_faces", queue="cpu", timeout_s=3600, max_tries=1)
async def embed_faces(ctx: dict[str, Any], episode_id: str) -> dict[str, object]:
    await report_progress(ctx, 0.01, "face embedding started")
    async with open_uow() as uow:
        updated = await TrackService(uow).embed_faces(
            UUID(str(episode_id)), progress=_reporter(ctx)
        )
        return {
            "episode_id": str(episode_id),
            "embedded_count": len(updated),
        }


@register_task("analyze_episode", queue="gpu:0", timeout_s=6 * 3600, max_tries=1)
async def analyze_episode(
    ctx: dict[str, Any],
    episode_id: str,
    include_asd: bool | None = None,
) -> dict[str, object]:
    """Run the complete review-ready analysis pipeline for one episode.

    Faces and thumbnails, speaker turns (per-mic VAD or diarization), and voice
    embeddings run in order. ``include_asd`` overrides ``DOSSIER_INCLUDE_ASD``
    for this run (the API passes nothing, so the setting decides). The
    individual tasks remain available for targeted re-runs from the UI.
    """

    async with gpu_lock(ctx, "0"), open_uow() as uow:
        result = await TrackService(uow).analyze(
            UUID(str(episode_id)),
            include_asd=include_asd,
            progress=_reporter(ctx),
        )
        await report_progress(ctx, 1.0, "analysis complete")
        return result


@register_task("filmcraft_build", queue="edit", timeout_s=15 * 60, max_tries=1)
async def filmcraft_build(
    ctx: dict[str, Any], episode_id: str
) -> dict[str, object]:
    """Build, finish and publish the canonical FilmCraft project for one episode."""

    await report_progress(ctx, 0.01, "FilmCraft build started")
    raw_job = ctx.get("job_id")
    async with open_uow() as uow:
        outcome = await EditBuildService(uow).build(
            UUID(str(episode_id)),
            job_id=UUID(str(raw_job)) if raw_job else None,
            progress=_reporter(ctx),
        )
    return {
        "revision": outcome.revision,
        "sha256": outcome.sha256,
        "cut_count": outcome.cut_count,
        "skipped_count": outcome.skipped_count,
    }


@register_task("filmcraft_render", queue="edit", timeout_s=10 * 60, max_tries=1)
async def filmcraft_render(
    ctx: dict[str, Any],
    episode_id: str,
    revision: int,
    seconds: list[float] | None = None,
    name: str | None = None,
) -> dict[str, object]:
    """Render QC stills of one stored revision (never mutates it)."""

    await report_progress(ctx, 0.01, "FilmCraft render started")
    raw_job = ctx.get("job_id")
    async with open_uow() as uow:
        outcome = await EditExportService(uow).render(
            UUID(str(episode_id)),
            revision,
            seconds=seconds,
            name=name,
            job_id=UUID(str(raw_job)) if raw_job else None,
            progress=_reporter(ctx),
        )
    result: dict[str, object] = {
        "revision": outcome.revision,
        "directory": outcome.directory,
        "still_count": len(outcome.stills),
        "stills": [
            {
                "name": still.name,
                "seconds": still.seconds,
                "width": still.width,
                "height": still.height,
                "bytes": still.size_bytes,
            }
            for still in outcome.stills
        ],
    }
    if outcome.generation is not None:
        result["generation"] = outcome.generation
    return result


@register_task("filmcraft_export", queue="edit", timeout_s=4 * 3600, max_tries=1)
async def filmcraft_export(
    ctx: dict[str, Any],
    episode_id: str,
    revision: int,
    name: str | None = None,
) -> dict[str, object]:
    """Export one stored revision to the exports volume, validated and published."""

    await report_progress(ctx, 0.01, "FilmCraft export started")
    raw_job = ctx.get("job_id")
    async with open_uow() as uow:
        outcome = await EditExportService(uow).export(
            UUID(str(episode_id)),
            revision,
            name=name,
            job_id=UUID(str(raw_job)) if raw_job else None,
            progress=_reporter(ctx),
        )
    return {
        "revision": outcome.revision,
        "name": outcome.name,
        "sha256": outcome.sha256,
        "size_bytes": outcome.size_bytes,
        "duration_s": outcome.duration_s,
        "width": outcome.width,
        "height": outcome.height,
        "fps": outcome.fps,
        "video_codec": outcome.video_codec,
        "audio_codec": outcome.audio_codec,
    }


@register_task("transcribe", queue="gpu:0", timeout_s=6 * 3600, max_tries=1)
async def transcribe(ctx: dict[str, Any], episode_id: str) -> dict[str, object]:
    """Transcribe one episode's program audio locally (no retries).

    ``JobService.queue_for`` routes this kind to ``gpu:0`` only when the
    faster-whisper backend is configured with an explicit CUDA device;
    otherwise it runs on the cpu queue. The GPU lock is taken exactly in
    the first case (this process is the gpu:0 worker and CUDA was
    requested), so a CPU fallback run never blocks the GPU lane. Model
    loading is expensive, so a failed run is re-driven by the operator
    instead of arq retrying it. The result carries counts only: no paths and
    no transcript text ever reach the job row.
    """

    await report_progress(ctx, 0.01, "transcription started")
    if _transcribe_uses_gpu():
        async with gpu_lock(ctx, "0"):
            return await _run_transcribe(ctx, episode_id)
    return await _run_transcribe(ctx, episode_id)


def _transcribe_uses_gpu() -> bool:
    """Whether this process will run ASR on CUDA (and must hold the GPU lock)."""

    return (
        settings.queue_name == "gpu:0"
        and str(settings.asr_backend) == "faster-whisper"
        and cuda_requested(str(settings.asr_device))
    )


async def _run_transcribe(ctx: dict[str, Any], episode_id: str) -> dict[str, object]:
    async with open_uow() as uow:
        outcome = await TranscribeService(uow).transcribe(
            UUID(str(episode_id)), progress=_reporter(ctx)
        )
        return {
            "language": outcome.language,
            "segments": outcome.segment_count,
            "srt_cues": outcome.srt_cue_count,
            "backend": outcome.backend,
        }


@register_task("export_labels", queue="cpu", timeout_s=600, max_tries=1)
async def export_labels(ctx: dict[str, Any], episode_id: str) -> dict[str, object]:
    """Write the confirmed labels to ``<episode>/labels/`` (CPU only)."""

    await report_progress(ctx, 0.01, "label export started")
    async with open_uow() as uow:
        result = await MatchService(uow).export_labels(
            UUID(str(episode_id)), progress=_reporter(ctx)
        )
        return {
            "episode_id": str(episode_id),
            "turn_count": result.turn_count,
            "person_count": result.person_count,
            "face_count": result.face_count,
        }


@register_task("export_pensieve", queue="cpu", timeout_s=600, max_tries=1)
async def export_pensieve(
    ctx: dict[str, Any],
    show_id: str,
    voice_model_id: str | None = None,
    asd_model_id: str | None = None,
    include_weights: bool = True,
) -> dict[str, object]:
    """Write the Pensieve handoff for one show (roster seed + thresholds + weights)."""

    await report_progress(ctx, 0.01, "Pensieve export started")
    async with open_uow() as uow:
        manifest = await PensieveExportService(uow).export(
            UUID(str(show_id)),
            voice_model_id=(
                None if voice_model_id is None else UUID(str(voice_model_id))
            ),
            asd_model_id=(
                None if asd_model_id is None else UUID(str(asd_model_id))
            ),
            include_weights=include_weights,
            progress=_reporter(ctx),
        )
        result: dict[str, object] = {
            "show_id": str(manifest.show_id),
            "person_count": manifest.person_count,
            "seat_count": manifest.seat_count,
            "mic_count": manifest.mic_count,
            "skipped_people": list(manifest.skipped_people),
            "weights": [weight.filename for weight in manifest.weights],
            "warnings": list(manifest.warnings),
        }
        if manifest.generation is not None:
            # Object-store mode has no local tree to consume (Phase 5
            # tooling retrieves it); the result states the generation.
            result["generation"] = manifest.generation
        return result


@register_task("gc_resources", queue="cpu", timeout_s=30 * 60, max_tries=1)
async def gc_resources(ctx: dict[str, Any]) -> dict[str, int]:
    """Sweep unreferenced resource blobs and stale upload staging.

    Manual invocation: ``POST /api/jobs`` with ``{"kind": "gc_resources"}``.
    The sweep is idempotent and reports counts only (never a host path).
    """

    await report_progress(ctx, 0.01, "resource sweep started")
    async with open_uow() as uow:
        result = await ResourceGcService(uow).sweep(progress=_reporter(ctx))
    for warning in result.warnings:
        logger.warning("gc_resources: %s", warning)
    return result.counts()


@register_task("gc_exports", queue="cpu", timeout_s=15 * 60, max_tries=1)
async def gc_exports(ctx: dict[str, Any]) -> dict[str, object]:
    """Apply export retention and remove stale edit temporaries.

    Manual invocation: ``POST /api/jobs`` with ``{"kind": "gc_exports"}``.
    The sweep is idempotent and reports counts only (never a host path);
    fail-closed skips add the path-free warning list to the result.
    """

    await report_progress(ctx, 0.01, "export sweep started")
    async with open_uow() as uow:
        result = await ExportGcService(uow).sweep(progress=_reporter(ctx))
    counts: dict[str, object] = dict(result.counts())
    if result.warnings:
        counts["warnings"] = list(result.warnings)
    return counts


@register_task("reconcile_jobs", queue="cpu", timeout_s=120, max_tries=1)
async def reconcile_jobs(ctx: dict[str, Any]) -> dict[str, int]:
    """Repair active job rows whose arq job no longer exists.

    Manual invocation: ``POST /api/jobs`` with ``{"kind": "reconcile_jobs"}``;
    the cpu worker runs it. The reconciler itself is idempotent, so a repeated
    or concurrent invocation is safe.
    """

    async with open_uow() as uow:
        counts = await JobService(uow).reconcile_jobs(JobQueue(ctx["redis"]))
    logger.info("reconciled jobs: %s", counts)
    return counts


def _train_profile_only(kind: str) -> RuntimeError:
    return RuntimeError(
        f"{kind} runs in the train profile "
        "(docker compose --profile train up train), not in an app worker; "
        "start the train service to consume the 'train' queue"
    )


@register_task("eval_run", queue="train", timeout_s=6 * 3600, max_tries=1)
async def eval_run(
    ctx: dict[str, Any],
    model_id: str,
    episode_id: str | None = None,
    params: dict[str, Any] | None = None,
) -> dict[str, object]:
    """Placeholder for the train-profile evaluator.

    The task is registered here so the API can validate the kind and enqueue
    it, but its implementation lives in ``training/dossier_training/worker.py``
    (the app never imports the training package). If an app worker ever claims
    it, fail loudly instead of silently succeeding.
    """

    raise _train_profile_only("eval_run")


@register_task("train_voice", queue="train", timeout_s=7 * 24 * 3600, max_tries=1)
async def train_voice(
    ctx: dict[str, Any],
    model_id: str,
    episode_id: str | None = None,
    params: dict[str, Any] | None = None,
) -> dict[str, object]:
    """Voice fine-tune placeholder; M7 implements it in the train profile."""

    raise _train_profile_only("train_voice")


@register_task("train_asd", queue="train", timeout_s=7 * 24 * 3600, max_tries=1)
async def train_asd(
    ctx: dict[str, Any],
    model_id: str,
    episode_id: str | None = None,
    params: dict[str, Any] | None = None,
) -> dict[str, object]:
    """ASD fine-tune placeholder; M6 implements it in the train profile."""

    raise _train_profile_only("train_asd")


__all__ = [
    "backfill_asd_tracks",
    "detect_asd",
    "detect_asd_others",
    "detect_asd_program",
    "detect_faces",
    "diarize_episode",
    "embed_faces",
    "embed_voices",
    "eval_run",
    "export_labels",
    "export_pensieve",
    "filmcraft_build",
    "filmcraft_export",
    "filmcraft_render",
    "gc_exports",
    "gc_resources",
    "reconcile_jobs",
    "report_progress",
    "train_asd",
    "train_voice",
    "transcribe",
]
