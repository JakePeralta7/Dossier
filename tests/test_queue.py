"""Queue infrastructure: registry, wrapper transitions, idempotency and locks."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
from pydantic import ValidationError

from app.checks import validate_tasks
from app.config import Settings, settings
from app.core.exceptions import ConflictError, InvalidOperationError
from app.core.registry import UnknownRegistration
from app.models.episode import Episode
from app.models.job import Job
from app.models.show import Show
from app.queue import client as queue_client
from app.queue.client import JobQueue
from app.queue.locks import (
    GpuBusyError,
    GpuLock,
    LockClient,
    _heartbeat,
    gpu_lock,
)
from app.queue.registry import TASK_REGISTRY, TaskSpec
from app.queue.settings import WorkerSettings, worker_functions, wrap_task
from app.repositories.unit_of_work import UnitOfWork
from app.services.jobs import (
    RERUN_SUCCEEDED_KINDS,
    JobService,
    _validate_task_params,
    input_hash,
)
from tests.factories import EpisodeFactory, ShowFactory
from tests.fakes import FakeJobQueue


def _fake_open_uow(uow: UnitOfWork):  # noqa: ANN202 - test helper
    @asynccontextmanager
    async def fake() -> AsyncIterator[UnitOfWork]:
        yield uow

    return fake


@pytest.fixture
def patched_uow(monkeypatch: pytest.MonkeyPatch, uow: UnitOfWork):  # noqa: ANN201
    fake = _fake_open_uow(uow)
    monkeypatch.setattr("app.queue.settings.open_uow", fake)
    monkeypatch.setattr("app.queue.tasks.open_uow", fake)
    return uow


def test_worker_functions_match_registry() -> None:
    assert {function.name for function in worker_functions()} == {
        kind for kind, _ in TASK_REGISTRY.items()
    }
    assert {"noop", "probe_source", "ingest_episode"}.isdisjoint(
        kind for kind, _ in TASK_REGISTRY.items()
    )
    assert WorkerSettings.queue_name == settings.queue_name
    assert validate_tasks() == []


def test_worker_settings_queue_and_concurrency_are_bootstrap_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert WorkerSettings.queue_name == settings.queue_name
    assert WorkerSettings.max_jobs == settings.worker_max_jobs
    monkeypatch.setenv("DOSSIER_QUEUE_NAME", "gpu:0")
    monkeypatch.setenv("DOSSIER_WORKER_MAX_JOBS", "1")
    configured = Settings(_env_file=None)
    assert configured.queue_name == "gpu:0"
    assert configured.worker_max_jobs == 1
    from app.core.settings_runtime import (
        PersistedSnapshot,
        apply_snapshot_to_settings,
        reset_runtime_settings_state,
    )

    reset_runtime_settings_state()
    apply_snapshot_to_settings(
        PersistedSnapshot(
            revision=1,
            values={"queue_names": "cpu,gpu:0,edit", "route_by_device": True},
        ),
        configured,
    )
    assert configured.queue_name == "gpu:0"
    assert configured.worker_max_jobs == 1
    assert configured.queue_names == "cpu,gpu:0,edit"
    reset_runtime_settings_state()


def test_filmcraft_build_uses_the_edit_queue() -> None:
    assert TASK_REGISTRY.get("filmcraft_build").queue == "edit"


def test_transcribe_spec_uses_the_gpu_queue() -> None:
    # The spec queue carries the GPU intent; JobService.queue_for demotes to
    # cpu unless an explicit CUDA device is configured (routing tests below).
    assert TASK_REGISTRY.get("transcribe").queue == "gpu:0"


def _routing_settings(monkeypatch: pytest.MonkeyPatch, **overrides: object) -> None:
    from app.services import jobs as jobs_module

    monkeypatch.setattr(jobs_module, "settings", Settings(_env_file=None, **overrides))


def test_queue_for_uses_the_spec_queue_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _routing_settings(monkeypatch, route_by_device=False, asd_device="0")
    # detect_asd reaches gpu:0 through its unconditional device routing
    # (asd_device="0" below), not through this spec-queue fallback.
    assert JobService.queue_for("detect_asd") == "gpu:0"
    assert JobService.queue_for("diarize_episode") == "cpu"
    assert JobService.queue_for("embed_voices") == "cpu"
    assert JobService.queue_for("embed_faces") == "cpu"
    assert JobService.queue_for("transcribe") == "cpu"
    assert JobService.queue_for("filmcraft_build") == "edit"


@pytest.mark.parametrize("device", ["cuda", "cuda:0", "CUDA"])
def test_queue_for_transcribe_routes_explicit_cuda_to_gpu(
    monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    # Transcribe routing is not gated on the route_by_device experiment.
    _routing_settings(monkeypatch, route_by_device=False, asr_device=device)
    assert JobService.queue_for("transcribe") == "gpu:0"


@pytest.mark.parametrize("device", ["cpu", "auto", ""])
def test_queue_for_transcribe_keeps_non_cuda_devices_on_cpu(
    monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    _routing_settings(monkeypatch, route_by_device=False, asr_device=device)
    assert JobService.queue_for("transcribe") == "cpu"


def test_queue_for_transcribe_keeps_sherpa_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Sherpa's CUDA provider is unverified; it stays on the cpu queue even
    # with a CUDA device configured.
    _routing_settings(monkeypatch, route_by_device=False, asr_backend="sherpa", asr_device="cuda")
    assert JobService.queue_for("transcribe") == "cpu"


@pytest.mark.parametrize("route_by_device", [False, True])
@pytest.mark.parametrize(
    ("asd_device", "expected"),
    [("cpu", "cpu"), ("0", "gpu:0"), ("cuda", "gpu:0"), ("CUDA", "gpu:0")],
)
def test_queue_for_detect_asd_routes_by_device_unconditionally(
    monkeypatch: pytest.MonkeyPatch, route_by_device: bool, asd_device: str, expected: str
) -> None:
    # ASD routing is device-aware regardless of the route_by_device
    # experiment: a cpu device must not serialize behind the gpu:0 worker.
    _routing_settings(monkeypatch, route_by_device=route_by_device, asd_device=asd_device)
    assert JobService.queue_for("detect_asd") == expected


def test_queue_for_detect_asd_routing_leaves_route_by_device_paths_untouched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # With the experiment off, every other kind still follows its spec queue
    # (analyze_episode keeps gpu:0 even with a cpu ASD device).
    _routing_settings(monkeypatch, route_by_device=False, asd_device="cpu", asr_device="cpu")
    assert JobService.queue_for("analyze_episode") == "gpu:0"
    assert JobService.queue_for("transcribe") == "cpu"
    assert JobService.queue_for("filmcraft_build") == "edit"
    # With the experiment on, its analyze_episode demotion is unchanged.
    _routing_settings(monkeypatch, route_by_device=True, asd_device="cpu", asr_device="cpu")
    assert JobService.queue_for("analyze_episode") == "cpu"


def test_device_routing_ignores_the_queue_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # queue_names must list every spec queue (validate_tasks), so it cannot
    # signal "no GPU worker"; the device alone decides.
    _routing_settings(
        monkeypatch,
        route_by_device=True,
        queue_names="cpu,train,edit",
        asd_device="0",
    )
    assert JobService.queue_for("detect_asd") == "gpu:0"


def test_device_routing_sends_gpu_devices_to_the_gpu_queue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _routing_settings(
        monkeypatch,
        route_by_device=True,
        queue_names="cpu,gpu:0",
        asd_device="0",
        asr_device="cuda",
    )
    assert JobService.queue_for("detect_asd") == "gpu:0"
    assert JobService.queue_for("analyze_episode") == "gpu:0"
    assert JobService.queue_for("transcribe") == "gpu:0"


def test_device_routing_keeps_cpu_devices_and_knobless_kinds_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _routing_settings(
        monkeypatch,
        route_by_device=True,
        queue_names="cpu,gpu:0",
        asd_device="cpu",
        asr_device="cpu",
    )
    # No device knob: the GPU-lane serialization tasks fall back to cpu.
    assert JobService.queue_for("diarize_episode") == "cpu"
    assert JobService.queue_for("embed_voices") == "cpu"
    assert JobService.queue_for("embed_faces") == "cpu"
    assert JobService.queue_for("detect_asd") == "cpu"
    assert JobService.queue_for("analyze_episode") == "cpu"
    assert JobService.queue_for("transcribe") == "cpu"
    # Non-GPU queues are untouched.
    assert JobService.queue_for("filmcraft_build") == "edit"
    assert JobService.queue_for("eval_run") == "train"


async def test_transcribe_task_forwards_the_episode_and_reports_counts(
    monkeypatch: pytest.MonkeyPatch, patched_uow: UnitOfWork
) -> None:
    from app.queue import tasks as task_module
    from app.services.transcribe import TranscribeOutcome

    episode_id = UUID("01a251e0-0000-7000-8000-000000000031")
    seen: dict[str, object] = {}

    class FakeService:
        def __init__(self, uow: UnitOfWork) -> None:
            pass

        async def transcribe(self, episode, *, progress=None):  # noqa: ANN001, ANN201
            seen["episode"] = episode
            if progress is not None:
                await progress(0.5, "half")
            return TranscribeOutcome(
                language="he",
                segment_count=3,
                srt_cue_count=2,
                backend="faster-whisper",
                duration_s=12.5,
            )

    monkeypatch.setattr(task_module, "TranscribeService", FakeService)

    result = await task_module.transcribe({}, episode_id=str(episode_id))

    assert seen["episode"] == episode_id
    # Counts only: no paths and no transcript text in the job result.
    assert result["segments"] == 3
    assert result["srt_cues"] == 2
    assert result["language"] == "he"
    assert "/" not in str(result.values())


async def test_transcribe_task_takes_gpu_lock_only_on_the_cuda_gpu_worker(
    monkeypatch: pytest.MonkeyPatch, patched_uow: UnitOfWork
) -> None:
    from app.queue import tasks as task_module
    from app.services.transcribe import TranscribeOutcome

    episode_id = UUID("01a251e0-0000-7000-8000-000000000032")

    class FakeService:
        def __init__(self, uow: UnitOfWork) -> None:
            pass

        async def transcribe(self, episode, *, progress=None):  # noqa: ANN001, ANN201
            return TranscribeOutcome(
                language="he",
                segment_count=1,
                srt_cue_count=1,
                backend="faster-whisper",
                duration_s=1.0,
            )

    locked: list[str] = []

    @asynccontextmanager
    async def fake_gpu_lock(ctx, device="0", **kwargs):  # noqa: ANN001, ANN201
        locked.append(device)
        yield None

    monkeypatch.setattr(task_module, "TranscribeService", FakeService)
    monkeypatch.setattr(task_module, "gpu_lock", fake_gpu_lock)

    # GPU worker + explicit CUDA device: the lock serializes against other
    # GPU work on the same device.
    monkeypatch.setattr(
        task_module,
        "settings",
        Settings(
            _env_file=None,
            queue_name="gpu:0",
            asr_device="cuda",
            asr_backend="faster-whisper",
        ),
    )
    await task_module.transcribe({"job_id": "job-1"}, episode_id=str(episode_id))
    assert locked == ["0"]

    # CPU worker (even with a CUDA device configured): no lock. The job runs
    # the backend's CPU fallback without blocking the GPU lane.
    locked.clear()
    monkeypatch.setattr(
        task_module,
        "settings",
        Settings(_env_file=None, queue_name="cpu", asr_device="cuda"),
    )
    await task_module.transcribe({"job_id": "job-2"}, episode_id=str(episode_id))
    assert locked == []

    # GPU worker but cpu device: no lock either.
    monkeypatch.setattr(
        task_module,
        "settings",
        Settings(_env_file=None, queue_name="gpu:0", asr_device="cpu"),
    )
    await task_module.transcribe({"job_id": "job-3"}, episode_id=str(episode_id))
    assert locked == []


async def test_detect_asd_task_takes_gpu_lock_only_for_non_cpu_device(
    monkeypatch: pytest.MonkeyPatch, patched_uow: UnitOfWork
) -> None:
    from app.queue import tasks as task_module

    episode_id = UUID("01a251e0-0000-7000-8000-000000000033")
    seen: dict[str, object] = {}

    class FakeService:
        def __init__(self, uow: UnitOfWork) -> None:
            pass

        async def detect_asd(  # noqa: ANN001, ANN201
            self, episode, *, progress=None, scope="all"
        ):
            seen["episode"] = episode
            seen["scope"] = scope
            return []

        async def refresh_speaker_resolution(self, _episode):  # noqa: ANN001, ANN201
            seen["refreshed"] = True

    locked: list[str] = []

    @asynccontextmanager
    async def fake_gpu_lock(ctx, device="0", **kwargs):  # noqa: ANN001, ANN201
        locked.append(device)
        yield None

    monkeypatch.setattr(task_module, "TrackService", FakeService)
    monkeypatch.setattr(task_module, "gpu_lock", fake_gpu_lock)

    # Non-cpu ASD device: the gpu_lock is the fail-fast backstop on the
    # gpu:0 worker, and the post-scoring refresh still runs inside it.
    monkeypatch.setattr(task_module, "settings", Settings(_env_file=None, asd_device="0"))
    result = await task_module.detect_asd({"job_id": "job-1"}, episode_id=str(episode_id))
    assert locked == ["0"]
    assert result["scored_count"] == 0
    assert seen["episode"] == episode_id
    assert seen["scope"] == "all"
    assert seen.get("refreshed") is True

    # cpu device: queue_for routes the job to the cpu queue and the task
    # must not take (or wait on) the GPU lock at all.
    locked.clear()
    monkeypatch.setattr(task_module, "settings", Settings(_env_file=None, asd_device="cpu"))
    await task_module.detect_asd({"job_id": "job-2"}, episode_id=str(episode_id))
    assert locked == []

    # CUDA path stays fail-fast: a busy device lock propagates untouched.
    class BusyLock:
        async def __aenter__(self):  # noqa: ANN201
            raise GpuBusyError("GPU 0 is busy")

        async def __aexit__(self, *_exc: object) -> bool:  # noqa: ANN001, ANN201
            return False

    def busy_gpu_lock(ctx, device="0", **kwargs):  # noqa: ANN001, ANN201
        return BusyLock()

    monkeypatch.setattr(task_module, "gpu_lock", busy_gpu_lock)
    monkeypatch.setattr(task_module, "settings", Settings(_env_file=None, asd_device="cuda"))
    with pytest.raises(GpuBusyError, match="busy"):
        await task_module.detect_asd({"job_id": "job-3"}, episode_id=str(episode_id))


@pytest.mark.parametrize("route_by_device", [False, True])
@pytest.mark.parametrize(
    ("asd_device", "expected"),
    [("cpu", "cpu"), ("0", "gpu:0"), ("cuda", "gpu:0")],
)
def test_queue_for_asd_scope_kinds_route_by_device_unconditionally(
    monkeypatch: pytest.MonkeyPatch,
    route_by_device: bool,
    asd_device: str,
    expected: str,
) -> None:
    # The scoped ASD kinds follow detect_asd's unconditional device
    # routing; they are chain-internal and stay out of the rerun set.
    _routing_settings(monkeypatch, route_by_device=route_by_device, asd_device=asd_device)
    assert JobService.queue_for("detect_asd_program") == expected
    assert JobService.queue_for("detect_asd_others") == expected
    assert "detect_asd_program" not in RERUN_SUCCEEDED_KINDS
    assert "detect_asd_others" not in RERUN_SUCCEEDED_KINDS


async def test_asd_scope_tasks_pass_scope_and_refresh_only_after_program(
    monkeypatch: pytest.MonkeyPatch, patched_uow: UnitOfWork
) -> None:
    from app.queue import tasks as task_module

    episode_id = UUID("01a251e0-0000-7000-8000-000000000034")
    seen: dict[str, object] = {}

    class FakeService:
        def __init__(self, uow: UnitOfWork) -> None:
            pass

        async def detect_asd(  # noqa: ANN001, ANN201
            self, episode, *, progress=None, scope="all"
        ):
            seen["episode"] = episode
            seen["scope"] = scope
            return [{"track_id": "t", "score": 0.5}]

        async def refresh_speaker_resolution(self, episode):  # noqa: ANN001, ANN201
            seen["refreshed"] = episode

    locked: list[str] = []

    @asynccontextmanager
    async def fake_gpu_lock(ctx, device="0", **kwargs):  # noqa: ANN001, ANN201
        locked.append(device)
        yield None

    monkeypatch.setattr(task_module, "TrackService", FakeService)
    monkeypatch.setattr(task_module, "gpu_lock", fake_gpu_lock)

    # cpu device: no lock; program forwards its scope and refreshes.
    monkeypatch.setattr(task_module, "settings", Settings(_env_file=None, asd_device="cpu"))
    result = await task_module.detect_asd_program({"job_id": "job-p"}, episode_id=str(episode_id))
    assert result["scored_count"] == 1
    assert seen["scope"] == "program"
    assert seen["refreshed"] == episode_id
    assert locked == []

    # Others: forwards its scope and never refreshes (fusion already
    # published the final turn values in the program pass).
    seen.pop("refreshed", None)
    result = await task_module.detect_asd_others({"job_id": "job-o"}, episode_id=str(episode_id))
    assert result["scored_count"] == 1
    assert seen["scope"] == "others"
    assert "refreshed" not in seen
    assert locked == []

    # Non-cpu device: both scoped tasks take the fail-fast GPU lock.
    monkeypatch.setattr(task_module, "settings", Settings(_env_file=None, asd_device="0"))
    await task_module.detect_asd_program({"job_id": "job-p2"}, episode_id=str(episode_id))
    await task_module.detect_asd_others({"job_id": "job-o2"}, episode_id=str(episode_id))
    assert locked == ["0", "0"]


@pytest.mark.parametrize("kind", ["filmcraft_render", "filmcraft_export"])
def test_filmcraft_media_tasks_use_the_edit_queue(kind: str) -> None:
    assert TASK_REGISTRY.get(kind).queue == "edit"


async def test_filmcraft_media_task_params_are_persisted(
    patched_uow: UnitOfWork,
) -> None:
    """revision/name survive on the row for a retry or re-enqueue."""

    service = JobService(patched_uow)
    show = await patched_uow.repository(Show).add(ShowFactory.build())
    episode = await patched_uow.repository(Episode).add(EpisodeFactory.build(show_id=show.id))
    await patched_uow.commit()
    episode_id = episode.id

    render = await service.create(
        "filmcraft_render",
        episode_id=episode_id,
        params={"revision": 3, "seconds": [0.5, 1.5], "name": "check"},
    )
    export = await service.create(
        "filmcraft_export",
        episode_id=episode_id,
        params={"revision": 3, "name": "deliverable.mp4"},
    )
    assert render.params == {"revision": 3, "seconds": [0.5, 1.5], "name": "check"}
    assert export.params == {"revision": 3, "name": "deliverable.mp4"}
    assert service.enqueue_kwargs(export) == {
        "revision": 3,
        "name": "deliverable.mp4",
        "episode_id": str(episode_id),
    }


async def test_filmcraft_export_task_forwards_params_and_reports_result(
    monkeypatch: pytest.MonkeyPatch, patched_uow: UnitOfWork
) -> None:
    from app.queue import tasks as task_module
    from app.services.edit_exports import ExportOutcome

    episode_id = UUID("01a251e0-0000-7000-8000-000000000022")
    job_id = UUID("01a251e0-0000-7000-8000-000000000023")
    seen: dict[str, object] = {}

    class FakeService:
        def __init__(self, uow: UnitOfWork) -> None:
            pass

        async def export(self, episode, revision, *, name=None, job_id=None, progress=None):  # noqa: ANN001, ANN201
            seen["episode"] = episode
            seen["revision"] = revision
            seen["name"] = name
            seen["job_id"] = job_id
            if progress is not None:
                await progress(1.0, "done")
            return ExportOutcome(
                revision=revision,
                name=name or "episode-one-4.mp4",
                sha256="ab" * 32,
                size_bytes=10,
                duration_s=3.0,
                width=640,
                height=360,
                fps=30.0,
                video_codec="h264",
                audio_codec="aac",
            )

    monkeypatch.setattr(task_module, "EditExportService", FakeService)

    result = await task_module.filmcraft_export(
        {"job_id": str(job_id)},
        episode_id=str(episode_id),
        revision=4,
        name="deliverable.mp4",
    )

    assert seen["episode"] == episode_id
    assert seen["revision"] == 4
    assert seen["name"] == "deliverable.mp4"
    assert seen["job_id"] == job_id
    assert result["name"] == "deliverable.mp4"
    assert result["video_codec"] == "h264"


async def test_filmcraft_build_forwards_the_episode_and_reports_counts(
    monkeypatch: pytest.MonkeyPatch, patched_uow: UnitOfWork
) -> None:
    from app.queue import tasks as task_module
    from app.services.edit_build import BuildOutcome

    episode_id = UUID("01a251e0-0000-7000-8000-000000000009")
    job_id = UUID("01a251e0-0000-7000-8000-00000000000a")
    seen: dict[str, object] = {}

    class FakeService:
        def __init__(self, uow: UnitOfWork) -> None:
            pass

        async def build(self, episode, *, job_id=None, progress=None):  # noqa: ANN001, ANN201
            seen["episode"] = episode
            seen["job_id"] = job_id
            if progress is not None:
                await progress(1.0, "done")
            return BuildOutcome(revision=4, sha256="ab" * 32, cut_count=7, skipped_count=2)

    monkeypatch.setattr(task_module, "EditBuildService", FakeService)

    result = await task_module.filmcraft_build({"job_id": str(job_id)}, episode_id=str(episode_id))

    assert seen["episode"] == episode_id
    assert seen["job_id"] == job_id
    assert result["revision"] == 4
    assert result["cut_count"] == 7
    assert result["skipped_count"] == 2


async def test_startup_checks_filmcraft_version_only_on_edit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.queue import settings as worker

    calls: list[tuple[str, object]] = []

    class FakeRunner:
        def __init__(self, binary: object) -> None:
            calls.append(("init", binary))

        async def ensure_version(self, expected: str) -> None:
            calls.append(("ensure_version", expected))

    monkeypatch.setattr(worker, "FilmCraftRunner", FakeRunner)
    monkeypatch.setattr(worker, "run_checks", lambda: 0)
    monkeypatch.setattr(worker, "freeze_registries", lambda: None)

    monkeypatch.setattr(worker, "settings", Settings(_env_file=None, queue_name="cpu"))
    await worker.on_startup({})
    # Outcome: a cpu worker never constructs the runner / checks the version.
    assert not any(kind == "ensure_version" for kind, _ in calls)

    monkeypatch.setattr(
        worker,
        "settings",
        Settings(
            _env_file=None,
            queue_name="edit",
            filmcraft_cli_path="/opt/filmcraft-cli",
            filmcraft_expected_version="9.9.9",
        ),
    )
    await worker.on_startup({})
    # Outcome: an edit worker verifies the configured expected version.
    assert ("ensure_version", "9.9.9") in calls


async def test_startup_fails_when_filmcraft_version_is_wrong(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.edit.errors import FilmCraftVersionError
    from app.queue import settings as worker

    class WrongRunner:
        def __init__(self, binary: object) -> None:
            pass

        async def ensure_version(self, expected: str) -> None:
            raise FilmCraftVersionError(f"expected {expected}")

    monkeypatch.setattr(worker, "FilmCraftRunner", WrongRunner)
    monkeypatch.setattr(worker, "run_checks", lambda: 0)
    monkeypatch.setattr(worker, "freeze_registries", lambda: None)
    monkeypatch.setattr(worker, "settings", Settings(_env_file=None, queue_name="edit"))

    with pytest.raises(FilmCraftVersionError):
        await worker.on_startup({})


async def test_startup_skips_model_materialization_when_s3_unconfigured(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Setup mode: no bucket configured must not crash startup."""
    from app.queue import settings as worker

    reached: list[str] = []

    def _checks() -> int:
        reached.append("checks")
        return 0

    def _freeze() -> None:
        reached.append("freeze")

    monkeypatch.setattr(worker, "run_checks", _checks)
    monkeypatch.setattr(worker, "freeze_registries", _freeze)
    monkeypatch.setattr(
        worker,
        "settings",
        Settings(
            _env_file=None,
            queue_name="cpu",
            config_dir=tmp_path,
        ),
    )

    await worker.on_startup({})  # no-op materialization, startup proceeds

    # State, not just no-crash: startup ran to completion past the skipped
    # materialization (checks + registry freeze both happened).
    assert reached == ["checks", "freeze"]


def test_input_hash_is_stable_and_order_independent() -> None:
    first = input_hash(None, "detect_faces", {"episode_id": "a", "x": 1})
    second = input_hash(None, "detect_faces", {"x": 1, "episode_id": "a"})
    assert first == second
    assert first != input_hash(None, "detect_faces", {"episode_id": "b"})
    assert first != input_hash(None, "transcribe", {"episode_id": "a", "x": 1})
    episode = UUID("01a251e0-0000-7000-8000-000000000001")
    assert input_hash(episode, "transcribe", {}) != input_hash(None, "transcribe", {})


async def test_idempotent_create_returns_one_row(patched_uow: UnitOfWork) -> None:
    service = JobService(patched_uow)
    first = await service.create("gc_resources")
    second = await service.create("gc_resources")

    assert first.id == second.id
    assert await patched_uow.repository(Job).count() == 1


async def test_failed_job_is_reset_and_reused(patched_uow: UnitOfWork) -> None:
    service = JobService(patched_uow)
    job = await service.create("gc_resources")
    assert await service.mark_running(job.id)
    assert await service.mark_failed(job.id, "boom")

    reused = await service.create("gc_resources")
    assert reused.id == job.id
    assert reused.status == "queued"
    assert reused.progress == 0.0
    assert reused.started_at is None and reused.finished_at is None
    assert await patched_uow.repository(Job).count() == 1


async def test_succeeded_job_reruns_only_when_requested(
    patched_uow: UnitOfWork,
) -> None:
    """Snapshot exports must be refreshable after the roster changes."""

    service = JobService(patched_uow)
    job = await service.create("gc_resources")
    assert await service.mark_running(job.id)
    assert await service.mark_succeeded(job.id)

    cached = await service.create("gc_resources")
    assert cached.id == job.id
    assert cached.status == "succeeded"

    rerun = await service.create("gc_resources", rerun_succeeded=True)
    assert rerun.id == job.id
    assert rerun.status == "queued"
    assert rerun.progress == 0.0
    assert await patched_uow.repository(Job).count() == 1


async def test_params_are_persisted(patched_uow: UnitOfWork) -> None:
    service = JobService(patched_uow)
    job = await service.create(
        "detect_faces", params={"episode_id": "01a251e0-0000-7000-8000-0000000000aa"}
    )

    await patched_uow.session.refresh(job)
    assert job.params == {"episode_id": "01a251e0-0000-7000-8000-0000000000aa"}
    assert (await service.detail(job.id)).params == {
        "episode_id": "01a251e0-0000-7000-8000-0000000000aa"
    }


async def test_params_are_part_of_the_input_key(patched_uow: UnitOfWork) -> None:
    service = JobService(patched_uow)
    first = await service.create(
        "detect_faces", params={"episode_id": "01a251e0-0000-7000-8000-0000000000aa"}
    )
    same = await service.create(
        "detect_faces", params={"episode_id": "01a251e0-0000-7000-8000-0000000000aa"}
    )
    second = await service.create(
        "detect_faces", params={"episode_id": "01a251e0-0000-7000-8000-0000000000bb"}
    )

    assert same.id == first.id
    assert first.id != second.id
    assert await patched_uow.repository(Job).count() == 2


async def test_params_heal_across_row_lifecycle(patched_uow: UnitOfWork) -> None:
    """Merged params-heal trio: queued, failed, cancelled and succeeded rows
    all rewrite stored params (and the digest) on the next create/rerun."""

    service = JobService(patched_uow)
    params = {"episode_id": "01a251e0-0000-7000-8000-0000000000aa"}
    job = await service.create("detect_faces", params=params)

    # Queued/idempotent hit on a legacy row: params healed, still queued.
    job.params = {}
    await patched_uow.session.flush()
    reused = await service.create("detect_faces", params=params)
    assert reused.id == job.id
    assert reused.status == "queued"
    assert reused.params == params

    # Failed rerun: params rewritten and the input hash matches them.
    assert await service.mark_running(job.id)
    assert await service.mark_failed(job.id, "boom")
    await patched_uow.session.refresh(job)
    job.params = {}
    await patched_uow.session.flush()
    retried = await service.create("detect_faces", params=params)
    assert retried.id == job.id
    assert retried.status == "queued"
    assert retried.params == params
    assert retried.input_hash == input_hash(None, "detect_faces", params)

    # Cancelled rerun: params healed and the row re-queues.
    await service.cancel(job.id)
    await patched_uow.session.refresh(job)
    job.params = {}
    await patched_uow.session.flush()
    rerun = await service.create("detect_faces", params=params)
    assert rerun.id == job.id
    assert rerun.status == "queued"
    assert rerun.params == params

    # Succeeded snapshot: stays succeeded without opt-in, params still healed;
    # a forced rerun re-queues with healed params.
    assert await service.mark_running(rerun.id)
    assert await service.mark_succeeded(rerun.id)
    await patched_uow.session.refresh(rerun)
    rerun.params = {}
    await patched_uow.session.flush()
    snapshot = await service.create("detect_faces", params=params)
    assert snapshot.status == "succeeded"  # succeeded is final without opt-in
    assert snapshot.params == params  # ... but the params are still healed
    forced = await service.create("detect_faces", params=params, rerun_succeeded=True)
    assert forced.id == job.id
    assert forced.status == "queued"
    assert forced.params == params


@pytest.mark.parametrize(
    ("kind", "params", "message"),
    [
        ("detect_faces", {"episode_id": "x", "bogus": 1}, "unknown parameter 'bogus'"),
        ("detect_faces", {"episode_id": "x", "ctx": {}}, "reserved by the worker"),
        ("detect_faces", {}, "missing required parameter 'episode_id'"),
        ("detect_faces", {"episode_id": 3}, "episode_id must be str"),
        ("detect_faces", {"episode_id": "x", "_job_id": "x"}, "reserved"),
        ("detect_faces", {"episode_id": object()}, "JSON values"),
        ("analyze_episode", {"include_asd": 1}, "include_asd must be bool"),
        ("filmcraft_export", {"revision": "three"}, "revision must be int"),
        ("transcribe", {"episode_id": 3}, "episode_id must be str"),
    ],
)
async def test_invalid_params_are_rejected_before_a_row(
    patched_uow: UnitOfWork,
    kind: str,
    params: dict[str, Any],
    message: str,
) -> None:
    with pytest.raises(InvalidOperationError, match=message):
        await JobService(patched_uow).create(kind, params=params)
    assert await patched_uow.repository(Job).count() == 0


def test_non_json_params_rejected_without_a_signature() -> None:
    """Serializability is checked even when the signature cannot be read."""

    spec = TaskSpec(func=42, queue="cpu")  # type: ignore[arg-type]
    with pytest.raises(InvalidOperationError, match="JSON values"):
        _validate_task_params("weird", spec, {"bad": object()}, episode_id=None)
    assert _validate_task_params("weird", spec, {"ok": 1}, episode_id=None) == {"ok": 1}


async def test_scalar_annotations_reject_bools_as_ints(
    patched_uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    """int/float/UUID checks accept JSON shapes and reject bool-as-int."""

    async def scalars(
        ctx: dict[str, Any],
        count: int,
        ratio: float = 1.0,
        flag: bool = False,
        ref: UUID | None = None,
        name: str | None = None,
    ) -> None:
        pass

    # Tests may add kinds without mutating the module-level registry for later
    # tests; monkeypatch restores the dict after this test.
    monkeypatch.setitem(
        TASK_REGISTRY._items,  # noqa: SLF001 - no public test-only registration
        "test_scalars",
        TaskSpec(func=scalars, queue="cpu"),
    )
    service = JobService(patched_uow)
    with pytest.raises(InvalidOperationError, match="count must be int"):
        await service.create("test_scalars", params={"count": True})
    with pytest.raises(InvalidOperationError, match="ref must be UUID"):
        await service.create("test_scalars", params={"count": 1, "ref": "nope"})
    assert await patched_uow.repository(Job).count() == 0

    ref = UUID("01a251e0-0000-7000-8000-000000000001")
    job = await service.create(
        "test_scalars",
        params={
            "count": 2,
            "ratio": 1,
            "flag": True,
            "ref": str(ref),
            "name": None,
        },
    )
    await patched_uow.session.refresh(job)
    assert job.params == {
        "count": 2,
        "ratio": 1,
        "flag": True,
        "ref": str(ref),
        "name": None,
    }


async def test_unknown_kind_is_rejected(patched_uow: UnitOfWork) -> None:
    with pytest.raises(UnknownRegistration):
        await JobService(patched_uow).create("not-a-task")


async def test_cancel_only_active_jobs(patched_uow: UnitOfWork) -> None:
    service = JobService(patched_uow)
    job = await service.create("gc_resources")

    cancelled = await service.cancel(job.id)
    assert cancelled.status == "cancelled"
    assert cancelled.finished_at is not None

    with pytest.raises(ConflictError):
        await service.cancel(job.id)


async def test_progress_only_updates_running_jobs(patched_uow: UnitOfWork) -> None:
    service = JobService(patched_uow)
    job = await service.create("gc_resources")

    assert not await service.progress(job.id, 0.5, "too early")
    assert await service.mark_running(job.id)
    assert await service.progress(job.id, 0.5, "half")
    assert await service.mark_succeeded(job.id)
    assert not await service.progress(job.id, 1.0, "late")

    current = await service.detail(job.id)
    assert current.status == "succeeded"
    assert current.progress == pytest.approx(1.0)


async def test_wrapper_transitions_to_succeeded(patched_uow: UnitOfWork) -> None:
    service = JobService(patched_uow)
    job = await service.create("gc_resources")

    async def _ok(_ctx: dict[str, Any]) -> dict[str, object]:
        return {"ok": True}

    wrapper = wrap_task(
        "gc_resources",
        TaskSpec(func=_ok, queue="cpu", timeout_s=10, max_tries=1),
    )
    result = await wrapper({"job_id": str(job.id)})

    assert result["ok"] is True
    await patched_uow.session.refresh(job)
    assert job.status == "succeeded"
    assert job.progress == pytest.approx(1.0)
    assert job.started_at is not None
    assert job.finished_at is not None


async def test_wrapper_marks_failed_with_exception_text(
    patched_uow: UnitOfWork,
) -> None:
    service = JobService(patched_uow)
    job = await service.create("gc_resources")

    async def failing(_ctx: dict[str, Any]) -> None:
        raise RuntimeError("detector exploded")

    wrapper = wrap_task("failing", TaskSpec(func=failing, queue="cpu", timeout_s=10, max_tries=1))
    with pytest.raises(RuntimeError, match="detector exploded"):
        await wrapper({"job_id": str(job.id)})

    await patched_uow.session.refresh(job)
    assert job.status == "failed"
    assert "RuntimeError" in job.message
    assert "detector exploded" in job.message


async def test_wrapper_failure_message_and_retry_warning_carry_no_host_path(
    patched_uow: UnitOfWork,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A backend error embedding a model path is redacted at the queue edge."""

    service = JobService(patched_uow)
    job = await service.create("gc_resources")
    leak = tmp_path / "datasets" / "models" / "sface.onnx"

    async def always(_ctx: dict[str, Any]) -> None:
        raise RuntimeError(f"cannot load model artifact {leak}")

    wrapper = wrap_task("always", TaskSpec(func=always, queue="cpu", timeout_s=10, max_tries=2))
    # Alembic's fileConfig (run by the migration fixture) disables loggers
    # that existed before it; re-enable this one just for the test.
    monkeypatch.setattr(logging.getLogger("dossier.worker"), "disabled", False)
    with caplog.at_level(logging.WARNING, logger="dossier.worker"):
        with pytest.raises(RuntimeError, match="cannot load model artifact"):
            await wrapper({"job_id": str(job.id), "job_try": 1})
        # The retry warning is logged, the row stays running.
        assert str(tmp_path) not in caplog.text
        assert "<path>" in caplog.text
        await patched_uow.session.refresh(job)
        assert job.status == "running"

        with pytest.raises(RuntimeError, match="cannot load model artifact"):
            await wrapper({"job_id": str(job.id), "job_try": 2})

    await patched_uow.session.refresh(job)
    assert job.status == "failed"
    assert str(tmp_path) not in job.message
    assert "RuntimeError: cannot load model artifact <path>" in job.message


async def test_wrapper_retry_leaves_row_running_then_succeeds(
    patched_uow: UnitOfWork,
) -> None:
    """Attempt 1 of 2 must not mark the row failed while arq will retry it."""

    service = JobService(patched_uow)
    job = await service.create("gc_resources")
    attempts: list[int] = []

    async def flaky(_ctx: dict[str, Any]) -> str:
        attempts.append(len(attempts) + 1)
        if len(attempts) == 1:
            raise RuntimeError("transient")
        return "ok"

    wrapper = wrap_task("flaky", TaskSpec(func=flaky, queue="cpu", timeout_s=10, max_tries=2))
    with pytest.raises(RuntimeError, match="transient"):
        await wrapper({"job_id": str(job.id), "job_try": 1})

    await patched_uow.session.refresh(job)
    assert job.status == "running"
    assert job.started_at is not None
    assert job.finished_at is None
    started = job.started_at

    assert await wrapper({"job_id": str(job.id), "job_try": 2}) == "ok"
    await patched_uow.session.refresh(job)
    assert job.status == "succeeded"
    # running -> running for the retry keeps the original start time.
    assert job.started_at == started


async def test_wrapper_final_attempt_marks_failed(patched_uow: UnitOfWork) -> None:
    service = JobService(patched_uow)
    job = await service.create("gc_resources")

    async def always(_ctx: dict[str, Any]) -> None:
        raise RuntimeError("still broken")

    wrapper = wrap_task("always", TaskSpec(func=always, queue="cpu", timeout_s=10, max_tries=2))
    with pytest.raises(RuntimeError, match="still broken"):
        await wrapper({"job_id": str(job.id), "job_try": 2})

    await patched_uow.session.refresh(job)
    assert job.status == "failed"
    assert "still broken" in job.message


async def test_wrapper_shutdown_cancellation_leaves_row_running(
    patched_uow: UnitOfWork,
) -> None:
    """A worker shutdown is not a user cancel: the row stays retryable."""

    service = JobService(patched_uow)
    job = await service.create("gc_resources")

    async def cancelled(_ctx: dict[str, Any]) -> None:
        raise asyncio.CancelledError

    wrapper = wrap_task(
        "cancelled", TaskSpec(func=cancelled, queue="cpu", timeout_s=10, max_tries=1)
    )
    with pytest.raises(asyncio.CancelledError):
        await wrapper({"job_id": str(job.id), "job_try": 1})

    await patched_uow.session.refresh(job)
    assert job.status == "running"


async def test_wrapper_user_cancel_stays_cancelled(patched_uow: UnitOfWork) -> None:
    """The API CASed the row cancelled first; the abort must not undo it."""

    service = JobService(patched_uow)
    job = await service.create("gc_resources")
    await service.cancel(job.id)

    async def cancelled(_ctx: dict[str, Any]) -> None:
        raise asyncio.CancelledError

    wrapper = wrap_task(
        "cancelled", TaskSpec(func=cancelled, queue="cpu", timeout_s=10, max_tries=1)
    )
    with pytest.raises(asyncio.CancelledError):
        await wrapper({"job_id": str(job.id), "job_try": 1})

    await patched_uow.session.refresh(job)
    assert job.status == "cancelled"


async def test_enqueue_stamps_enqueued_at(patched_uow: UnitOfWork) -> None:
    service = JobService(patched_uow)
    job = await service.create("gc_resources")
    queue = FakeJobQueue()

    result = await service.enqueue(job, queue)  # type: ignore[arg-type]

    assert result.id == job.id
    assert result.status == "queued"
    assert result.enqueued_at is not None
    assert [entry["job_id"] for entry in queue.enqueued] == [job.id]


async def test_enqueue_none_with_live_arq_job_returns_row(
    patched_uow: UnitOfWork,
) -> None:
    """``enqueue_job`` returning None is fine when arq still holds the id."""

    service = JobService(patched_uow)
    job = await service.create("gc_resources")
    queue = FakeJobQueue(enqueue_result=False, status="in_progress")
    queue.statuses[job.id] = "in_progress"

    result = await service.enqueue(job, queue)  # type: ignore[arg-type]

    assert result.id == job.id
    assert result.status == "queued"
    assert result.enqueued_at is not None


async def test_enqueue_none_with_gone_arq_job_conflicts(
    patched_uow: UnitOfWork,
) -> None:
    """Never return a queued row that no queue holds."""

    service = JobService(patched_uow)
    job = await service.create("gc_resources")
    queue = FakeJobQueue(enqueue_result=False, status="not_found")

    with pytest.raises(ConflictError, match="no longer holds it"):
        await service.enqueue(job, queue)  # type: ignore[arg-type]


async def test_enqueue_skips_rows_that_are_not_queued(
    patched_uow: UnitOfWork,
) -> None:
    service = JobService(patched_uow)
    job = await service.create("gc_resources")
    await service.mark_running(job.id)
    await patched_uow.session.refresh(job)
    queue = FakeJobQueue()

    result = await service.enqueue(job, queue)  # type: ignore[arg-type]

    assert result.status == "running"
    assert queue.enqueued == []


async def test_enqueue_kwargs_defaults_to_stored_params(
    patched_uow: UnitOfWork,
) -> None:
    service = JobService(patched_uow)
    job = await service.create(
        "detect_faces", params={"episode_id": "01a251e0-0000-7000-8000-0000000000aa"}
    )

    assert service.enqueue_kwargs(job) == {"episode_id": "01a251e0-0000-7000-8000-0000000000aa"}
    assert service.enqueue_kwargs(job, {"episode_id": "01a251e0-0000-7000-8000-0000000000bb"}) == {
        "episode_id": "01a251e0-0000-7000-8000-0000000000bb"
    }


@pytest.mark.parametrize(
    ("kind", "params"),
    [
        ("gc_resources", {}),
        (
            "detect_faces",
            {"episode_id": "01a251e0-0000-7000-8000-0000000000aa"},
        ),
        (
            "export_pensieve",
            {
                "show_id": "01a251e0-0000-7000-8000-000000000002",
                "voice_model_id": "01a251e0-0000-7000-8000-000000000003",
                "asd_model_id": None,
                "include_weights": False,
            },
        ),
    ],
)
async def test_reconciler_reenqueues_stale_queued_from_stored_params(
    patched_uow: UnitOfWork, kind: str, params: dict[str, Any]
) -> None:
    """A stale queued row is reconstructible from its stored params alone,
    whatever the kind; once re-enqueued it is not enqueued again."""

    service = JobService(patched_uow)
    job = await service.create(kind, params=params)
    job.enqueued_at = datetime.now(UTC) - timedelta(minutes=10)
    await patched_uow.session.flush()
    queue = FakeJobQueue(status="not_found")

    counts = await service.reconcile_jobs(queue)  # type: ignore[arg-type]

    assert counts["queued_seen"] == 1
    assert counts["reenqueued"] == 1
    assert counts["queued_failed"] == 0
    await patched_uow.session.refresh(job)
    assert job.enqueued_at is not None
    assert [entry["job_id"] for entry in queue.enqueued] == [job.id]
    assert queue.params == [params]

    # Second run: the fresh enqueued_at is inside the threshold and the arq
    # job is live, so nothing is enqueued again.
    again = await service.reconcile_jobs(queue)  # type: ignore[arg-type]
    assert again["queued_seen"] == 0
    assert again["reenqueued"] == 0
    assert [entry["job_id"] for entry in queue.enqueued] == [job.id]


@pytest.mark.parametrize("live_status", ["deferred", "queued"])
async def test_reconciler_leaves_live_queued_row(patched_uow: UnitOfWork, live_status: str) -> None:
    service = JobService(patched_uow)
    job = await service.create("gc_resources")
    job.enqueued_at = datetime.now(UTC) - timedelta(minutes=10)
    await patched_uow.session.flush()
    queue = FakeJobQueue(status=live_status)

    counts = await service.reconcile_jobs(queue)  # type: ignore[arg-type]

    assert counts["queued_seen"] == 1
    assert counts["reenqueued"] == 0
    assert counts["skipped"] == 1
    assert queue.enqueued == []


async def test_reconciler_fails_stale_running_once(patched_uow: UnitOfWork) -> None:
    service = JobService(patched_uow)
    job = await service.create("gc_resources")
    assert await service.mark_running(job.id)
    queue = FakeJobQueue(status="not_found")

    counts = await service.reconcile_jobs(queue)  # type: ignore[arg-type]

    assert counts["running_failed"] == 1
    await patched_uow.session.refresh(job)
    assert job.status == "failed"
    assert job.message.startswith("reconciler:")

    again = await service.reconcile_jobs(queue)  # type: ignore[arg-type]
    assert again["running_failed"] == 0


async def test_reconciler_fails_legacy_row_without_params(
    patched_uow: UnitOfWork,
) -> None:
    """A pre-0012 row (params '{}') fails visibly: never enqueue a TypeError."""

    service = JobService(patched_uow)
    job = await service.create(
        "detect_faces", params={"episode_id": "01a251e0-0000-7000-8000-0000000000aa"}
    )
    # Simulate the row as it existed before the params column was backfilled.
    job.params = {}
    job.enqueued_at = datetime.now(UTC) - timedelta(minutes=10)
    await patched_uow.session.flush()
    queue = FakeJobQueue(status="not_found")

    counts = await service.reconcile_jobs(queue)  # type: ignore[arg-type]

    assert counts["queued_failed"] == 1
    assert counts["reenqueued"] == 0
    assert queue.enqueued == []
    await patched_uow.session.refresh(job)
    assert job.status == "failed"
    assert job.message.startswith("reconciler: cannot reconstruct parameters")
    assert "detect_faces" in job.message
    assert "episode_id" in job.message

    again = await service.reconcile_jobs(queue)  # type: ignore[arg-type]
    assert again["queued_seen"] == 0
    assert again["queued_failed"] == 0


async def test_reconciler_fails_queued_when_reenqueue_cannot(
    patched_uow: UnitOfWork,
) -> None:
    service = JobService(patched_uow)
    job = await service.create("gc_resources")
    job.enqueued_at = datetime.now(UTC) - timedelta(minutes=10)
    await patched_uow.session.flush()
    queue = FakeJobQueue(enqueue_result=False, status="not_found")

    counts = await service.reconcile_jobs(queue)  # type: ignore[arg-type]

    assert counts["queued_failed"] == 1
    await patched_uow.session.refresh(job)
    assert job.status == "failed"
    assert "reconciler:" in job.message
    assert "no longer holds it" in job.message

    again = await service.reconcile_jobs(queue)  # type: ignore[arg-type]
    assert again["queued_seen"] == 0


async def test_enqueue_reset_row_discards_stale_and_retries(
    patched_uow: UnitOfWork,
) -> None:
    """Fresh row + False + LIVE probe: stale arq key discarded, retry stamps."""

    service = JobService(patched_uow)
    job = await service.create("gc_resources")
    assert job.enqueued_at is None
    queue = FakeJobQueue(enqueue_results=[False, True], status="in_progress")

    result = await service.enqueue(job, queue)  # type: ignore[arg-type]

    assert result.id == job.id
    assert result.enqueued_at is not None
    assert [d["job_id"] for d in queue.discarded] == [job.id]
    assert len(queue.enqueued) == 2


async def test_enqueue_stamped_duplicate_does_not_discard(
    patched_uow: UnitOfWork,
) -> None:
    """A row already stamped enqueued_at keeps the live-duplicate shortcut."""

    service = JobService(patched_uow)
    job = await service.create("gc_resources")
    stamped = datetime.now(UTC) - timedelta(minutes=1)
    job.enqueued_at = stamped
    await patched_uow.session.flush()
    queue = FakeJobQueue(enqueue_result=False, status="in_progress")

    result = await service.enqueue(job, queue)  # type: ignore[arg-type]

    assert result.id == job.id
    assert queue.discarded == []
    assert len(queue.enqueued) == 1


async def test_reconciler_reenqueues_stale_queued_in_progress_only(
    patched_uow: UnitOfWork,
) -> None:
    """DB-queued + arq in_progress-only key past stale: discard + re-enqueue."""

    service = JobService(patched_uow)
    job = await service.create("gc_resources")
    job.enqueued_at = datetime.now(UTC) - timedelta(minutes=10)
    await patched_uow.session.flush()
    queue = FakeJobQueue(status="in_progress")

    counts = await service.reconcile_jobs(queue)  # type: ignore[arg-type]

    assert counts["reenqueued"] == 1
    assert [d["job_id"] for d in queue.discarded] == [job.id]
    assert [entry["job_id"] for entry in queue.enqueued] == [job.id]


@pytest.mark.parametrize("ongoing", [None, 0])
async def test_reconciler_requeues_stranded_running_when_queue_idle(
    patched_uow: UnitOfWork, ongoing: int | None
) -> None:
    """Running + in_progress + stale anchor + idle/unknown queue: requeue."""

    service = JobService(patched_uow)
    job = await service.create("gc_resources")
    assert await service.mark_running(job.id)
    job.started_at = datetime.now(UTC) - timedelta(minutes=10)
    await patched_uow.session.flush()
    queue = FakeJobQueue(status="in_progress", ongoing=ongoing)

    counts = await service.reconcile_jobs(queue)  # type: ignore[arg-type]

    assert counts["reenqueued"] == 1
    assert counts["running_failed"] == 0
    assert [d["job_id"] for d in queue.discarded] == [job.id]
    assert [entry["job_id"] for entry in queue.enqueued] == [job.id]
    await patched_uow.session.refresh(job)
    assert job.status == "queued"
    assert job.started_at is None
    assert job.enqueued_at is not None


async def test_reconciler_leaves_running_when_queue_busy(
    patched_uow: UnitOfWork,
) -> None:
    service = JobService(patched_uow)
    job = await service.create("gc_resources")
    assert await service.mark_running(job.id)
    job.started_at = datetime.now(UTC) - timedelta(minutes=10)
    await patched_uow.session.flush()
    queue = FakeJobQueue(status="in_progress", ongoing=1)

    counts = await service.reconcile_jobs(queue)  # type: ignore[arg-type]

    assert counts["reenqueued"] == 0
    assert queue.discarded == []
    assert queue.enqueued == []
    await patched_uow.session.refresh(job)
    assert job.status == "running"


async def test_reconciler_leaves_fresh_running(patched_uow: UnitOfWork) -> None:
    service = JobService(patched_uow)
    job = await service.create("gc_resources")
    assert await service.mark_running(job.id)
    queue = FakeJobQueue(status="in_progress", ongoing=0)

    counts = await service.reconcile_jobs(queue)  # type: ignore[arg-type]

    assert counts["reenqueued"] == 0
    assert queue.discarded == []
    assert queue.enqueued == []
    await patched_uow.session.refresh(job)
    assert job.status == "running"


async def test_reconciler_stale_threshold_boundary(patched_uow: UnitOfWork) -> None:
    """The stale cutoff is inclusive: exactly stale_after_s old is repaired,
    one second younger is left alone (injected clock, no wall time)."""

    service = JobService(patched_uow)
    stale = await service.create("gc_resources")
    fresh = await service.create("gc_exports")
    now = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    stale.enqueued_at = now - timedelta(seconds=300)
    fresh.enqueued_at = now - timedelta(seconds=299)
    await patched_uow.session.flush()
    queue = FakeJobQueue(status="not_found")

    counts = await service.reconcile_jobs(queue, now=now)  # type: ignore[arg-type]

    assert counts["queued_seen"] == 1
    assert counts["reenqueued"] == 1
    assert [entry["job_id"] for entry in queue.enqueued] == [stale.id]
    await patched_uow.session.refresh(fresh)
    assert fresh.status == "queued"
    assert fresh.enqueued_at == now - timedelta(seconds=299)


async def test_reconciler_fails_running_row_when_arq_reports_complete(
    patched_uow: UnitOfWork,
) -> None:
    """Running row whose arq job reports "complete" (not just "not_found")
    is failed once, like a vanished job, and never touched again."""

    service = JobService(patched_uow)
    job = await service.create("gc_resources")
    assert await service.mark_running(job.id)
    queue = FakeJobQueue(status="complete")

    counts = await service.reconcile_jobs(queue)  # type: ignore[arg-type]

    assert counts["running_failed"] == 1
    assert counts["reenqueued"] == 0
    await patched_uow.session.refresh(job)
    assert job.status == "failed"
    assert job.message.startswith("reconciler:")

    again = await service.reconcile_jobs(queue)  # type: ignore[arg-type]
    assert again["running_failed"] == 0


async def test_reconciler_fails_stranded_running_row_without_params(
    patched_uow: UnitOfWork,
) -> None:
    """Stranded running row (in-progress key only, idle queue) whose params
    cannot be reconstructed fails visibly instead of being requeued to a
    guaranteed TypeError."""

    service = JobService(patched_uow)
    job = await service.create(
        "detect_faces", params={"episode_id": "01a251e0-0000-7000-8000-0000000000aa"}
    )
    job.params = {}
    assert await service.mark_running(job.id)
    job.started_at = datetime.now(UTC) - timedelta(minutes=10)
    await patched_uow.session.flush()
    queue = FakeJobQueue(status="in_progress", ongoing=0)

    counts = await service.reconcile_jobs(queue)  # type: ignore[arg-type]

    assert counts["running_failed"] == 1
    assert counts["reenqueued"] == 0
    assert queue.discarded == []
    assert queue.enqueued == []
    await patched_uow.session.refresh(job)
    assert job.status == "failed"
    assert job.message.startswith("reconciler: cannot reconstruct parameters")
    assert "episode_id" in job.message


@pytest.mark.parametrize("kind", ["gc_resources", "gc_exports"])
def test_gc_tasks_use_the_cpu_queue(kind: str) -> None:
    assert TASK_REGISTRY.get(kind).queue == "cpu"


async def test_gc_resources_task_forwards_and_reports_counts(
    monkeypatch: pytest.MonkeyPatch, patched_uow: UnitOfWork
) -> None:
    from app.queue import tasks as task_module
    from app.services.gc import ResourceGcResult

    class FakeService:
        def __init__(self, uow: UnitOfWork) -> None:
            pass

        async def sweep(self, *, progress=None):  # noqa: ANN001, ANN201
            if progress is not None:
                await progress(1.0, "done")
            return ResourceGcResult(
                seen=3,
                referenced=1,
                deleted=1,
                bytes_freed=5,
                dirs_pruned=1,
                warnings=("skipped an unreadable revision manifest",),
            )

    monkeypatch.setattr(task_module, "ResourceGcService", FakeService)

    result = await task_module.gc_resources({})

    assert result["seen"] == 3
    assert result["deleted"] == 1
    assert result["bytes_freed"] == 5
    assert all(isinstance(value, int) for value in result.values())


async def test_gc_exports_task_forwards_and_reports_counts(
    monkeypatch: pytest.MonkeyPatch, patched_uow: UnitOfWork
) -> None:
    from app.queue import tasks as task_module
    from app.services.gc import ExportGcResult

    class FakeService:
        def __init__(self, uow: UnitOfWork) -> None:
            pass

        async def sweep(self, *, progress=None):  # noqa: ANN001, ANN201
            if progress is not None:
                await progress(1.0, "done")
            return ExportGcResult(seen=2, deleted=2, bytes_freed=9, dirs_pruned=1)

    monkeypatch.setattr(task_module, "ExportGcService", FakeService)

    result = await task_module.gc_exports({})

    assert result["seen"] == 2
    assert result["deleted"] == 2
    assert result["bytes_freed"] == 9


@pytest.mark.parametrize(
    "kind",
    [
        "gc_resources",
        "gc_exports",
        "reconcile_jobs",
        "analyze_episode",
        "detect_faces",
        "embed_faces",
        "diarize_episode",
        "embed_voices",
        "transcribe",
        "detect_asd",
        "backfill_asd_tracks",
    ],
)
def test_explicit_action_kinds_rerun_after_success(kind: str) -> None:
    # Unique invariant only; the rerun mechanism itself is covered by
    # test_succeeded_job_reruns_only_when_requested.
    assert kind in RERUN_SUCCEEDED_KINDS


class _ArqPoolStub:
    """Records the two pool calls ``JobQueue.enqueue`` makes, in order."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []
        self.values: dict[str, bytes] = {}

    async def zrem(self, name: str, member: str) -> int:
        self.calls.append(("zrem", (name, member)))
        return 1

    async def delete(self, *keys: str) -> int:
        self.calls.append(("delete", keys))
        return len(keys)

    async def get(self, key: str) -> bytes | None:
        return self.values.get(key)

    async def enqueue_job(
        self, kind: str, *, _job_id: str, _queue_name: str, **kwargs: Any
    ) -> object:
        self.calls.append(("enqueue_job", (kind, _job_id, _queue_name, kwargs)))
        return object()


async def test_enqueue_clears_stale_abort_markers_first() -> None:
    """Cancel then re-run must not be aborted by the previous cancel's marker."""

    pool = _ArqPoolStub()
    queue = JobQueue(pool)  # type: ignore[arg-type]
    job_id = UUID("01a251e0-0000-7000-8000-0000000000aa")

    assert await queue.enqueue(kind="transcribe", queue="cpu", job_id=job_id)

    assert pool.calls == [
        ("zrem", (queue_client.abort_jobs_ss, str(job_id))),
        ("enqueue_job", ("transcribe", str(job_id), "cpu", {})),
    ]


async def test_discard_deletes_job_result_and_in_progress_keys() -> None:
    pool = _ArqPoolStub()
    queue = JobQueue(pool)  # type: ignore[arg-type]
    job_id = UUID("01a251e0-0000-7000-8000-0000000000aa")

    await queue.discard(job_id=job_id, queue="cpu")

    assert pool.calls == [
        (
            "delete",
            (
                queue_client.job_key_prefix + str(job_id),
                queue_client.result_key_prefix + str(job_id),
                queue_client.in_progress_key_prefix + str(job_id),
            ),
        ),
        ("zrem", (queue_client.abort_jobs_ss, str(job_id))),
        ("zrem", ("cpu", str(job_id))),
    ]


async def test_queue_ongoing_parses_health_check() -> None:
    pool = _ArqPoolStub()
    queue = JobQueue(pool)  # type: ignore[arg-type]
    key = "cpu" + queue_client.health_check_key_suffix
    assert await queue.queue_ongoing("cpu") is None
    pool.values[key] = b"failed=0 j_retried=0 j_ongoing=3 queued=7"
    assert await queue.queue_ongoing("cpu") == 3
    pool.values[key] = b"no-counter-here"
    assert await queue.queue_ongoing("cpu") is None


def test_lock_lease_settings_leave_room_for_the_heartbeat() -> None:
    assert settings.lock_heartbeat_s * 1000 < settings.lock_ttl_ms
    with pytest.raises(ValidationError, match="LOCK_HEARTBEAT"):
        Settings(lock_ttl_ms=1000, lock_heartbeat_s=1.0)
    assert Settings(lock_ttl_ms=1000, lock_heartbeat_s=0.5).lock_ttl_ms == 1000


class FakeLockClient:
    """Dictionary-backed Valkey with the lock subset's semantics."""

    def __init__(self) -> None:
        self.values: dict[str, bytes] = {}
        self.evals: list[tuple[str, int, tuple[str | int, ...]]] = []

    async def set(
        self, name: str, value: str, *, nx: bool = False, px: int | None = None
    ) -> bool | None:
        if nx and name in self.values:
            return None
        self.values[name] = value.encode()
        return True

    async def get(self, name: str) -> bytes | None:
        return self.values.get(name)

    async def eval(self, script: str, numkeys: int, *keys_and_args: str | int) -> int:
        """Emulate the two compare-and-* scripts closely enough to prove intent."""

        self.evals.append((script, numkeys, keys_and_args))
        key = str(keys_and_args[0])
        owner = str(keys_and_args[1])
        current = self.values.get(key)
        if current is None or current.decode() != owner:
            return 0
        if "pexpire" in script:
            return 1
        self.values.pop(key, None)
        return 1


async def test_lock_is_exclusive_and_ownership_checked() -> None:
    client: LockClient = FakeLockClient()
    lock = GpuLock(client, "0", ttl_ms=1000)

    assert await lock.acquire("job-1")
    assert not await lock.acquire("job-2")
    assert await lock.holder() == "job-1"

    assert not await lock.extend("job-2")
    assert await lock.extend("job-1")

    assert not await lock.release("job-2")
    assert await lock.holder() == "job-1"
    assert await lock.release("job-1")
    assert await lock.holder() is None
    assert await lock.acquire("job-2")


async def test_lock_lua_never_touches_another_owner() -> None:
    """The compare happens inside Valkey; a stale owner cannot DEL or PEXPIRE."""

    client = FakeLockClient()
    lock = GpuLock(client, "0", ttl_ms=1000)
    assert await lock.acquire("job-1")
    # As after job-1's lease expired and job-2 acquired the device.
    client.values[lock.key] = b"job-2"
    client.evals.clear()

    assert not await lock.release("job-1")
    assert not await lock.extend("job-1")

    assert client.values[lock.key] == b"job-2"
    assert len(client.evals) == 2
    assert all(numkeys == 1 for _, numkeys, _ in client.evals)
    assert all(args[1] == "job-1" for _, _, args in client.evals)
    # Both operations are scripts, never a blind DEL/PEXPIRE by key alone.
    assert any("del" in script for script, _, _ in client.evals)
    assert any("pexpire" in script for script, _, _ in client.evals)


async def test_heartbeat_marks_lock_lost_and_stops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lost lease is loud and stops the heartbeat instead of extending blindly."""

    lock = GpuLock(FakeLockClient(), "0", ttl_ms=1000)
    errors: list[str] = []

    async def lost(_self: GpuLock, _job_id: str) -> bool:
        return False

    monkeypatch.setattr(GpuLock, "extend", lost)
    monkeypatch.setattr(
        "app.queue.locks.logger.error",
        lambda message, *args, **_kwargs: errors.append(message % args),
    )
    # interval 0: one yield, then the failed extension ends the loop.
    await _heartbeat(lock, "job-1", 0)

    assert lock.lost is True
    assert errors and "lost GPU lock" in errors[0]


async def test_gpu_lock_releases_on_failure() -> None:
    client = FakeLockClient()
    ctx = {"redis": client, "job_id": "job-1"}

    with pytest.raises(RuntimeError, match="boom"):
        async with gpu_lock(ctx, "0", ttl_ms=1000, heartbeat_s=3600):
            assert "lock:gpu:0" in client.values
            raise RuntimeError("boom")

    assert "lock:gpu:0" not in client.values


async def test_gpu_lock_fails_fast_when_busy() -> None:
    client = FakeLockClient()
    first = {"redis": client, "job_id": "job-1"}
    second = {"redis": client, "job_id": "job-2"}

    async with gpu_lock(first, "0", ttl_ms=1000, heartbeat_s=3600):
        with pytest.raises(GpuBusyError, match="busy"):
            async with gpu_lock(second, "0", ttl_ms=1000, heartbeat_s=3600):
                pass
        assert await GpuLock(client, "0").holder() == "job-1"

    assert await GpuLock(client, "0").holder() is None


# ------------------------------------------------------------- analysis chain


async def _chain_episode(uow: UnitOfWork, *, angles: bool = True) -> UUID:
    """An episode (optionally with one angle source) for chain tests."""

    show = await uow.repository(Show).add(ShowFactory.build())
    episode = await uow.repository(Episode).add(EpisodeFactory.build(show_id=show.id))
    if angles:
        from app.models.source import Source

        uow.session.add(Source(episode_id=episode.id, kind="angle", key="cam0", path="cam0.mp4"))
    await uow.commit()
    return episode.id


def _identity_on(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    model = tmp_path / "sface.onnx"
    model.write_bytes(b"fake model")
    monkeypatch.setattr(settings, "face_embed_backend", "sface")
    monkeypatch.setattr(settings, "face_embed_model_path", model)


async def _stage_by_kind(uow: UnitOfWork, root_id: UUID, kind: str) -> Job:
    from app.repositories.job import JobRepository

    rows = await uow.repo(JobRepository).by_chain(root_id)
    row = next(r for r in rows if r.kind == kind)
    await uow.session.refresh(row)
    return row


async def _succeed_stage(service: JobService, uow: UnitOfWork, stage: Job) -> Job:
    assert await service.mark_running(stage.id)
    assert await service.mark_succeeded(stage.id)
    await uow.session.refresh(stage)
    return stage


async def test_create_analysis_chain_creates_running_root_and_first_stage_only(
    patched_uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _identity_on(monkeypatch, tmp_path)
    monkeypatch.setattr(settings, "include_asd", True)
    episode_id = await _chain_episode(patched_uow)
    service = JobService(patched_uow)
    queue = FakeJobQueue()

    root = await service.create_analysis_chain(queue, episode_id)

    assert root.kind == "analyze_episode"
    assert root.status == "running"
    assert root.params["include_asd"] is True
    assert root.params["chain_stages"] == [
        "detect_faces",
        "embed_faces",
        "diarize_episode",
        "embed_voices",
        "detect_asd_program",
        "detect_asd_others",
    ]
    # Only stage one was enqueued; the root itself never reaches arq.
    assert [e["kind"] for e in queue.enqueued] == ["detect_faces"]
    assert queue.enqueued[0]["job_id"] != root.id
    assert queue.enqueued[0]["params"] == {
        "episode_id": str(episode_id),
        "chain_job_id": str(root.id),
    }
    first = await _stage_by_kind(patched_uow, root.id, "detect_faces")
    assert first.status == "queued"
    assert first.episode_id == episode_id


@pytest.mark.parametrize(
    ("angles", "identity", "asd_arg", "expected"),
    [
        (
            True,
            True,
            True,
            [
                "detect_faces",
                "embed_faces",
                "diarize_episode",
                "embed_voices",
                "detect_asd_program",
                "detect_asd_others",
            ],
        ),
        (
            True,
            False,
            True,
            [
                "detect_faces",
                "diarize_episode",
                "embed_voices",
                "detect_asd_program",
                "detect_asd_others",
            ],
        ),
        (
            True,
            True,
            False,
            ["detect_faces", "embed_faces", "diarize_episode", "embed_voices"],
        ),
        (False, True, True, ["diarize_episode", "embed_voices"]),
        (False, False, False, ["diarize_episode", "embed_voices"]),
    ],
)
async def test_create_analysis_chain_stage_gating(
    patched_uow: UnitOfWork,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    angles: bool,
    identity: bool,
    asd_arg: bool,
    expected: list[str],
) -> None:
    # Mirrors the old analyze() gate resolved at creation from sources:
    # face stages need angles, embed_faces needs identity, ASD needs the
    # resolved include_asd and angles.
    if identity:
        _identity_on(monkeypatch, tmp_path)
    else:
        monkeypatch.setattr(settings, "face_embed_backend", None)
    monkeypatch.setattr(settings, "include_asd", True)
    episode_id = await _chain_episode(patched_uow, angles=angles)

    root = await JobService(patched_uow).create_analysis_chain(
        FakeJobQueue(), episode_id, include_asd=asd_arg
    )

    assert root.params["chain_stages"] == expected
    assert root.params["include_asd"] is asd_arg


async def test_create_analysis_chain_dedupes_active_root(
    patched_uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "face_embed_backend", None)
    episode_id = await _chain_episode(patched_uow)
    service = JobService(patched_uow)
    queue = FakeJobQueue()

    first = await service.create_analysis_chain(queue, episode_id)
    second = await service.create_analysis_chain(queue, episode_id)

    assert second.id == first.id
    assert [e["kind"] for e in queue.enqueued] == ["detect_faces"]
    from app.repositories.job import JobRepository

    rows = await patched_uow.repo(JobRepository).by_chain(first.id)
    assert [r.kind for r in rows] == ["detect_faces"]
    roots = [
        j
        for j in await patched_uow.repo(JobRepository).active_for_episode(episode_id)
        if j.kind == "analyze_episode"
    ]
    assert len(roots) == 1


async def test_chain_advance_walks_stages_in_order_progress_monotonic(
    patched_uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _identity_on(monkeypatch, tmp_path)
    monkeypatch.setattr(settings, "include_asd", True)
    episode_id = await _chain_episode(patched_uow)
    service = JobService(patched_uow)
    queue = FakeJobQueue()
    root = await service.create_analysis_chain(queue, episode_id)
    stages = list(root.params["chain_stages"])
    progresses: list[float] = []

    for position, kind in enumerate(stages):
        stage = await _stage_by_kind(patched_uow, root.id, kind)
        await _succeed_stage(service, patched_uow, stage)
        root = await service.advance_chain(queue, root=root, finished=stage)
        await patched_uow.session.refresh(root)
        progresses.append(root.progress)
        if position + 1 < len(stages):
            # Live root messages name the CURRENT (next) stage plus the
            # manual-repair hint.
            nxt = stages[position + 1]
            label = f"stage {position + 2}/{len(stages)} {nxt}"
            assert label in root.message
            assert "manual repair" in root.message

    assert progresses == sorted(progresses)
    assert progresses[-2] == pytest.approx(0.9633)
    assert "analysis complete" in root.message
    assert "manual repair" not in root.message
    assert root.status == "succeeded"
    assert root.progress == pytest.approx(1.0)
    assert root.finished_at is not None
    # Enqueues follow stage order and never include the root kind.
    assert [e["kind"] for e in queue.enqueued] == stages
    assert all(e["job_id"] != root.id for e in queue.enqueued)


async def test_chain_advance_duplicate_delivery_is_idempotent(
    patched_uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "face_embed_backend", None)
    episode_id = await _chain_episode(patched_uow)
    service = JobService(patched_uow)
    queue = FakeJobQueue()
    root = await service.create_analysis_chain(queue, episode_id)
    stage = await _succeed_stage(
        service, patched_uow, await _stage_by_kind(patched_uow, root.id, "detect_faces")
    )

    root = await service.advance_chain(queue, root=root, finished=stage)
    enqueued_after_first = list(queue.enqueued)
    root = await service.advance_chain(queue, root=root, finished=stage)

    assert queue.enqueued == enqueued_after_first
    assert root.progress == pytest.approx(0.25)
    from app.repositories.job import JobRepository

    rows = await patched_uow.repo(JobRepository).by_chain(root.id)
    assert [r.kind for r in rows] == ["detect_faces", "diarize_episode"]


async def test_chain_fatal_failure_fails_root_and_stops(
    patched_uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "face_embed_backend", None)
    episode_id = await _chain_episode(patched_uow)
    service = JobService(patched_uow)
    queue = FakeJobQueue()
    root = await service.create_analysis_chain(queue, episode_id)
    stage = await _stage_by_kind(patched_uow, root.id, "detect_faces")
    await _succeed_stage(service, patched_uow, stage)
    root = await service.advance_chain(queue, root=root, finished=stage)
    diarize = await _stage_by_kind(patched_uow, root.id, "diarize_episode")

    root = await service.advance_chain(
        queue, root=root, finished=diarize, failed=True, error="boom"
    )

    assert root.status == "failed"
    stages = root.params["chain_stages"]
    label = stages.index("diarize_episode") + 1
    assert f"stage {label}/{len(stages)} diarize_episode failed: boom" in root.message
    assert "resume by re-POSTing analyze_episode" in root.message
    from app.repositories.job import JobRepository

    rows = await patched_uow.repo(JobRepository).by_chain(root.id)
    assert [r.kind for r in rows] == ["detect_faces", "diarize_episode"]


async def test_chain_best_effort_failure_continues_with_suffix(
    patched_uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _identity_on(monkeypatch, tmp_path)
    episode_id = await _chain_episode(patched_uow)
    service = JobService(patched_uow)
    queue = FakeJobQueue()
    root = await service.create_analysis_chain(queue, episode_id)
    detect = await _succeed_stage(
        service, patched_uow, await _stage_by_kind(patched_uow, root.id, "detect_faces")
    )
    root = await service.advance_chain(queue, root=root, finished=detect)
    embed = await _stage_by_kind(patched_uow, root.id, "embed_faces")

    root = await service.advance_chain(queue, root=root, finished=embed, failed=True, error="boom")

    assert root.status == "running"
    assert "embed_faces failed: boom (continuing)" in root.message
    diarize = await _stage_by_kind(patched_uow, root.id, "diarize_episode")
    assert diarize.status == "queued"
    assert queue.enqueued[-1]["kind"] == "diarize_episode"


async def test_chain_cancel_cancels_child_and_blocks_advance(
    patched_uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "face_embed_backend", None)
    episode_id = await _chain_episode(patched_uow)
    service = JobService(patched_uow)
    queue = FakeJobQueue()
    root = await service.create_analysis_chain(queue, episode_id)
    child = await _stage_by_kind(patched_uow, root.id, "detect_faces")

    cancelled = await service.cancel(root.id, queue)

    assert cancelled.status == "cancelled"
    await patched_uow.session.refresh(child)
    assert child.status == "cancelled"
    # The child is aborted under its own queue; the root never reaches arq.
    assert queue.aborted == [{"job_id": child.id, "queue": "cpu"}]
    # A late stage-success delivery cannot resurrect the chain.
    root = await service.advance_chain(queue, root=cancelled, finished=child)
    assert root.status == "cancelled"
    from app.repositories.job import JobRepository

    rows = await patched_uow.repo(JobRepository).by_chain(root.id)
    assert [r.kind for r in rows] == ["detect_faces"]


async def test_chain_stage_start_aborts_when_root_cancelled(
    patched_uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.queue import tasks as task_module

    monkeypatch.setattr(settings, "face_embed_backend", None)
    episode_id = await _chain_episode(patched_uow)
    service = JobService(patched_uow)
    root = await service.create_analysis_chain(FakeJobQueue(), episode_id)
    stage = await _stage_by_kind(patched_uow, root.id, "detect_faces")
    await service.cancel(root.id)  # DB-only cancel of root + child
    called: list[UUID] = []

    class RecordingTracks:
        def __init__(self, uow: UnitOfWork) -> None:
            pass

        async def detect_faces(self, ep_id: UUID, progress: object = None):
            called.append(ep_id)
            return []

        async def refresh_speaker_resolution(self, _ep: UUID):
            pass

    monkeypatch.setattr(task_module, "TrackService", RecordingTracks)

    result = await task_module.detect_faces(
        {"job_id": str(stage.id)},
        str(episode_id),
        chain_job_id=str(root.id),
    )

    assert result["chain_cancelled"] is True
    assert called == []


async def test_pump_repairs_missed_enqueue_after_stage_success(
    patched_uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "face_embed_backend", None)
    episode_id = await _chain_episode(patched_uow)
    service = JobService(patched_uow)
    root = await service.create_analysis_chain(FakeJobQueue(), episode_id)
    stage = await _succeed_stage(
        service, patched_uow, await _stage_by_kind(patched_uow, root.id, "detect_faces")
    )
    # Simulate a worker that died between the stage transition and advance:
    # no diarize row exists yet. The pump completes the missed step.
    queue = FakeJobQueue()
    counts = await service.reconcile_jobs(queue)  # type: ignore[arg-type]

    assert counts["chain_pumped"] == 1
    diarize = await _stage_by_kind(patched_uow, root.id, "diarize_episode")
    assert diarize.status == "queued"
    assert [e["kind"] for e in queue.enqueued] == ["diarize_episode"]
    await patched_uow.session.refresh(root)
    assert root.status == "running"
    assert root.progress == pytest.approx(0.25)
    _ = stage


async def test_pump_fails_root_on_fatal_stage_failure(
    patched_uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "face_embed_backend", None)
    episode_id = await _chain_episode(patched_uow)
    service = JobService(patched_uow)
    root = await service.create_analysis_chain(FakeJobQueue(), episode_id)
    stage = await _stage_by_kind(patched_uow, root.id, "detect_faces")
    assert await service.mark_running(stage.id)
    assert await service.mark_failed(stage.id, "RuntimeError: boom")

    await service.reconcile_jobs(FakeJobQueue())  # type: ignore[arg-type]

    await patched_uow.session.refresh(root)
    assert root.status == "failed"
    stages = root.params["chain_stages"]
    assert f"stage 1/{len(stages)} detect_faces failed" in root.message
    from app.repositories.job import JobRepository

    rows = await patched_uow.repo(JobRepository).by_chain(root.id)
    assert [r.kind for r in rows] == ["detect_faces"]


async def test_pump_advances_past_failed_best_effort_stage(
    patched_uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _identity_on(monkeypatch, tmp_path)
    episode_id = await _chain_episode(patched_uow)
    service = JobService(patched_uow)
    queue = FakeJobQueue()
    root = await service.create_analysis_chain(queue, episode_id)
    detect = await _succeed_stage(
        service, patched_uow, await _stage_by_kind(patched_uow, root.id, "detect_faces")
    )
    root = await service.advance_chain(queue, root=root, finished=detect)
    embed = await _stage_by_kind(patched_uow, root.id, "embed_faces")
    assert await service.mark_running(embed.id)
    assert await service.mark_failed(embed.id, "RuntimeError: kaboom")

    pump_queue = FakeJobQueue()
    await service.reconcile_jobs(pump_queue)  # type: ignore[arg-type]

    await patched_uow.session.refresh(root)
    assert root.status == "running"
    assert "embed_faces failed: RuntimeError: kaboom (continuing)" in root.message
    diarize = await _stage_by_kind(patched_uow, root.id, "diarize_episode")
    assert diarize.status == "queued"
    assert [e["kind"] for e in pump_queue.enqueued] == ["diarize_episode"]


async def test_pump_cancels_child_of_cancelled_root(
    patched_uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.repositories.job import JobRepository

    monkeypatch.setattr(settings, "face_embed_backend", None)
    episode_id = await _chain_episode(patched_uow)
    service = JobService(patched_uow)
    root = await service.create_analysis_chain(FakeJobQueue(), episode_id)
    child = await _stage_by_kind(patched_uow, root.id, "detect_faces")
    # Cancel raced child creation: the root row is cancelled directly,
    # bypassing the cancel cascade, leaving a queued child behind.
    jobs = patched_uow.repo(JobRepository)
    async with patched_uow.transaction():
        assert await jobs.transition(root.id, from_statuses=("running",), status="cancelled")

    queue = FakeJobQueue()
    counts = await service.reconcile_jobs(queue)  # type: ignore[arg-type]

    assert counts["chain_cancelled"] >= 1
    await patched_uow.session.refresh(child)
    assert child.status == "cancelled"
    assert queue.aborted == [{"job_id": child.id, "queue": "cpu"}]


async def test_pump_enqueues_unstamped_live_queued_stage(
    patched_uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Live queued stage row that was never stamped enqueued (worker died
    mid-advance): the pump enqueues exactly that row, once."""

    monkeypatch.setattr(settings, "face_embed_backend", None)
    episode_id = await _chain_episode(patched_uow)
    service = JobService(patched_uow)
    root = await service.create_analysis_chain(FakeJobQueue(), episode_id)
    stage = await _stage_by_kind(patched_uow, root.id, "detect_faces")
    stage.enqueued_at = None
    await patched_uow.session.flush()

    queue = FakeJobQueue()
    counts = await service.reconcile_jobs(queue)  # type: ignore[arg-type]

    assert counts["chain_pumped"] == 1
    assert [e["kind"] for e in queue.enqueued] == ["detect_faces"]
    assert queue.enqueued[0]["job_id"] == stage.id
    await patched_uow.session.refresh(stage)
    assert stage.status == "queued"
    assert stage.enqueued_at is not None
    await patched_uow.session.refresh(root)
    assert root.status == "running"


async def test_pump_completes_root_when_final_stage_succeeded_without_advance(
    patched_uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missed final epilogue: every stage row succeeded but the root is
    still running. The pump completes the root instead of inventing a
    next stage."""

    monkeypatch.setattr(settings, "face_embed_backend", None)
    monkeypatch.setattr(settings, "include_asd", False)
    episode_id = await _chain_episode(patched_uow)
    service = JobService(patched_uow)
    queue = FakeJobQueue()
    root = await service.create_analysis_chain(queue, episode_id)
    stages = list(root.params["chain_stages"])
    for kind in stages[:-1]:
        stage = await _succeed_stage(
            service, patched_uow, await _stage_by_kind(patched_uow, root.id, kind)
        )
        root = await service.advance_chain(queue, root=root, finished=stage)
    last = await _succeed_stage(
        service, patched_uow, await _stage_by_kind(patched_uow, root.id, stages[-1])
    )
    _ = last  # no advance_chain call: the missed epilogue

    pump_queue = FakeJobQueue()
    counts = await service.reconcile_jobs(pump_queue)  # type: ignore[arg-type]

    assert counts["chain_pumped"] == 1
    assert pump_queue.enqueued == []
    await patched_uow.session.refresh(root)
    assert root.status == "succeeded"
    assert root.progress == pytest.approx(1.0)
    assert root.finished_at is not None
    assert "analysis complete" in root.message


async def test_pump_fails_root_on_cancelled_stage_row(
    patched_uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cancelled (not failed) stage row fails the root through the pump:
    the chain stops with a "stage cancelled" reason and nothing enqueues."""

    monkeypatch.setattr(settings, "face_embed_backend", None)
    episode_id = await _chain_episode(patched_uow)
    service = JobService(patched_uow)
    root = await service.create_analysis_chain(FakeJobQueue(), episode_id)
    stage = await _stage_by_kind(patched_uow, root.id, "detect_faces")
    assert await service.mark_running(stage.id)
    assert await service.mark_cancelled(stage.id)

    queue = FakeJobQueue()
    counts = await service.reconcile_jobs(queue)  # type: ignore[arg-type]

    assert counts["chain_failed"] == 1
    assert queue.enqueued == []
    await patched_uow.session.refresh(root)
    assert root.status == "failed"
    stages = root.params["chain_stages"]
    assert f"stage 1/{len(stages)} detect_faces failed: stage cancelled" in root.message
    from app.repositories.job import JobRepository

    rows = await patched_uow.repo(JobRepository).by_chain(root.id)
    assert [r.kind for r in rows] == ["detect_faces"]


async def test_reconciler_never_reenqueues_or_fails_root(
    patched_uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "face_embed_backend", None)
    episode_id = await _chain_episode(patched_uow)
    service = JobService(patched_uow)
    root = await service.create_analysis_chain(FakeJobQueue(), episode_id)
    queue = FakeJobQueue(status="not_found")

    counts = await service.reconcile_jobs(queue)  # type: ignore[arg-type]

    assert all(e["kind"] != "analyze_episode" for e in queue.enqueued)
    await patched_uow.session.refresh(root)
    assert root.status == "running"
    # A stale queued root is skipped too (the pump owns roots): backdate it
    # and confirm the generic re-enqueue path still never touches it.
    root.status = "queued"
    root.enqueued_at = datetime.now(UTC) - timedelta(minutes=10)
    await patched_uow.session.flush()
    counts = await service.reconcile_jobs(queue)  # type: ignore[arg-type]
    assert all(e["kind"] != "analyze_episode" for e in queue.enqueued)
    await patched_uow.session.refresh(root)
    assert root.status == "queued"
    _ = counts


async def test_enqueue_refuses_chain_root(
    patched_uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "face_embed_backend", None)
    episode_id = await _chain_episode(patched_uow)
    service = JobService(patched_uow)
    root = await service.create_analysis_chain(FakeJobQueue(), episode_id)
    root.status = "queued"
    await patched_uow.session.flush()
    queue = FakeJobQueue()

    result = await service.enqueue(root, queue)  # type: ignore[arg-type]

    assert result.id == root.id
    assert queue.enqueued == []


async def test_embed_faces_task_in_chain_best_effort_continues(
    patched_uow: UnitOfWork,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from app.queue import tasks as task_module

    _identity_on(monkeypatch, tmp_path)
    episode_id = await _chain_episode(patched_uow)
    service = JobService(patched_uow)
    queue = FakeJobQueue()
    root = await service.create_analysis_chain(queue, episode_id)
    detect = await _succeed_stage(
        service, patched_uow, await _stage_by_kind(patched_uow, root.id, "detect_faces")
    )
    root = await service.advance_chain(queue, root=root, finished=detect)
    embed = await _stage_by_kind(patched_uow, root.id, "embed_faces")
    monkeypatch.setattr(task_module, "JobQueue", lambda _pool: queue)
    leak = tmp_path / "datasets" / "models" / "sface.onnx"

    class FailingEmbedTracks:
        def __init__(self, uow: UnitOfWork) -> None:
            pass

        async def embed_faces(self, _ep: UUID, progress: object = None):
            raise RuntimeError(f"SFace model file is missing: {leak}")

    monkeypatch.setattr(task_module, "TrackService", FailingEmbedTracks)
    wrapper = wrap_task("embed_faces", TASK_REGISTRY.get("embed_faces"))

    with pytest.raises(RuntimeError, match="SFace model file is missing"):
        await wrapper(
            {"job_id": str(embed.id), "redis": object()},
            episode_id=str(episode_id),
            chain_job_id=str(root.id),
        )

    await patched_uow.session.refresh(embed)
    assert embed.status == "failed"
    await patched_uow.session.refresh(root)
    assert root.status == "running"
    assert "embed_faces failed: RuntimeError: SFace model file is missing: <path>" in root.message
    assert str(tmp_path) not in root.message
    diarize = await _stage_by_kind(patched_uow, root.id, "diarize_episode")
    assert diarize.status == "queued"
    assert diarize.enqueued_at is not None


async def test_diarize_task_in_chain_failure_fails_root(
    patched_uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.queue import tasks as task_module

    monkeypatch.setattr(settings, "face_embed_backend", None)
    episode_id = await _chain_episode(patched_uow)
    service = JobService(patched_uow)
    queue = FakeJobQueue()
    root = await service.create_analysis_chain(queue, episode_id)
    detect = await _succeed_stage(
        service, patched_uow, await _stage_by_kind(patched_uow, root.id, "detect_faces")
    )
    root = await service.advance_chain(queue, root=root, finished=detect)
    diarize = await _stage_by_kind(patched_uow, root.id, "diarize_episode")
    monkeypatch.setattr(task_module, "JobQueue", lambda _pool: queue)

    class FailingDiarizeTracks:
        def __init__(self, uow: UnitOfWork) -> None:
            pass

        async def diarize(self, _ep: UUID, progress: object = None):
            raise RuntimeError("diarizer exploded")

    monkeypatch.setattr(task_module, "TrackService", FailingDiarizeTracks)
    wrapper = wrap_task("diarize_episode", TASK_REGISTRY.get("diarize_episode"))

    with pytest.raises(RuntimeError, match="diarizer exploded"):
        await wrapper(
            {"job_id": str(diarize.id), "redis": object()},
            episode_id=str(episode_id),
            chain_job_id=str(root.id),
        )

    await patched_uow.session.refresh(diarize)
    assert diarize.status == "failed"
    await patched_uow.session.refresh(root)
    assert root.status == "failed"
    assert "diarize_episode failed: RuntimeError: diarizer exploded" in root.message
    from app.repositories.job import JobRepository

    rows = await patched_uow.repo(JobRepository).by_chain(root.id)
    assert "embed_voices" not in [r.kind for r in rows]


async def test_detect_asd_program_task_best_effort_and_no_double_record(
    patched_uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.queue import tasks as task_module

    monkeypatch.setattr(settings, "face_embed_backend", None)
    monkeypatch.setattr(settings, "include_asd", True)
    monkeypatch.setattr(settings, "asd_device", "cpu")
    episode_id = await _chain_episode(patched_uow)
    service = JobService(patched_uow)
    queue = FakeJobQueue()
    root = await service.create_analysis_chain(queue, episode_id)
    for kind in ("detect_faces", "diarize_episode", "embed_voices"):
        stage = await _succeed_stage(
            service, patched_uow, await _stage_by_kind(patched_uow, root.id, kind)
        )
        root = await service.advance_chain(queue, root=root, finished=stage)
    program = await _stage_by_kind(patched_uow, root.id, "detect_asd_program")
    monkeypatch.setattr(task_module, "JobQueue", lambda _pool: queue)
    recorded: list[UUID] = []

    class FailingAsdTracks:
        def __init__(self, uow: UnitOfWork) -> None:
            pass

        async def _record_asd_failure(self, ep_id: UUID, **_kwargs: object):
            recorded.append(ep_id)

        async def detect_asd(self, _ep: UUID, progress: object = None, scope: str = "all"):
            raise RuntimeError("cannot load ASD model")

        async def refresh_speaker_resolution(self, _ep: UUID):
            pass

    monkeypatch.setattr(task_module, "TrackService", FailingAsdTracks)
    wrapper = wrap_task("detect_asd_program", TASK_REGISTRY.get("detect_asd_program"))

    with pytest.raises(RuntimeError, match="cannot load ASD model"):
        await wrapper(
            {"job_id": str(program.id), "redis": object()},
            episode_id=str(episode_id),
            chain_job_id=str(root.id),
        )

    # The service records ASD failures itself (Task 2, scope=program); the
    # task hook must not record a second payload.
    assert recorded == []
    await patched_uow.session.refresh(program)
    assert program.status == "failed"
    await patched_uow.session.refresh(root)
    assert root.status == "running"
    assert (
        "detect_asd_program failed: RuntimeError: cannot load ASD model (continuing)"
        in root.message
    )
    others = await _stage_by_kind(patched_uow, root.id, "detect_asd_others")
    assert others.status == "queued"
    assert others.enqueued_at is not None


async def test_analyze_episode_shim_materializes_chain(
    patched_uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.queue import tasks as task_module

    monkeypatch.setattr(settings, "face_embed_backend", None)
    episode_id = await _chain_episode(patched_uow)
    queue = FakeJobQueue()
    monkeypatch.setattr(task_module, "JobQueue", lambda _pool: queue)

    result = await task_module.analyze_episode(
        {"redis": object()}, str(episode_id), include_asd=False
    )

    assert result["episode_id"] == str(episode_id)
    root = await JobService(patched_uow).detail(UUID(result["chain_job_id"]))
    assert root.kind == "analyze_episode"
    assert root.params["chain_stages"] == [
        "detect_faces",
        "diarize_episode",
        "embed_voices",
    ]
    assert root.params["include_asd"] is False
    assert [e["kind"] for e in queue.enqueued] == ["detect_faces"]


async def test_chain_detect_asd_others_failure_is_fatal(
    patched_uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Frozen best-effort set is {embed_faces, detect_asd_program}: the
    # others tail merge failing fails the root instead of advancing.
    monkeypatch.setattr(settings, "face_embed_backend", None)
    monkeypatch.setattr(settings, "include_asd", True)
    episode_id = await _chain_episode(patched_uow)
    service = JobService(patched_uow)
    queue = FakeJobQueue()
    root = await service.create_analysis_chain(queue, episode_id)
    for kind in ("detect_faces", "diarize_episode", "embed_voices", "detect_asd_program"):
        stage = await _succeed_stage(
            service, patched_uow, await _stage_by_kind(patched_uow, root.id, kind)
        )
        root = await service.advance_chain(queue, root=root, finished=stage)
    others = await _stage_by_kind(patched_uow, root.id, "detect_asd_others")

    root = await service.advance_chain(
        queue, root=root, finished=others, failed=True, error="merge exploded"
    )

    assert root.status == "failed"
    stages = root.params["chain_stages"]
    label = stages.index("detect_asd_others") + 1
    assert f"stage {label}/{len(stages)} detect_asd_others failed: merge exploded" in root.message


async def test_repost_pumps_stalled_chain_and_root_carries_hint(
    patched_uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix round 1 (#2): re-POST on an active root pumps a missed epilogue.

    Simulates a worker that died after the stage row succeeded but before
    advance ran: root running, last stage succeeded, no next row. A second
    create returns the same root and enqueues the missing stage, instead of
    dedupe-returning a stalled chain. Live root messages carry the manual
    repair hint (no periodic reconcile schedule exists).
    """

    monkeypatch.setattr(settings, "face_embed_backend", None)
    episode_id = await _chain_episode(patched_uow)
    service = JobService(patched_uow)
    root = await service.create_analysis_chain(FakeJobQueue(), episode_id)
    assert "re-POST /analyze" in root.message
    assert "manual repair" in root.message
    stage = await _succeed_stage(
        service, patched_uow, await _stage_by_kind(patched_uow, root.id, "detect_faces")
    )
    _ = stage  # no advance_chain call: the missed epilogue

    queue = FakeJobQueue()
    again = await service.create_analysis_chain(queue, episode_id)

    assert again.id == root.id
    diarize = await _stage_by_kind(patched_uow, root.id, "diarize_episode")
    assert diarize.status == "queued"
    assert [e["kind"] for e in queue.enqueued] == ["diarize_episode"]
    await patched_uow.session.refresh(again)
    assert again.status == "running"
    assert again.progress == pytest.approx(0.25)
    assert "manual repair" in again.message


async def _fail_stage(service: JobService, stage: Job, message: str) -> Job:
    assert await service.mark_running(stage.id)
    assert await service.mark_failed(stage.id, message)
    return stage


async def _walk_chain(service: JobService, uow: UnitOfWork, queue: FakeJobQueue, root: Job) -> Job:
    for kind in list(root.params["chain_stages"]):
        stage = await _stage_by_kind(uow, root.id, kind)
        await _succeed_stage(service, uow, stage)
        root = await service.advance_chain(queue, root=root, finished=stage)
    return root


async def test_resume_failed_chain_reenqueues_only_failed_stage_same_row(
    patched_uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R4 resume: same root id back to running, ONLY the failed fatal stage
    row is reset (same id, error cleared) and re-enqueued; earlier stage
    rows keep id/status and aggregate progress never regresses."""
    monkeypatch.setattr(settings, "face_embed_backend", None)
    monkeypatch.setattr(settings, "include_asd", True)
    episode_id = await _chain_episode(patched_uow)
    service = JobService(patched_uow)
    queue = FakeJobQueue()
    root = await service.create_analysis_chain(queue, episode_id)
    detect = await _succeed_stage(
        service, patched_uow, await _stage_by_kind(patched_uow, root.id, "detect_faces")
    )
    root = await service.advance_chain(queue, root=root, finished=detect)
    diarize = await _stage_by_kind(patched_uow, root.id, "diarize_episode")
    await _fail_stage(service, diarize, "RuntimeError: boom")
    root = await service.advance_chain(
        queue, root=root, finished=diarize, failed=True, error="RuntimeError: boom"
    )
    assert root.status == "failed"
    assert root.progress == pytest.approx(0.25)
    detect_snapshot = (detect.id, detect.status, detect.progress, detect.finished_at)
    diarize_id = diarize.id
    queue.enqueued.clear()

    resumed = await service.resume_analysis_chain(queue, root.id)

    assert resumed.id == root.id
    assert resumed.status == "running"
    assert resumed.progress == pytest.approx(0.25)
    assert resumed.finished_at is None
    stages = resumed.params["chain_stages"]
    label = stages.index("diarize_episode") + 1
    assert f"stage {label}/{len(stages)} diarize_episode resumed" in resumed.message
    assert "manual repair" in resumed.message
    diarize_after = await _stage_by_kind(patched_uow, root.id, "diarize_episode")
    assert diarize_after.id == diarize_id
    assert diarize_after.status == "queued"
    assert diarize_after.message == ""
    assert diarize_after.started_at is None
    assert diarize_after.finished_at is None
    assert diarize_after.enqueued_at is not None
    assert [e["kind"] for e in queue.enqueued] == ["diarize_episode"]
    assert queue.enqueued[0]["job_id"] == diarize_id
    detect_after = await _stage_by_kind(patched_uow, root.id, "detect_faces")
    assert (
        detect_after.id,
        detect_after.status,
        detect_after.progress,
        detect_after.finished_at,
    ) == detect_snapshot
    from app.repositories.job import JobRepository

    rows = await patched_uow.repo(JobRepository).by_chain(root.id)
    assert [r.kind for r in rows] == ["detect_faces", "diarize_episode"]
    # The chain continues from the resumed stage; progress stays monotonic.
    await _succeed_stage(service, patched_uow, diarize_after)
    root = await service.advance_chain(queue, root=resumed, finished=diarize_after)
    assert root.progress == pytest.approx(0.62)
    assert queue.enqueued[-1]["kind"] == "embed_voices"


async def test_create_chain_resumes_failed_root_in_place(
    patched_uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R4 single entry: re-POST (create_analysis_chain) on a failed root
    resumes THAT root - no new root, no re-run of completed stages."""
    from app.repositories.job import JobRepository

    monkeypatch.setattr(settings, "face_embed_backend", None)
    monkeypatch.setattr(settings, "include_asd", True)
    episode_id = await _chain_episode(patched_uow)
    service = JobService(patched_uow)
    queue = FakeJobQueue()
    root = await service.create_analysis_chain(queue, episode_id)
    detect = await _succeed_stage(
        service, patched_uow, await _stage_by_kind(patched_uow, root.id, "detect_faces")
    )
    root = await service.advance_chain(queue, root=root, finished=detect)
    diarize = await _stage_by_kind(patched_uow, root.id, "diarize_episode")
    await _fail_stage(service, diarize, "RuntimeError: boom")
    root = await service.advance_chain(
        queue, root=root, finished=diarize, failed=True, error="RuntimeError: boom"
    )
    assert root.status == "failed"
    diarize_id = diarize.id

    again_queue = FakeJobQueue()
    again = await service.create_analysis_chain(again_queue, episode_id)

    assert again.id == root.id
    assert again.status == "running"
    assert again.progress == pytest.approx(0.25)
    assert [e["kind"] for e in again_queue.enqueued] == ["diarize_episode"]
    assert again_queue.enqueued[0]["job_id"] == diarize_id
    roots = await patched_uow.repo(JobRepository).filtered(
        episode_id=episode_id, kind="analyze_episode"
    )
    assert len(roots) == 1
    detect_after = await _stage_by_kind(patched_uow, root.id, "detect_faces")
    assert detect_after.id == detect.id
    assert detect_after.status == "succeeded"


async def test_create_chain_after_success_creates_new_root(
    patched_uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Succeeded root + rerun keeps today's behavior: a NEW chain root."""
    from app.repositories.job import JobRepository

    monkeypatch.setattr(settings, "face_embed_backend", None)
    monkeypatch.setattr(settings, "include_asd", False)
    episode_id = await _chain_episode(patched_uow)
    service = JobService(patched_uow)
    queue = FakeJobQueue()
    root = await service.create_analysis_chain(queue, episode_id)
    root = await _walk_chain(service, patched_uow, queue, root)
    assert root.status == "succeeded"

    again_queue = FakeJobQueue()
    again = await service.create_analysis_chain(again_queue, episode_id)

    assert again.id != root.id
    assert again.status == "running"
    assert again.params["chain_stages"] == root.params["chain_stages"]
    assert [e["kind"] for e in again_queue.enqueued] == ["detect_faces"]
    await patched_uow.session.refresh(root)
    assert root.status == "succeeded"
    assert root.progress == pytest.approx(1.0)
    rows = await patched_uow.repo(JobRepository).by_chain(root.id)
    assert [r.kind for r in rows] == root.params["chain_stages"]


async def test_resume_succeeded_root_refused(
    patched_uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "face_embed_backend", None)
    monkeypatch.setattr(settings, "include_asd", False)
    episode_id = await _chain_episode(patched_uow)
    service = JobService(patched_uow)
    queue = FakeJobQueue()
    root = await service.create_analysis_chain(queue, episode_id)
    root = await _walk_chain(service, patched_uow, queue, root)
    assert root.status == "succeeded"

    resume_queue = FakeJobQueue()
    with pytest.raises(ConflictError):
        await service.resume_analysis_chain(resume_queue, root.id)

    assert resume_queue.enqueued == []
    await patched_uow.session.refresh(root)
    assert root.status == "succeeded"


async def test_resume_cancelled_root_refused(
    patched_uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cancelled root is terminal under a resume attempt: refused, and
    neither root nor child row moves."""
    monkeypatch.setattr(settings, "face_embed_backend", None)
    episode_id = await _chain_episode(patched_uow)
    service = JobService(patched_uow)
    queue = FakeJobQueue()
    root = await service.create_analysis_chain(queue, episode_id)
    child = await _stage_by_kind(patched_uow, root.id, "detect_faces")
    await service.cancel(root.id, queue)
    enqueued_before = list(queue.enqueued)

    with pytest.raises(ConflictError):
        await service.resume_analysis_chain(queue, root.id)

    await patched_uow.session.refresh(root)
    await patched_uow.session.refresh(child)
    assert root.status == "cancelled"
    assert child.status == "cancelled"
    assert queue.enqueued == enqueued_before


async def test_resume_active_root_refused(
    patched_uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "face_embed_backend", None)
    episode_id = await _chain_episode(patched_uow)
    service = JobService(patched_uow)
    root = await service.create_analysis_chain(FakeJobQueue(), episode_id)

    with pytest.raises(ConflictError):
        await service.resume_analysis_chain(FakeJobQueue(), root.id)

    await patched_uow.session.refresh(root)
    assert root.status == "running"


async def test_resume_failed_at_detect_asd_others_resumes_others_only(
    patched_uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Failure at the fatal ASD tail resumes ONLY detect_asd_others; the
    published program stage row stays succeeded and untouched."""
    monkeypatch.setattr(settings, "face_embed_backend", None)
    monkeypatch.setattr(settings, "include_asd", True)
    episode_id = await _chain_episode(patched_uow)
    service = JobService(patched_uow)
    queue = FakeJobQueue()
    root = await service.create_analysis_chain(queue, episode_id)
    for kind in ("detect_faces", "diarize_episode", "embed_voices", "detect_asd_program"):
        stage = await _succeed_stage(
            service, patched_uow, await _stage_by_kind(patched_uow, root.id, kind)
        )
        root = await service.advance_chain(queue, root=root, finished=stage)
    program = await _stage_by_kind(patched_uow, root.id, "detect_asd_program")
    program_snapshot = (program.id, program.status, program.finished_at)
    others = await _stage_by_kind(patched_uow, root.id, "detect_asd_others")
    await _fail_stage(service, others, "RuntimeError: merge exploded")
    root = await service.advance_chain(
        queue, root=root, finished=others, failed=True, error="merge exploded"
    )
    assert root.status == "failed"
    others_id = others.id
    queue.enqueued.clear()

    resumed = await service.resume_analysis_chain(queue, root.id)

    assert resumed.id == root.id
    assert resumed.status == "running"
    stages = resumed.params["chain_stages"]
    label = stages.index("detect_asd_others") + 1
    assert f"stage {label}/{len(stages)} detect_asd_others resumed" in resumed.message
    assert [e["kind"] for e in queue.enqueued] == ["detect_asd_others"]
    assert queue.enqueued[0]["job_id"] == others_id
    program_after = await _stage_by_kind(patched_uow, root.id, "detect_asd_program")
    assert (
        program_after.id,
        program_after.status,
        program_after.finished_at,
    ) == program_snapshot


async def test_resume_failed_first_stage(
    patched_uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Failure at stage 1 resumes stage 1 only, at zero progress."""
    monkeypatch.setattr(settings, "face_embed_backend", None)
    episode_id = await _chain_episode(patched_uow)
    service = JobService(patched_uow)
    queue = FakeJobQueue()
    root = await service.create_analysis_chain(queue, episode_id)
    stage = await _stage_by_kind(patched_uow, root.id, "detect_faces")
    await _fail_stage(service, stage, "RuntimeError: boom")
    root = await service.advance_chain(
        queue, root=root, finished=stage, failed=True, error="RuntimeError: boom"
    )
    assert root.status == "failed"
    assert root.progress == pytest.approx(0.0)
    queue.enqueued.clear()

    resumed = await service.resume_analysis_chain(queue, root.id)

    assert resumed.id == root.id
    assert resumed.status == "running"
    assert resumed.progress == pytest.approx(0.0)
    stages = resumed.params["chain_stages"]
    assert f"stage 1/{len(stages)} detect_faces resumed" in resumed.message
    assert [e["kind"] for e in queue.enqueued] == ["detect_faces"]
    assert queue.enqueued[0]["job_id"] == stage.id


async def test_resume_skips_failed_best_effort_stage_and_preserves_it(
    patched_uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Resume walks past a failed best-effort stage: embed_faces stays
    failed (recorded, chain continued past it) while only the later fatal
    diarize stage is reset and re-enqueued."""

    _identity_on(monkeypatch, tmp_path)
    monkeypatch.setattr(settings, "include_asd", False)
    episode_id = await _chain_episode(patched_uow)
    service = JobService(patched_uow)
    queue = FakeJobQueue()
    root = await service.create_analysis_chain(queue, episode_id)
    detect = await _succeed_stage(
        service, patched_uow, await _stage_by_kind(patched_uow, root.id, "detect_faces")
    )
    root = await service.advance_chain(queue, root=root, finished=detect)
    embed = await _stage_by_kind(patched_uow, root.id, "embed_faces")
    await _fail_stage(service, embed, "RuntimeError: embed boom")
    root = await service.advance_chain(
        queue, root=root, finished=embed, failed=True, error="RuntimeError: embed boom"
    )
    assert root.status == "running"
    assert "embed_faces failed: RuntimeError: embed boom (continuing)" in root.message
    diarize = await _stage_by_kind(patched_uow, root.id, "diarize_episode")
    await _fail_stage(service, diarize, "RuntimeError: boom")
    root = await service.advance_chain(
        queue, root=root, finished=diarize, failed=True, error="RuntimeError: boom"
    )
    assert root.status == "failed"
    embed_snapshot = (embed.id, embed.status, embed.message)
    detect_snapshot = (detect.id, detect.status)
    diarize_id = diarize.id
    queue.enqueued.clear()

    resumed = await service.resume_analysis_chain(queue, root.id)

    assert resumed.id == root.id
    assert resumed.status == "running"
    assert resumed.progress == pytest.approx(0.40)
    assert "diarize_episode resumed" in resumed.message
    assert "embed_faces failed: RuntimeError: embed boom (continuing)" in resumed.message
    assert [e["kind"] for e in queue.enqueued] == ["diarize_episode"]
    assert queue.enqueued[0]["job_id"] == diarize_id
    embed_after = await _stage_by_kind(patched_uow, root.id, "embed_faces")
    assert (embed_after.id, embed_after.status, embed_after.message) == embed_snapshot
    assert embed_after.status == "failed"
    detect_after = await _stage_by_kind(patched_uow, root.id, "detect_faces")
    assert (detect_after.id, detect_after.status) == detect_snapshot


async def test_resume_non_chain_root_refused(patched_uow: UnitOfWork) -> None:
    """A plain (non-chain) job id is refused outright: nothing enqueues
    and the row is untouched."""

    service = JobService(patched_uow)
    job = await service.create("gc_resources")

    queue = FakeJobQueue()
    with pytest.raises(ConflictError):
        await service.resume_analysis_chain(queue, job.id)

    assert queue.enqueued == []
    await patched_uow.session.refresh(job)
    assert job.status == "queued"


async def test_create_analysis_chain_concurrent_creators_converge(
    engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix round 1 (#1): two racing creators get ONE root (episode-row lock).

    Creator A is paused inside its creation transaction (episode row locked,
    root + stage-1 not yet committed); creator B must block on the lock, then
    re-read and return A's root. Two real connections (Task 2 race pattern);
    committed fixture rows are deleted afterwards.
    """

    from sqlalchemy import delete
    from sqlalchemy.ext.asyncio import async_sessionmaker

    from app.core.ids import new_uuid7
    from app.models.job import Job as JobRow
    from app.models.source import Source
    from app.repositories.job import JobRepository

    monkeypatch.setattr(settings, "face_embed_backend", None)
    maker = async_sessionmaker(engine, expire_on_commit=False)
    entered = asyncio.Event()
    release = asyncio.Event()
    from app.services.jobs_chain import JobsChain

    original_stage_row = JobsChain._stage_row_for

    async def pausing_stage_row(self: JobsChain, root: Job, kind: str) -> Job:
        entered.set()
        await release.wait()
        return await original_stage_row(self, root, kind)

    monkeypatch.setattr(JobsChain, "_stage_row_for", pausing_stage_row)
    queue_a, queue_b = FakeJobQueue(), FakeJobQueue()
    episode_id: UUID | None = None
    show_id: UUID | None = None
    try:
        async with maker() as setup:
            show = Show(name=f"Chain race {new_uuid7().hex[:8]}")
            setup.add(show)
            await setup.flush()
            episode = Episode(show_id=show.id, title="Chain race")
            setup.add(episode)
            await setup.flush()
            setup.add(Source(episode_id=episode.id, kind="angle", key="cam0", path="cam0.mp4"))
            await setup.commit()
            show_id, episode_id = show.id, episode.id

        async def create(queue: FakeJobQueue) -> Job:
            async with maker() as session:
                return await JobService(UnitOfWork(session)).create_analysis_chain(
                    queue,
                    episode_id,  # type: ignore[arg-type]
                )

        task_a = asyncio.create_task(create(queue_a))
        await asyncio.wait_for(entered.wait(), timeout=10)
        task_b = asyncio.create_task(create(queue_b))
        done, _pending = await asyncio.wait({task_b}, timeout=0.5)
        assert not done, "creator B must block on the episode lock while A creates"
        release.set()
        root_a, root_b = await asyncio.gather(task_a, task_b)

        assert root_a.id == root_b.id
        async with maker() as verify:
            jobs = UnitOfWork(verify).repo(JobRepository)
            rows = await jobs.by_chain(root_a.id)
            assert [r.kind for r in rows] == ["detect_faces"]
            roots = [
                j
                for j in await jobs.active_for_episode(episode_id)  # type: ignore[arg-type]
                if j.kind == "analyze_episode"
            ]
            assert len(roots) == 1
            stage_id = rows[0].id
        enqueued = queue_a.enqueued + queue_b.enqueued
        assert enqueued
        assert {e["kind"] for e in enqueued} == {"detect_faces"}
        assert {e["job_id"] for e in enqueued} == {stage_id}
    finally:
        release.set()
        if episode_id is not None:
            async with maker() as cleanup:
                await cleanup.execute(delete(JobRow).where(JobRow.episode_id == episode_id))
                await cleanup.execute(delete(Source).where(Source.episode_id == episode_id))
                await cleanup.execute(delete(Episode).where(Episode.id == episode_id))
                await cleanup.execute(delete(Show).where(Show.id == show_id))
                await cleanup.commit()
