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
from sqlalchemy.dialects.postgresql import JSONB

from app.checks import validate_tasks
from app.config import Settings, settings
from app.core.exceptions import ConflictError, InvalidOperationError
from app.core.registry import UnknownRegistration
from app.models.episode import Episode
from app.models.job import Job
from app.models.show import Show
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


def test_job_params_column_matches_the_migration() -> None:
    """The ORM column carries the migration's type, nullability and default."""

    column = Job.__table__.c.params
    assert isinstance(column.type, JSONB)
    assert column.nullable is False
    assert column.server_default is not None
    assert "'{}'::jsonb" in str(column.server_default.arg)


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


def test_filmcraft_build_uses_the_edit_queue() -> None:
    spec = TASK_REGISTRY.get("filmcraft_build")

    assert spec.queue == "edit"
    assert spec.timeout_s == 15 * 60
    assert spec.max_tries == 1


def test_transcribe_uses_the_cpu_queue() -> None:
    spec = TASK_REGISTRY.get("transcribe")

    assert spec.queue == "cpu"
    # Model loading is expensive: one try, driven by the operator.
    assert spec.max_tries == 1
    assert spec.timeout_s == 6 * 3600


async def test_transcribe_task_forwards_the_episode_and_reports_counts(
    monkeypatch: pytest.MonkeyPatch, patched_uow: UnitOfWork
) -> None:
    from app.queue import tasks as task_module
    from app.services.transcribe import TranscribeOutcome

    episode_id = UUID("01a251e0-0000-7000-8000-000000000031")
    seen: dict[str, object] = {}

    class FakeService:
        def __init__(self, uow: UnitOfWork) -> None:
            seen["uow"] = uow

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

    assert seen["uow"] is patched_uow
    assert seen["episode"] == episode_id
    # Counts only: no paths and no transcript text in the job result.
    assert result == {
        "language": "he",
        "segments": 3,
        "srt_cues": 2,
        "backend": "faster-whisper",
    }


@pytest.mark.parametrize(
    ("kind", "timeout_s"),
    [
        ("filmcraft_render", 10 * 60),
        ("filmcraft_export", 4 * 3600),
        ("filmcraft_proxy", 60 * 60),
    ],
)
def test_filmcraft_media_tasks_use_the_edit_queue(
    kind: str, timeout_s: int
) -> None:
    spec = TASK_REGISTRY.get(kind)

    assert spec.queue == "edit"
    assert spec.timeout_s == timeout_s
    assert spec.max_tries == 1


async def test_filmcraft_media_task_params_are_persisted(
    patched_uow: UnitOfWork,
) -> None:
    """revision/name/source_ids survive on the row for a retry or re-enqueue."""

    service = JobService(patched_uow)
    show = await patched_uow.repository(Show).add(ShowFactory.build())
    episode = await patched_uow.repository(Episode).add(
        EpisodeFactory.build(show_id=show.id)
    )
    await patched_uow.commit()
    episode_id = episode.id
    source_id = UUID("01a251e0-0000-7000-8000-000000000021")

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
    proxy = await service.create(
        "filmcraft_proxy",
        episode_id=episode_id,
        params={"source_ids": [str(source_id)]},
    )

    assert render.params == {"revision": 3, "seconds": [0.5, 1.5], "name": "check"}
    assert export.params == {"revision": 3, "name": "deliverable.mp4"}
    assert proxy.params == {"source_ids": [str(source_id)]}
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
            seen["uow"] = uow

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

    assert seen["uow"] is patched_uow
    assert seen["episode"] == episode_id
    assert seen["revision"] == 4
    assert seen["name"] == "deliverable.mp4"
    assert seen["job_id"] == job_id
    assert result["name"] == "deliverable.mp4"
    assert result["video_codec"] == "h264"


async def test_filmcraft_proxy_task_forwards_source_ids(
    monkeypatch: pytest.MonkeyPatch, patched_uow: UnitOfWork
) -> None:
    from app.queue import tasks as task_module
    from app.services.edit_exports import ProxyItem, ProxyOutcome

    episode_id = UUID("01a251e0-0000-7000-8000-000000000024")
    source_id = UUID("01a251e0-0000-7000-8000-000000000025")
    seen: dict[str, object] = {}

    class FakeService:
        def __init__(self, uow: UnitOfWork) -> None:
            seen["uow"] = uow

        async def proxy(self, episode, *, source_ids=None, job_id=None, progress=None):  # noqa: ANN001, ANN201
            seen["episode"] = episode
            seen["source_ids"] = source_ids
            return ProxyOutcome(items=(ProxyItem(source_id=source_id, reused=False),))

    monkeypatch.setattr(task_module, "EditExportService", FakeService)

    result = await task_module.filmcraft_proxy(
        {}, episode_id=str(episode_id), source_ids=[str(source_id)]
    )

    assert seen["uow"] is patched_uow
    assert seen["episode"] == episode_id
    assert seen["source_ids"] == [source_id]
    assert result == {
        "episode_id": str(episode_id),
        "source_ids": [str(source_id)],
        "generated": 1,
        "reused": 0,
    }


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
            seen["uow"] = uow

        async def build(self, episode, *, job_id=None, progress=None):  # noqa: ANN001, ANN201
            seen["episode"] = episode
            seen["job_id"] = job_id
            if progress is not None:
                await progress(1.0, "done")
            return BuildOutcome(
                revision=4, sha256="ab" * 32, cut_count=7, skipped_count=2
            )

    monkeypatch.setattr(task_module, "EditBuildService", FakeService)

    result = await task_module.filmcraft_build(
        {"job_id": str(job_id)}, episode_id=str(episode_id)
    )

    assert seen["uow"] is patched_uow
    assert seen["episode"] == episode_id
    assert seen["job_id"] == job_id
    assert result == {
        "revision": 4,
        "sha256": "ab" * 32,
        "cut_count": 7,
        "skipped_count": 2,
    }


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
    assert calls == []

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
    assert calls == [
        ("init", Path("/opt/filmcraft-cli")),
        ("ensure_version", "9.9.9"),
    ]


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

    monkeypatch.setattr(worker, "run_checks", lambda: 0)
    monkeypatch.setattr(worker, "freeze_registries", lambda: None)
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
    assert (await service.detail(job.id)).params == {"episode_id": "01a251e0-0000-7000-8000-0000000000aa"}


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


async def test_rerun_rewrites_params_and_hash(patched_uow: UnitOfWork) -> None:
    """A retried row must end with the current params and a matching digest."""

    service = JobService(patched_uow)
    params = {"episode_id": "01a251e0-0000-7000-8000-0000000000aa"}
    job = await service.create("detect_faces", params=params)
    assert await service.mark_running(job.id)
    assert await service.mark_failed(job.id, "boom")
    await patched_uow.session.refresh(job)
    # A row written before params were persisted carries '{}' while its digest
    # already covers the real params.
    job.params = {}
    await patched_uow.session.flush()

    reused = await service.create("detect_faces", params=params)

    assert reused.id == job.id
    assert reused.status == "queued"
    assert reused.params == params
    assert reused.input_hash == input_hash(None, "detect_faces", params)


async def test_reused_row_heals_stored_params(patched_uow: UnitOfWork) -> None:
    """Even an idempotent hit repairs a legacy row's empty params."""

    service = JobService(patched_uow)
    params = {"episode_id": "01a251e0-0000-7000-8000-0000000000aa"}
    job = await service.create("detect_faces", params=params)
    job.params = {}
    await patched_uow.session.flush()

    reused = await service.create("detect_faces", params=params)

    assert reused.id == job.id
    assert reused.status == "queued"
    assert reused.params == params


async def test_cancelled_and_succeeded_reruns_rewrite_params(
    patched_uow: UnitOfWork,
) -> None:
    service = JobService(patched_uow)
    params = {"episode_id": "01a251e0-0000-7000-8000-0000000000aa"}
    cancelled = await service.create("detect_faces", params=params)
    await service.cancel(cancelled.id)
    cancelled.params = {}
    await patched_uow.session.flush()

    rerun = await service.create("detect_faces", params=params)
    assert rerun.id == cancelled.id
    assert rerun.status == "queued"
    assert rerun.params == params

    assert await service.mark_running(rerun.id)
    assert await service.mark_succeeded(rerun.id)
    await patched_uow.session.refresh(rerun)
    rerun.params = {}
    await patched_uow.session.flush()

    snapshot = await service.create("detect_faces", params=params)
    assert snapshot.status == "succeeded"  # succeeded is final without opt-in
    assert snapshot.params == params  # ... but the params are still healed

    forced = await service.create(
        "detect_faces", params=params, rerun_succeeded=True
    )
    assert forced.id == cancelled.id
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
        ("filmcraft_proxy", {"source_ids": "x"}, "source_ids must be"),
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
    assert _validate_task_params("weird", spec, {"ok": 1}, episode_id=None) == {
        "ok": 1
    }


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

    wrapper = wrap_task(
        "failing", TaskSpec(func=failing, queue="cpu", timeout_s=10, max_tries=1)
    )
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

    wrapper = wrap_task(
        "always", TaskSpec(func=always, queue="cpu", timeout_s=10, max_tries=2)
    )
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

    wrapper = wrap_task(
        "flaky", TaskSpec(func=flaky, queue="cpu", timeout_s=10, max_tries=2)
    )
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

    wrapper = wrap_task(
        "always", TaskSpec(func=always, queue="cpu", timeout_s=10, max_tries=2)
    )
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


class FakeArqQueue:
    """The ``JobQueue`` subset the service uses, with scripted arq status."""

    def __init__(
        self, *, enqueue_result: bool = True, status: str = "not_found"
    ) -> None:
        self.enqueue_result = enqueue_result
        self.default_status = status
        self.statuses: dict[UUID, str] = {}
        self.enqueued: list[UUID] = []
        self.params: list[dict[str, Any] | None] = []

    async def enqueue(
        self,
        *,
        kind: str,
        queue: str,
        job_id: UUID,
        params: dict[str, Any] | None = None,
    ) -> bool:
        self.enqueued.append(job_id)
        self.params.append(dict(params) if params is not None else None)
        if self.enqueue_result:
            self.statuses[job_id] = "queued"
        return self.enqueue_result

    async def status(self, *, job_id: UUID, queue: str) -> str:
        return self.statuses.get(job_id, self.default_status)


async def test_enqueue_stamps_enqueued_at(patched_uow: UnitOfWork) -> None:
    service = JobService(patched_uow)
    job = await service.create("gc_resources")
    queue = FakeArqQueue()

    result = await service.enqueue(job, queue)  # type: ignore[arg-type]

    assert result.id == job.id
    assert result.status == "queued"
    assert result.enqueued_at is not None
    assert queue.enqueued == [job.id]


async def test_enqueue_none_with_live_arq_job_returns_row(
    patched_uow: UnitOfWork,
) -> None:
    """``enqueue_job`` returning None is fine when arq still holds the id."""

    service = JobService(patched_uow)
    job = await service.create("gc_resources")
    queue = FakeArqQueue(enqueue_result=False, status="in_progress")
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
    queue = FakeArqQueue(enqueue_result=False, status="not_found")

    with pytest.raises(ConflictError, match="no longer holds it"):
        await service.enqueue(job, queue)  # type: ignore[arg-type]


async def test_enqueue_skips_rows_that_are_not_queued(
    patched_uow: UnitOfWork,
) -> None:
    service = JobService(patched_uow)
    job = await service.create("gc_resources")
    await service.mark_running(job.id)
    await patched_uow.session.refresh(job)
    queue = FakeArqQueue()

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
    # An explicit empty mapping is a caller decision, not a fallback request.
    assert service.enqueue_kwargs(job, {}) == {}
    assert service.enqueue_kwargs(job, {"episode_id": "01a251e0-0000-7000-8000-0000000000bb"}) == {"episode_id": "01a251e0-0000-7000-8000-0000000000bb"}
    # A transient None on an unrefreshed row behaves like the old params or {}.
    job.params = None  # type: ignore[assignment]
    assert service.enqueue_kwargs(job) == {}


async def test_reconciler_reenqueues_stale_queued_once(
    patched_uow: UnitOfWork,
) -> None:
    service = JobService(patched_uow)
    job = await service.create("gc_resources")
    job.enqueued_at = datetime.now(UTC) - timedelta(minutes=10)
    await patched_uow.session.flush()
    queue = FakeArqQueue()

    counts = await service.reconcile_jobs(queue)  # type: ignore[arg-type]

    assert counts["queued_seen"] == 1
    assert counts["reenqueued"] == 1
    await patched_uow.session.refresh(job)
    assert job.enqueued_at is not None
    assert queue.enqueued == [job.id]

    # Second run: the fresh enqueued_at is inside the threshold and the arq
    # job is live, so nothing is enqueued again.
    again = await service.reconcile_jobs(queue)  # type: ignore[arg-type]
    assert again["queued_seen"] == 0
    assert again["reenqueued"] == 0
    assert queue.enqueued == [job.id]


async def test_reconciler_leaves_live_queued_row(patched_uow: UnitOfWork) -> None:
    service = JobService(patched_uow)
    job = await service.create("gc_resources")
    job.enqueued_at = datetime.now(UTC) - timedelta(minutes=10)
    await patched_uow.session.flush()
    queue = FakeArqQueue(status="deferred")

    counts = await service.reconcile_jobs(queue)  # type: ignore[arg-type]

    assert counts["queued_seen"] == 1
    assert counts["reenqueued"] == 0
    assert counts["skipped"] == 1
    assert queue.enqueued == []


async def test_reconciler_fails_stale_running_once(patched_uow: UnitOfWork) -> None:
    service = JobService(patched_uow)
    job = await service.create("gc_resources")
    assert await service.mark_running(job.id)
    queue = FakeArqQueue(status="not_found")

    counts = await service.reconcile_jobs(queue)  # type: ignore[arg-type]

    assert counts["running_failed"] == 1
    await patched_uow.session.refresh(job)
    assert job.status == "failed"
    assert job.message.startswith("reconciler:")

    again = await service.reconcile_jobs(queue)  # type: ignore[arg-type]
    assert again["running_failed"] == 0


async def test_reconciler_reenqueues_detect_faces_from_stored_params(
    patched_uow: UnitOfWork,
) -> None:
    """An episode job is reconstructible from its row alone."""

    service = JobService(patched_uow)
    job = await service.create(
        "detect_faces",
        params={"episode_id": "01a251e0-0000-7000-8000-0000000000aa"},
    )
    job.enqueued_at = datetime.now(UTC) - timedelta(minutes=10)
    await patched_uow.session.flush()
    queue = FakeArqQueue(status="not_found")

    counts = await service.reconcile_jobs(queue)  # type: ignore[arg-type]

    assert counts["queued_seen"] == 1
    assert counts["reenqueued"] == 1
    assert counts["queued_failed"] == 0
    assert queue.enqueued == [job.id]
    assert queue.params == [{"episode_id": "01a251e0-0000-7000-8000-0000000000aa"}]


async def test_reconciler_reenqueues_export_pensieve_from_stored_params(
    patched_uow: UnitOfWork,
) -> None:
    """A show job keeps show_id and the model ids the route supplied."""

    service = JobService(patched_uow)
    show_id = UUID("01a251e0-0000-7000-8000-000000000002")
    voice_id = UUID("01a251e0-0000-7000-8000-000000000003")
    params = {
        "show_id": str(show_id),
        "voice_model_id": str(voice_id),
        "asd_model_id": None,
        "include_weights": False,
    }
    job = await service.create("export_pensieve", params=params)
    job.enqueued_at = datetime.now(UTC) - timedelta(minutes=10)
    await patched_uow.session.flush()
    queue = FakeArqQueue(status="not_found")

    counts = await service.reconcile_jobs(queue)  # type: ignore[arg-type]

    assert counts["reenqueued"] == 1
    assert queue.enqueued == [job.id]
    assert queue.params == [params]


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
    queue = FakeArqQueue(status="not_found")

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
    queue = FakeArqQueue(enqueue_result=False, status="not_found")

    counts = await service.reconcile_jobs(queue)  # type: ignore[arg-type]

    assert counts["queued_failed"] == 1
    await patched_uow.session.refresh(job)
    assert job.status == "failed"
    assert "reconciler:" in job.message
    assert "no longer holds it" in job.message

    again = await service.reconcile_jobs(queue)  # type: ignore[arg-type]
    assert again["queued_seen"] == 0


@pytest.mark.parametrize(
    ("kind", "timeout_s"),
    [("gc_resources", 30 * 60), ("gc_exports", 15 * 60)],
)
def test_gc_tasks_use_the_cpu_queue(kind: str, timeout_s: int) -> None:
    spec = TASK_REGISTRY.get(kind)

    assert spec.queue == "cpu"
    assert spec.timeout_s == timeout_s
    assert spec.max_tries == 1


async def test_gc_resources_task_forwards_and_reports_counts(
    monkeypatch: pytest.MonkeyPatch, patched_uow: UnitOfWork
) -> None:
    from app.queue import tasks as task_module
    from app.services.gc import ResourceGcResult

    seen: dict[str, object] = {}

    class FakeService:
        def __init__(self, uow: UnitOfWork) -> None:
            seen["uow"] = uow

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

    assert seen["uow"] is patched_uow
    assert result == {
        "seen": 3,
        "referenced": 1,
        "deleted": 1,
        "bytes_freed": 5,
        "dirs_pruned": 1,
    }


async def test_gc_exports_task_forwards_and_reports_counts(
    monkeypatch: pytest.MonkeyPatch, patched_uow: UnitOfWork
) -> None:
    from app.queue import tasks as task_module
    from app.services.gc import ExportGcResult

    seen: dict[str, object] = {}

    class FakeService:
        def __init__(self, uow: UnitOfWork) -> None:
            seen["uow"] = uow

        async def sweep(self, *, progress=None):  # noqa: ANN001, ANN201
            if progress is not None:
                await progress(1.0, "done")
            return ExportGcResult(seen=2, deleted=2, bytes_freed=9, dirs_pruned=1)

    monkeypatch.setattr(task_module, "ExportGcService", FakeService)

    result = await task_module.gc_exports({})

    assert seen["uow"] is patched_uow
    assert result == {
        "seen": 2,
        "deleted": 2,
        "bytes_freed": 9,
        "dirs_pruned": 1,
    }


@pytest.mark.parametrize("kind", ["gc_resources", "gc_exports"])
async def test_maintenance_gc_reruns_after_success(
    patched_uow: UnitOfWork, kind: str
) -> None:
    """A maintenance sweep is an action: a second request runs it again."""

    assert kind in RERUN_SUCCEEDED_KINDS
    service = JobService(patched_uow)
    job = await service.create(kind)
    assert await service.mark_running(job.id)
    assert await service.mark_succeeded(job.id)

    cached = await service.create(kind)
    assert cached.status == "succeeded"

    again = await service.create(kind, rerun_succeeded=True)
    assert again.id == job.id
    assert again.status == "queued"
    assert again.progress == 0.0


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

    async def eval(
        self, script: str, numkeys: int, *keys_and_args: str | int
    ) -> int:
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
