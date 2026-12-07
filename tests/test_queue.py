"""Queue infrastructure: registry, wrapper transitions, idempotency and locks."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from uuid import UUID

import pytest

from app.checks import validate_tasks
from app.config import settings
from app.core.exceptions import ConflictError
from app.core.registry import UnknownRegistration
from app.models.job import Job
from app.queue.locks import GpuBusyError, GpuLock, LockClient, gpu_lock
from app.queue.registry import TASK_REGISTRY, TaskSpec
from app.queue.settings import WorkerSettings, worker_functions, wrap_task
from app.repositories.unit_of_work import UnitOfWork
from app.services.jobs import JobService, input_hash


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
    assert {"noop", "probe_source", "ingest_episode"} <= {
        kind for kind, _ in TASK_REGISTRY.items()
    }
    assert WorkerSettings.queue_name == settings.queue_name
    assert validate_tasks() == []


def test_input_hash_is_stable_and_order_independent() -> None:
    first = input_hash(None, "probe_source", {"path": "a.mp4", "x": 1})
    second = input_hash(None, "probe_source", {"x": 1, "path": "a.mp4"})
    assert first == second
    assert first != input_hash(None, "probe_source", {"path": "b.mp4"})
    assert first != input_hash(None, "noop", {"path": "a.mp4", "x": 1})
    episode = UUID("01a251e0-0000-7000-8000-000000000001")
    assert input_hash(episode, "noop", {}) != input_hash(None, "noop", {})


async def test_idempotent_create_returns_one_row(patched_uow: UnitOfWork) -> None:
    service = JobService(patched_uow)
    first = await service.create("noop")
    second = await service.create("noop")

    assert first.id == second.id
    assert await patched_uow.repository(Job).count() == 1


async def test_failed_job_is_reset_and_reused(patched_uow: UnitOfWork) -> None:
    service = JobService(patched_uow)
    job = await service.create("noop")
    assert await service.mark_running(job.id)
    assert await service.mark_failed(job.id, "boom")

    reused = await service.create("noop")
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
    job = await service.create("noop")
    assert await service.mark_running(job.id)
    assert await service.mark_succeeded(job.id)

    cached = await service.create("noop")
    assert cached.id == job.id
    assert cached.status == "succeeded"

    rerun = await service.create("noop", rerun_succeeded=True)
    assert rerun.id == job.id
    assert rerun.status == "queued"
    assert rerun.progress == 0.0
    assert await patched_uow.repository(Job).count() == 1


async def test_params_are_part_of_the_input_key(patched_uow: UnitOfWork) -> None:
    service = JobService(patched_uow)
    first = await service.create("probe_source", params={"path": "a.mp4"})
    second = await service.create("probe_source", params={"path": "b.mp4"})

    assert first.id != second.id
    assert await patched_uow.repository(Job).count() == 2


async def test_unknown_kind_is_rejected(patched_uow: UnitOfWork) -> None:
    with pytest.raises(UnknownRegistration):
        await JobService(patched_uow).create("not-a-task")


async def test_cancel_only_active_jobs(patched_uow: UnitOfWork) -> None:
    service = JobService(patched_uow)
    job = await service.create("noop")

    cancelled = await service.cancel(job.id)
    assert cancelled.status == "cancelled"
    assert cancelled.finished_at is not None

    with pytest.raises(ConflictError):
        await service.cancel(job.id)


async def test_progress_only_updates_running_jobs(patched_uow: UnitOfWork) -> None:
    service = JobService(patched_uow)
    job = await service.create("noop")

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
    job = await service.create("noop")

    wrapper = wrap_task("noop", TASK_REGISTRY.get("noop"))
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
    job = await service.create("noop")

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


async def test_wrapper_marks_cancelled_and_reraises(patched_uow: UnitOfWork) -> None:
    service = JobService(patched_uow)
    job = await service.create("noop")

    async def cancelled(_ctx: dict[str, Any]) -> None:
        raise asyncio.CancelledError

    wrapper = wrap_task(
        "cancelled", TaskSpec(func=cancelled, queue="cpu", timeout_s=10, max_tries=1)
    )
    with pytest.raises(asyncio.CancelledError):
        await wrapper({"job_id": str(job.id)})

    await patched_uow.session.refresh(job)
    assert job.status == "cancelled"


class FakeLockClient:
    """Dictionary-backed Valkey with the lock subset's semantics."""

    def __init__(self) -> None:
        self.values: dict[str, bytes] = {}

    async def set(
        self, name: str, value: str, *, nx: bool = False, px: int | None = None
    ) -> bool | None:
        if nx and name in self.values:
            return None
        self.values[name] = value.encode()
        return True

    async def get(self, name: str) -> bytes | None:
        return self.values.get(name)

    async def pexpire(self, name: str, time: int) -> bool:
        return name in self.values

    async def delete(self, *names: str) -> int:
        removed = 0
        for name in names:
            if self.values.pop(name, None) is not None:
                removed += 1
        return removed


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
