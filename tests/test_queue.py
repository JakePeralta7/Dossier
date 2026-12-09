"""Queue infrastructure: registry, wrapper transitions, idempotency and locks."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

import pytest
from pydantic import ValidationError

from app.checks import validate_tasks
from app.config import Settings, settings
from app.core.exceptions import ConflictError
from app.core.registry import UnknownRegistration
from app.models.job import Job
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


async def test_wrapper_retry_leaves_row_running_then_succeeds(
    patched_uow: UnitOfWork,
) -> None:
    """Attempt 1 of 2 must not mark the row failed while arq will retry it."""

    service = JobService(patched_uow)
    job = await service.create("noop")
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
    job = await service.create("noop")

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
    job = await service.create("noop")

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
    job = await service.create("noop")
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

    async def enqueue(
        self,
        *,
        kind: str,
        queue: str,
        job_id: UUID,
        params: dict[str, Any] | None = None,
    ) -> bool:
        self.enqueued.append(job_id)
        if self.enqueue_result:
            self.statuses[job_id] = "queued"
        return self.enqueue_result

    async def status(self, *, job_id: UUID, queue: str) -> str:
        return self.statuses.get(job_id, self.default_status)


async def test_enqueue_stamps_enqueued_at(patched_uow: UnitOfWork) -> None:
    service = JobService(patched_uow)
    job = await service.create("noop")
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
    job = await service.create("noop")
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
    job = await service.create("noop")
    queue = FakeArqQueue(enqueue_result=False, status="not_found")

    with pytest.raises(ConflictError, match="no longer holds it"):
        await service.enqueue(job, queue)  # type: ignore[arg-type]


async def test_enqueue_skips_rows_that_are_not_queued(
    patched_uow: UnitOfWork,
) -> None:
    service = JobService(patched_uow)
    job = await service.create("noop")
    await service.mark_running(job.id)
    await patched_uow.session.refresh(job)
    queue = FakeArqQueue()

    result = await service.enqueue(job, queue)  # type: ignore[arg-type]

    assert result.status == "running"
    assert queue.enqueued == []


async def test_reconciler_reenqueues_stale_queued_once(
    patched_uow: UnitOfWork,
) -> None:
    service = JobService(patched_uow)
    job = await service.create("noop")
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
    job = await service.create("noop")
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
    job = await service.create("noop")
    assert await service.mark_running(job.id)
    queue = FakeArqQueue(status="not_found")

    counts = await service.reconcile_jobs(queue)  # type: ignore[arg-type]

    assert counts["running_failed"] == 1
    await patched_uow.session.refresh(job)
    assert job.status == "failed"
    assert job.message.startswith("reconciler:")

    again = await service.reconcile_jobs(queue)  # type: ignore[arg-type]
    assert again["running_failed"] == 0


async def test_reconciler_fails_kind_with_unreconstructible_params(
    patched_uow: UnitOfWork,
) -> None:
    """The row stores no task params: never enqueue a job the worker must reject."""

    service = JobService(patched_uow)
    job = await service.create("probe_source", params={"path": "a.mp4"})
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
    assert "probe_source" in job.message
    assert "path" in job.message

    again = await service.reconcile_jobs(queue)  # type: ignore[arg-type]
    assert again["queued_seen"] == 0
    assert again["queued_failed"] == 0


async def test_reconciler_fails_queued_when_reenqueue_cannot(
    patched_uow: UnitOfWork,
) -> None:
    service = JobService(patched_uow)
    job = await service.create("noop")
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
