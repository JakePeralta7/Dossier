"""Job API and WebSocket transport tests."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any
from uuid import UUID

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

from app.api import websocket as websocket_api
from app.api.deps import get_job_queue, get_uow
from app.api.websocket import get_job_feed
from app.core.ids import new_uuid7
from app.main import app
from app.models.episode import Episode
from app.models.job import Job
from app.queue.registry import TASK_REGISTRY, TaskSpec
from app.repositories.unit_of_work import UnitOfWork
from app.services.jobs import JobService
from app.services.shows import ShowService


class FakeJobQueue:
    def __init__(self) -> None:
        self.enqueued: list[dict[str, Any]] = []
        self.aborted: list[dict[str, Any]] = []
        self.enqueue_result = True
        self.status_value = "queued"

    async def enqueue(
        self,
        *,
        kind: str,
        queue: str,
        job_id: UUID,
        params: dict[str, Any] | None = None,
    ) -> bool:
        self.enqueued.append(
            {"kind": kind, "queue": queue, "job_id": job_id, "params": params}
        )
        return self.enqueue_result

    async def status(self, *, job_id: UUID, queue: str) -> str:
        return self.status_value

    async def abort(self, *, job_id: UUID, queue: str) -> bool:
        self.aborted.append({"job_id": job_id, "queue": queue})
        return True


@pytest.fixture
def queue() -> FakeJobQueue:
    return FakeJobQueue()


@pytest.fixture
async def client(
    uow: UnitOfWork, queue: FakeJobQueue
) -> AsyncIterator[AsyncClient]:
    async def override_uow() -> AsyncIterator[UnitOfWork]:
        yield uow

    app.dependency_overrides[get_uow] = override_uow
    app.dependency_overrides[get_job_queue] = lambda: queue
    transport = ASGITransport(app=app)
    try:
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            yield client
    finally:
        app.dependency_overrides.clear()


async def test_enqueue_is_idempotent(
    client: AsyncClient, queue: FakeJobQueue
) -> None:
    first = await client.post("/api/jobs", json={"kind": "gc_resources"})
    assert first.status_code == 202
    job = first.json()
    assert job["status"] == "queued"
    assert job["kind"] == "gc_resources"
    assert job["progress"] == 0
    assert job["params"] == {}

    second = await client.post("/api/jobs", json={"kind": "gc_resources"})
    assert second.status_code == 202
    assert second.json()["id"] == job["id"]

    listed = await client.get("/api/jobs")
    assert listed.status_code == 200
    assert listed.json()["total"] == 1
    assert queue.enqueued[0]["queue"] == "cpu"

    detail = await client.get(f"/api/jobs/{job['id']}")
    assert detail.status_code == 200
    assert detail.json()["id"] == job["id"]


async def test_enqueue_persists_params(
    client: AsyncClient, uow: UnitOfWork
) -> None:
    response = await client.post(
        "/api/jobs",
        json={
            "kind": "detect_faces",
            "params": {"episode_id": "01a251e0-0000-7000-8000-0000000000aa"},
        },
    )

    assert response.status_code == 202
    body = response.json()
    assert body["params"] == {"episode_id": "01a251e0-0000-7000-8000-0000000000aa"}

    detail = await client.get(f"/api/jobs/{body['id']}")
    assert detail.json()["params"] == {
        "episode_id": "01a251e0-0000-7000-8000-0000000000aa"
    }
    row = await uow.repository(Job).require(UUID(body["id"]))
    assert row.params == {"episode_id": "01a251e0-0000-7000-8000-0000000000aa"}


@pytest.mark.parametrize(
    ("params", "detail"),
    [
        ({"episode_id": "x", "bogus": 1}, "unknown parameter 'bogus'"),
        ({"episode_id": "x", "ctx": {}}, "reserved by the worker"),
    ],
)
async def test_invalid_param_is_422_before_a_row_is_written(
    client: AsyncClient,
    uow: UnitOfWork,
    params: dict[str, Any],
    detail: str,
) -> None:
    response = await client.post(
        "/api/jobs", json={"kind": "detect_faces", "params": params}
    )

    assert response.status_code == 422
    assert response.json()["code"] == "InvalidOperationError"
    assert detail in response.json()["detail"]
    assert await uow.repository(Job).count() == 0


async def test_unknown_kind_is_422(client: AsyncClient) -> None:
    response = await client.post("/api/jobs", json={"kind": "no-such-task"})
    assert response.status_code == 422
    assert response.json()["code"] == "UnknownRegistration"


async def test_queue_that_lost_the_job_is_409(
    client: AsyncClient, queue: FakeJobQueue
) -> None:
    """A queued row no queue holds must not be reported as accepted."""

    queue.enqueue_result = False
    queue.status_value = "not_found"

    response = await client.post("/api/jobs", json={"kind": "gc_resources"})

    assert response.status_code == 409
    assert response.json()["code"] == "ConflictError"


async def test_queue_still_holding_the_job_is_202(
    client: AsyncClient, queue: FakeJobQueue
) -> None:
    """``enqueue`` False is fine when arq still has the id (duplicate enqueue)."""

    queue.enqueue_result = False
    queue.status_value = "in_progress"

    response = await client.post("/api/jobs", json={"kind": "gc_resources"})

    assert response.status_code == 202
    assert response.json()["status"] == "queued"


async def test_reserved_param_is_422(client: AsyncClient) -> None:
    response = await client.post(
        "/api/jobs", json={"kind": "gc_resources", "params": {"_job_id": "hijack"}}
    )
    assert response.status_code == 422


async def test_enqueue_injects_episode_id_from_task_signature(
    client: AsyncClient,
    queue: FakeJobQueue,
    uow: UnitOfWork,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A kind that declares ``episode_id`` gets it from the job row.

    The generic ``/api/jobs`` request carries the id once, not once in the body
    and again in ``params``. Kinds without the parameter stay untouched, and an
    explicit param value always wins.
    """

    received: list[str] = []

    async def episode_echo(ctx: dict[str, Any], episode_id: str) -> None:
        received.append(episode_id)

    async def plain_echo(ctx: dict[str, Any], path: str) -> None:
        received.append(path)

    # Tests may add kinds without mutating the module-level registry for later
    # tests; monkeypatch restores the dict after this test.
    monkeypatch.setitem(
        TASK_REGISTRY._items,  # noqa: SLF001 - no public test-only registration
        "test_episode_echo",
        TaskSpec(func=episode_echo, queue="cpu"),
    )
    monkeypatch.setitem(
        TASK_REGISTRY._items,  # noqa: SLF001 - no public test-only registration
        "test_plain_echo",
        TaskSpec(func=plain_echo, queue="cpu"),
    )

    show = await ShowService(uow).create(f"Queue Show {new_uuid7().hex[:8]}")
    episode = await uow.repository(Episode).add(
        Episode(show_id=show.id, title="Queue Episode")
    )

    injected = await client.post(
        "/api/jobs",
        json={"kind": "test_episode_echo", "episode_id": str(episode.id)},
    )
    assert injected.status_code == 202
    assert queue.enqueued[-1]["params"] == {"episode_id": str(episode.id)}
    await episode_echo({}, **queue.enqueued[-1]["params"])

    plain = await client.post(
        "/api/jobs",
        json={
            "kind": "test_plain_echo",
            "episode_id": str(episode.id),
            "params": {"path": "angles/a.mp4"},
        },
    )
    assert plain.status_code == 202
    assert queue.enqueued[-1]["params"] == {"path": "angles/a.mp4"}
    await plain_echo({}, **queue.enqueued[-1]["params"])

    explicit = await client.post(
        "/api/jobs",
        json={
            "kind": "test_episode_echo",
            "episode_id": str(episode.id),
            "params": {"episode_id": "explicit"},
        },
    )
    assert explicit.status_code == 202
    assert queue.enqueued[-1]["params"] == {"episode_id": "explicit"}

    assert received == [str(episode.id), "angles/a.mp4"]


async def test_list_filters(client: AsyncClient) -> None:
    await client.post("/api/jobs", json={"kind": "gc_resources"})
    await client.post(
        "/api/jobs",
        json={
            "kind": "detect_faces",
            "params": {"episode_id": "01a251e0-0000-7000-8000-0000000000aa"},
        },
    )

    all_jobs = await client.get("/api/jobs")
    assert all_jobs.json()["total"] == 2

    gc = await client.get("/api/jobs", params={"kind": "gc_resources"})
    assert gc.json()["total"] == 1
    assert gc.json()["items"][0]["kind"] == "gc_resources"

    queued = await client.get("/api/jobs", params={"status": "queued"})
    assert queued.json()["total"] == 2

    assert (await client.get("/api/jobs", params={"status": "bogus"})).status_code == 422


async def test_cancel_marks_and_aborts(
    client: AsyncClient, queue: FakeJobQueue
) -> None:
    job = (await client.post("/api/jobs", json={"kind": "gc_resources"})).json()

    cancelled = await client.post(f"/api/jobs/{job['id']}/cancel")
    assert cancelled.status_code == 200
    assert cancelled.json()["status"] == "cancelled"
    assert queue.aborted == [{"job_id": UUID(job["id"]), "queue": "cpu"}]

    again = await client.post(f"/api/jobs/{job['id']}/cancel")
    assert again.status_code == 409
    assert again.json()["code"] == "ConflictError"


async def test_cancel_finished_job_conflicts(
    client: AsyncClient, uow: UnitOfWork
) -> None:
    job = (await client.post("/api/jobs", json={"kind": "gc_resources"})).json()
    service = JobService(uow)
    await service.mark_running(UUID(job["id"]))
    await service.mark_succeeded(UUID(job["id"]))

    response = await client.post(f"/api/jobs/{job['id']}/cancel")
    assert response.status_code == 409


async def test_reconcile_jobs_can_be_invoked_again(
    client: AsyncClient, queue: FakeJobQueue, uow: UnitOfWork
) -> None:
    """A maintenance sweep is an action: a succeeded row must not block the next one."""

    first = await client.post("/api/jobs", json={"kind": "reconcile_jobs"})
    assert first.status_code == 202
    job_id = UUID(first.json()["id"])
    service = JobService(uow)
    assert await service.mark_running(job_id)
    assert await service.mark_succeeded(job_id)

    second = await client.post("/api/jobs", json={"kind": "reconcile_jobs"})
    assert second.status_code == 202
    assert second.json()["id"] == first.json()["id"]
    assert second.json()["status"] == "queued"
    assert len(queue.enqueued) == 2


@pytest.mark.parametrize("kind", ["gc_resources", "gc_exports"])
async def test_gc_kinds_can_be_invoked_again(
    client: AsyncClient,
    queue: FakeJobQueue,
    uow: UnitOfWork,
    kind: str,
) -> None:
    """Both maintenance sweeps re-enqueue after succeeding."""

    first = await client.post("/api/jobs", json={"kind": kind})
    assert first.status_code == 202
    job_id = UUID(first.json()["id"])
    service = JobService(uow)
    assert await service.mark_running(job_id)
    assert await service.mark_succeeded(job_id)

    second = await client.post("/api/jobs", json={"kind": kind})
    assert second.status_code == 202
    assert second.json()["id"] == first.json()["id"]
    assert second.json()["status"] == "queued"
    assert len(queue.enqueued) == 2


async def test_succeeded_kinds_are_not_rerun_by_the_generic_route(
    client: AsyncClient, queue: FakeJobQueue, uow: UnitOfWork
) -> None:
    # detect_faces (not a maintenance kind): a succeeded row is final.
    first = await client.post(
        "/api/jobs",
        json={
            "kind": "detect_faces",
            "params": {"episode_id": "01a251e0-0000-7000-8000-0000000000aa"},
        },
    )
    job_id = UUID(first.json()["id"])
    service = JobService(uow)
    assert await service.mark_running(job_id)
    assert await service.mark_succeeded(job_id)

    second = await client.post(
        "/api/jobs",
        json={
            "kind": "detect_faces",
            "params": {"episode_id": "01a251e0-0000-7000-8000-0000000000aa"},
        },
    )
    assert second.status_code == 202
    assert second.json()["status"] == "succeeded"
    assert len(queue.enqueued) == 1


async def test_missing_job_is_404(client: AsyncClient) -> None:
    response = await client.get("/api/jobs/01a251e0-0000-7000-8000-000000000000")
    assert response.status_code == 404


def test_websocket_pushes_jobs_message() -> None:
    app = FastAPI()
    app.include_router(websocket_api.router)

    async def feed() -> list[dict[str, Any]]:
        return [
            {
                "id": str(new_uuid7()),
                "episode_id": None,
                "kind": "gc_resources",
                "status": "running",
                "progress": 0.5,
                "message": "half",
                "created_at": "2026-01-01T00:00:00Z",
                "started_at": "2026-01-01T00:00:00Z",
                "finished_at": None,
            }
        ]

    app.dependency_overrides[get_job_feed] = lambda: feed
    with TestClient(app) as client, client.websocket_connect("/ws/jobs") as socket:
        payload = socket.receive_json()
        assert payload["type"] == "jobs"
        assert payload["items"][0]["kind"] == "gc_resources"
        assert payload["items"][0]["status"] == "running"


def test_openapi_includes_job_routes() -> None:
    schema = app.openapi()
    assert "/api/jobs" in schema["paths"]
    assert "/api/jobs/{job_id}" in schema["paths"]
    assert "/api/jobs/{job_id}/cancel" in schema["paths"]
