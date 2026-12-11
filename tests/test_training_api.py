"""Training-run API: creation, idempotency, validation and queue separation."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any
from uuid import UUID

import pytest
from httpx import ASGITransport, AsyncClient

from app.api.deps import get_job_queue, get_uow
from app.config import settings
from app.core.ids import new_uuid7
from app.main import app
from app.models.episode import Episode
from app.models.job import Job
from app.models.model import Model
from app.queue.registry import TASK_REGISTRY
from app.repositories.unit_of_work import UnitOfWork
from app.services.shows import ShowService


class FakeJobQueue:
    def __init__(self) -> None:
        self.enqueued: list[dict[str, Any]] = []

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
        return True

    async def abort(self, *, job_id: UUID, queue: str) -> bool:
        return True


@pytest.fixture
async def queue() -> FakeJobQueue:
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
        async with AsyncClient(transport=transport, base_url="http://test") as http:
            yield http
    finally:
        app.dependency_overrides.clear()


async def _episode(uow: UnitOfWork) -> Episode:
    show = await ShowService(uow).create(f"Training {new_uuid7().hex[:8]}")
    return await uow.repository(Episode).add(
        Episode(show_id=show.id, title="Held out")
    )


def _payload(episode_id: UUID, **overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "kind": "voice",
        "name": "baseline",
        "version": "v1",
        "task": "eval",
        "episode_id": str(episode_id),
        "params": {"frame_s": 0.02},
    }
    payload.update(overrides)
    return payload


async def test_create_eval_run_returns_model_and_job(
    client: AsyncClient, queue: FakeJobQueue, uow: UnitOfWork
) -> None:
    episode = await _episode(uow)

    response = await client.post("/api/training/runs", json=_payload(episode.id))
    assert response.status_code == 202
    body = response.json()
    assert body["model"]["kind"] == "voice"
    assert body["model"]["name"] == "baseline"
    assert body["model"]["version"] == "v1"
    assert body["model"]["metrics"] == {}
    assert body["job"]["kind"] == "eval_run"
    assert body["job"]["status"] == "queued"

    assert len(queue.enqueued) == 1
    entry = queue.enqueued[0]
    assert entry["kind"] == "eval_run"
    assert entry["queue"] == "train"
    assert entry["params"]["model_id"] == body["model"]["id"]
    assert entry["params"]["episode_id"] == str(episode.id)
    assert entry["params"]["params"] == {"frame_s": 0.02}

    assert await uow.repository(Model).count() == 1
    assert await uow.repository(Job).count() == 1


@pytest.mark.parametrize("dead_param", ["datasets_dir", "runs_dir", "models_dir"])
async def test_create_rejects_dead_local_dir_params(
    client: AsyncClient, uow: UnitOfWork, dead_param: str
) -> None:
    episode = await _episode(uow)

    response = await client.post(
        "/api/training/runs",
        json=_payload(episode.id, params={dead_param: "/somewhere/local"}),
    )

    assert response.status_code == 422
    assert response.json()["code"] == "InvalidOperationError"
    assert await uow.repository(Model).count() == 0
    assert await uow.repository(Job).count() == 0


async def test_repeating_the_run_reuses_model_and_job(
    client: AsyncClient, uow: UnitOfWork
) -> None:
    episode = await _episode(uow)

    first = (await client.post("/api/training/runs", json=_payload(episode.id))).json()
    second = (
        await client.post("/api/training/runs", json=_payload(episode.id))
    ).json()

    assert second["model"]["id"] == first["model"]["id"]
    assert second["job"]["id"] == first["job"]["id"]
    assert await uow.repository(Model).count() == 1
    assert await uow.repository(Job).count() == 1


async def test_different_params_create_a_second_job_for_the_same_model(
    client: AsyncClient, uow: UnitOfWork
) -> None:
    episode = await _episode(uow)

    first = (await client.post("/api/training/runs", json=_payload(episode.id))).json()
    second = (
        await client.post(
            "/api/training/runs",
            json=_payload(episode.id, params={"frame_s": 0.05}),
        )
    ).json()

    assert second["model"]["id"] == first["model"]["id"]
    assert second["job"]["id"] != first["job"]["id"]
    assert await uow.repository(Model).count() == 1
    assert await uow.repository(Job).count() == 2


async def test_train_faces_is_422_and_writes_nothing(
    client: AsyncClient, uow: UnitOfWork
) -> None:
    episode = await _episode(uow)

    response = await client.post(
        "/api/training/runs",
        json=_payload(episode.id, kind="face", task="train"),
    )
    assert response.status_code == 422
    assert response.json()["code"] == "InvalidOperationError"
    assert await uow.repository(Model).count() == 0
    assert await uow.repository(Job).count() == 0


async def test_unknown_episode_is_404(client: AsyncClient, uow: UnitOfWork) -> None:
    response = await client.post(
        "/api/training/runs", json=_payload(new_uuid7())
    )
    assert response.status_code == 404
    assert await uow.repository(Model).count() == 0


async def test_train_asd_uses_its_task_and_train_queue(
    client: AsyncClient, queue: FakeJobQueue, uow: UnitOfWork
) -> None:
    episode = await _episode(uow)

    response = await client.post(
        "/api/training/runs",
        json=_payload(episode.id, kind="asd", version="asd-v1", task="train"),
    )
    assert response.status_code == 202
    assert response.json()["job"]["kind"] == "train_asd"
    assert queue.enqueued[0]["queue"] == "train"


async def test_registered_identity_rejects_a_second_train_run(
    client: AsyncClient, uow: UnitOfWork
) -> None:
    episode = await _episode(uow)
    await uow.repository(Model).add(
        Model(
            kind="voice",
            name="baseline",
            version="v1",
            path="",
            metrics={"sha256": "abc123"},
        )
    )

    # Eval runs may still be repeated against an existing identity.
    repeat = await client.post(
        "/api/training/runs", json=_payload(episode.id, task="eval")
    )
    assert repeat.status_code == 202

    conflict = await client.post(
        "/api/training/runs", json=_payload(episode.id, task="train")
    )
    assert conflict.status_code == 409
    assert conflict.json()["code"] == "ConflictError"


async def test_list_and_detail(client: AsyncClient, uow: UnitOfWork) -> None:
    episode = await _episode(uow)
    voice = (
        await client.post("/api/training/runs", json=_payload(episode.id))
    ).json()
    face = (
        await client.post(
            "/api/training/runs",
            json=_payload(episode.id, kind="face", name="arcface", version="f1"),
        )
    ).json()

    listed = await client.get("/api/training/runs")
    assert listed.status_code == 200
    assert listed.json()["total"] == 2

    voices = await client.get("/api/training/runs", params={"kind": "voice"})
    assert voices.json()["total"] == 1
    assert voices.json()["items"][0]["id"] == voice["model"]["id"]

    assert (
        await client.get("/api/training/runs", params={"kind": "bogus"})
    ).status_code == 422

    detail = await client.get(f"/api/training/runs/{face['model']['id']}")
    assert detail.status_code == 200
    assert detail.json()["kind"] == "face"

    missing = await client.get(
        "/api/training/runs/01a251e0-0000-7000-8000-000000000000"
    )
    assert missing.status_code == 404


def test_train_tasks_are_registered_on_the_train_queue() -> None:
    # The queue name itself is pinned by the enqueue tests above and by
    # test_training_worker; here the registry invariant is that every train
    # task shares one dedicated queue: part of the configured queue set, but
    # never the default worker queue.
    import app.queue.tasks  # noqa: F401 - importing it registers every task

    queues = {TASK_REGISTRY.get(kind).queue for kind in ("eval_run", "train_voice", "train_asd")}

    assert len(queues) == 1
    queue = queues.pop()
    assert queue in settings.queue_name_set
    assert queue != settings.queue_name


async def test_train_task_stub_fails_loudly_in_an_app_worker() -> None:
    spec = TASK_REGISTRY.get("eval_run")
    with pytest.raises(RuntimeError, match="train profile"):
        await spec.func({}, model_id=str(new_uuid7()))

