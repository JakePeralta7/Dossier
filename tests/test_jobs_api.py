"""Job API and WebSocket transport tests."""

from __future__ import annotations

from typing import Any
from uuid import UUID

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from httpx import AsyncClient

from app.api import websocket as websocket_api
from app.api.deps import get_job_queue
from app.api.websocket import get_job_feed
from app.core.ids import new_uuid7
from app.models.episode import Episode
from app.models.job import Job
from app.repositories.unit_of_work import UnitOfWork
from app.services.jobs import JobService
from app.services.shows import ShowService
from tests.fakes import FakeJobQueue


@pytest.fixture
def api_overrides(queue: FakeJobQueue) -> dict[Any, Any]:
    return {get_job_queue: lambda: queue}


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
    "params",
    [
        {"episode_id": "x", "bogus": 1},
        {"episode_id": "x", "ctx": {}},
    ],
)
async def test_invalid_param_is_422_before_a_row_is_written(
    client: AsyncClient,
    uow: UnitOfWork,
    params: dict[str, Any],
) -> None:
    response = await client.post(
        "/api/jobs", json={"kind": "detect_faces", "params": params}
    )

    assert response.status_code == 422
    assert response.json()["code"] == "InvalidOperationError"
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
) -> None:
    """A real kind declaring ``episode_id`` gets it from the job row.

    The generic ``/api/jobs`` request carries the id once, not once in the body
    and again in ``params``. Kinds without the parameter stay untouched, and an
    explicit param value always wins. Proven at the queue-params level with
    the registered ``detect_faces`` / ``gc_resources`` kinds.
    """

    show = await ShowService(uow).create(f"Queue Show {new_uuid7().hex[:8]}")
    episode = await uow.repository(Episode).add(
        Episode(show_id=show.id, title="Queue Episode")
    )

    injected = await client.post(
        "/api/jobs",
        json={"kind": "detect_faces", "episode_id": str(episode.id)},
    )
    assert injected.status_code == 202
    assert queue.enqueued[-1]["params"] == {"episode_id": str(episode.id)}

    plain = await client.post(
        "/api/jobs",
        json={"kind": "gc_resources", "episode_id": str(episode.id)},
    )
    assert plain.status_code == 202
    assert queue.enqueued[-1]["params"] == {}

    explicit = await client.post(
        "/api/jobs",
        json={
            "kind": "detect_faces",
            "episode_id": str(episode.id),
            "params": {"episode_id": "explicit"},
        },
    )
    assert explicit.status_code == 202
    assert queue.enqueued[-1]["params"] == {"episode_id": "explicit"}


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


async def test_params_episode_id_is_normalized_to_column(
    client: AsyncClient, uow: UnitOfWork
) -> None:
    show = await ShowService(uow).create(f"Params Show {new_uuid7().hex[:8]}")
    episode = await uow.repository(Episode).add(
        Episode(show_id=show.id, title="Params Episode")
    )
    episode_id = str(episode.id)
    created = await client.post(
        "/api/jobs",
        json={"kind": "detect_faces", "params": {"episode_id": episode_id}},
    )
    assert created.status_code == 202
    body = created.json()
    assert body["episode_id"] == episode_id
    # The id is not duplicated inside params; enqueue re-injects it from the
    # column, so both enqueue styles dedupe identically.
    assert body["params"] == {}

    filtered = await client.get("/api/jobs", params={"episode_id": episode_id})
    assert filtered.json()["total"] == 1
    assert filtered.json()["items"][0]["id"] == body["id"]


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


@pytest.mark.parametrize(
    "kind", ["gc_resources", "gc_exports", "reconcile_jobs"]
)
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


async def test_succeeded_snapshot_kinds_are_not_rerun_by_the_generic_route(
    client: AsyncClient, queue: FakeJobQueue, uow: UnitOfWork
) -> None:
    # A render targets one stored revision, which is immutable: the succeeded
    # row is final and a repeat request must not render again.
    body = {
        "kind": "filmcraft_render",
        "params": {"episode_id": "01a251e0-0000-7000-8000-0000000000aa", "revision": 1},
    }
    first = await client.post("/api/jobs", json=body)
    job_id = UUID(first.json()["id"])
    service = JobService(uow)
    assert await service.mark_running(job_id)
    assert await service.mark_succeeded(job_id)

    second = await client.post("/api/jobs", json=body)
    assert second.status_code == 202
    assert second.json()["status"] == "succeeded"
    assert len(queue.enqueued) == 1


@pytest.mark.parametrize("kind", ["detect_faces", "transcribe", "detect_asd"])
async def test_analysis_steps_rerun_after_success(
    client: AsyncClient, queue: FakeJobQueue, uow: UnitOfWork, kind: str
) -> None:
    """An episode step's inputs change, so pressing it again must run it."""

    body = {
        "kind": kind,
        "params": {"episode_id": "01a251e0-0000-7000-8000-0000000000aa"},
    }
    first = await client.post("/api/jobs", json=body)
    job_id = UUID(first.json()["id"])
    service = JobService(uow)
    assert await service.mark_running(job_id)
    assert await service.mark_succeeded(job_id)

    second = await client.post("/api/jobs", json=body)
    assert second.status_code == 202
    assert second.json()["id"] == first.json()["id"]
    assert second.json()["status"] == "queued"
    assert len(queue.enqueued) == 2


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

# ------------------------------------------------------------- analysis chain


async def _chain_episode_row(
    uow: UnitOfWork, *, status: str = "ready"
) -> Episode:
    from app.models.source import Source
    from app.services.shows import ShowService

    show = await ShowService(uow).create(f"Chain Show {new_uuid7().hex[:8]}")
    episode = await uow.repository(Episode).add(
        Episode(show_id=show.id, title="Chain Episode", status=status)
    )
    uow.session.add(
        Source(episode_id=episode.id, kind="angle", key="cam0", path="cam0.mp4")
    )
    await uow.commit()
    return episode


async def test_jobs_analyze_episode_returns_root_and_dedupes(
    client: AsyncClient,
    queue: FakeJobQueue,
    uow: UnitOfWork,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.config import settings

    monkeypatch.setattr(settings, "face_embed_backend", None)
    monkeypatch.setattr(settings, "include_asd", True)
    episode = await _chain_episode_row(uow)

    first = await client.post(
        "/api/jobs",
        json={"kind": "analyze_episode", "episode_id": str(episode.id)},
    )
    assert first.status_code == 202
    body = first.json()
    assert body["kind"] == "analyze_episode"
    assert body["status"] == "running"
    assert body["params"]["chain_stages"] == [
        "detect_faces",
        "diarize_episode",
        "embed_voices",
        "detect_asd_program",
        "detect_asd_others",
    ]
    assert body["params"]["include_asd"] is True
    # Only stage one reached the queue; the root itself never does.
    assert [e["kind"] for e in queue.enqueued] == ["detect_faces"]
    assert queue.enqueued[0]["params"]["chain_job_id"] == body["id"]

    second = await client.post(
        "/api/jobs",
        json={"kind": "analyze_episode", "episode_id": str(episode.id)},
    )
    assert second.status_code == 202
    assert second.json()["id"] == body["id"]
    assert len(queue.enqueued) == 1

    # After the root succeeds, a rerun creates a NEW root (not a reset).
    service = JobService(uow)
    assert await service.mark_succeeded(UUID(body["id"]))
    third = await client.post(
        "/api/jobs",
        json={"kind": "analyze_episode", "episode_id": str(episode.id)},
    )
    assert third.status_code == 202
    assert third.json()["id"] != body["id"]
    assert len(queue.enqueued) == 2


async def test_jobs_analyze_episode_params_include_asd_false(
    client: AsyncClient,
    queue: FakeJobQueue,
    uow: UnitOfWork,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.config import settings

    monkeypatch.setattr(settings, "face_embed_backend", None)
    monkeypatch.setattr(settings, "include_asd", True)
    episode = await _chain_episode_row(uow)

    response = await client.post(
        "/api/jobs",
        json={
            "kind": "analyze_episode",
            "params": {"episode_id": str(episode.id), "include_asd": False},
        },
    )

    assert response.status_code == 202
    body = response.json()
    assert body["params"]["include_asd"] is False
    assert body["params"]["chain_stages"] == [
        "detect_faces",
        "diarize_episode",
        "embed_voices",
    ]


class _StubPool:
    """Minimal arq pool stand-in recording JobQueue calls in order."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict[str, Any]]] = []

    async def zrem(self, _name: str, _member: str) -> int:
        return 1

    async def enqueue_job(self, kind: str, **kwargs: Any) -> object:
        self.calls.append((kind, str(kwargs.get("_job_id")), kwargs))
        return object()


async def test_post_analyze_returns_root(
    client: AsyncClient, uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.config import settings
    from app.main import app

    monkeypatch.setattr(settings, "face_embed_backend", None)
    monkeypatch.setattr(settings, "include_asd", True)
    pool = _StubPool()
    monkeypatch.setattr(app.state, "arq_pool", pool, raising=False)
    episode = await _chain_episode_row(uow, status="ready")

    first = await client.post(f"/api/episodes/{episode.id}/analyze")
    assert first.status_code == 202
    body = first.json()
    assert body["kind"] == "analyze_episode"
    assert body["status"] == "running"
    assert body["params"]["chain_stages"][0] == "detect_faces"
    # Stage one reached the pool; the root kind itself never does.
    assert [c[0] for c in pool.calls] == ["detect_faces"]
    assert pool.calls[0][2]["_job_id"] != body["id"]

    second = await client.post(f"/api/episodes/{episode.id}/analyze")
    assert second.status_code == 202
    assert second.json()["id"] == body["id"]
    assert len(pool.calls) == 1

async def test_repost_analyze_pumps_stalled_chain(
    client: AsyncClient,
    queue: FakeJobQueue,
    uow: UnitOfWork,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix round 1 (#2) at the API seam: re-POST returns the same root and
    enqueues the missing next stage after a simulated missed epilogue."""

    from app.config import settings
    from app.repositories.job import JobRepository

    monkeypatch.setattr(settings, "face_embed_backend", None)
    episode = await _chain_episode_row(uow)

    first = await client.post(
        "/api/jobs",
        json={"kind": "analyze_episode", "episode_id": str(episode.id)},
    )
    assert first.status_code == 202
    root_id = UUID(first.json()["id"])
    assert "manual repair" in first.json()["message"]

    # Stage one succeeded but its advance epilogue never ran.
    rows = await uow.repo(JobRepository).by_chain(root_id)
    assert [r.kind for r in rows] == ["detect_faces"]
    service = JobService(uow)
    assert await service.mark_running(rows[0].id)
    assert await service.mark_succeeded(rows[0].id)
    queue.enqueued.clear()

    second = await client.post(
        "/api/jobs",
        json={"kind": "analyze_episode", "episode_id": str(episode.id)},
    )

    assert second.status_code == 202
    assert second.json()["id"] == str(root_id)
    assert [e["kind"] for e in queue.enqueued] == ["diarize_episode"]
    detail = await client.get(f"/api/jobs/{root_id}")
    assert detail.json()["progress"] == 0.25
    assert "manual repair" in detail.json()["message"]


async def test_repost_analyze_resumes_failed_chain(
    client: AsyncClient,
    queue: FakeJobQueue,
    uow: UnitOfWork,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R4 at the API seam: re-POSTing analyze_episode on a FAILED root
    resumes that same root (202, running) and re-enqueues ONLY the failed
    stage row under its existing id - no new root is created."""

    from app.config import settings
    from app.repositories.job import JobRepository

    monkeypatch.setattr(settings, "face_embed_backend", None)
    episode = await _chain_episode_row(uow)

    first = await client.post(
        "/api/jobs",
        json={"kind": "analyze_episode", "episode_id": str(episode.id)},
    )
    assert first.status_code == 202
    root_id = UUID(first.json()["id"])
    rows = await uow.repo(JobRepository).by_chain(root_id)
    assert [r.kind for r in rows] == ["detect_faces"]
    stage = rows[0]
    service = JobService(uow)
    assert await service.mark_running(stage.id)
    assert await service.mark_failed(stage.id, "RuntimeError: boom")
    failed_root = await service.advance_chain(
        queue,
        root=await service.detail(root_id),
        finished=stage,
        failed=True,
        error="RuntimeError: boom",
    )
    assert failed_root.status == "failed"
    detail = await client.get(f"/api/jobs/{root_id}")
    assert detail.json()["status"] == "failed"
    assert "stage 1/" in detail.json()["message"]
    assert "resume by re-POSTing analyze_episode" in detail.json()["message"]
    queue.enqueued.clear()

    second = await client.post(
        "/api/jobs",
        json={"kind": "analyze_episode", "episode_id": str(episode.id)},
    )

    assert second.status_code == 202
    body = second.json()
    assert body["id"] == str(root_id)
    assert body["status"] == "running"
    assert "detect_faces resumed" in body["message"]
    assert [e["kind"] for e in queue.enqueued] == ["detect_faces"]
    assert queue.enqueued[0]["job_id"] == stage.id
    stage_detail = await client.get(f"/api/jobs/{stage.id}")
    assert stage_detail.json()["status"] == "queued"
