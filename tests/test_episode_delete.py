"""Episode hard-delete: cascade, print survivors, job detachment, bucket cleanup."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any
from uuid import UUID

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import func, select

from app.api.deps import get_episode_service, get_uow
from app.core.exceptions import NotFoundError, StorageError
from app.main import app
from app.models.edit_project import EditProject, EditProjectRevision
from app.models.episode import Episode
from app.models.face_track import FaceTrack
from app.models.faceprint import Faceprint
from app.models.job import Job
from app.models.label import Label
from app.models.match_event import MatchEvent
from app.models.person_match import PersonMatch
from app.models.source import Source
from app.models.speaker_turn import SpeakerTurn
from app.models.voiceprint import Voiceprint
from app.queue.client import JobQueue
from app.repositories.unit_of_work import UnitOfWork
from app.services.episodes import EpisodeService
from app.services.people import PersonService
from app.services.seasons import SeasonService
from app.services.shows import ShowService
from tests.fakes import FakeObjectStore

WORKSPACE = "shows/delete-show/pilot-1"


class FakeJobQueue:
    """Records aborts; the service only needs ``abort(job_id=, queue=)``."""

    def __init__(self) -> None:
        self.aborted: list[tuple[UUID, str]] = []

    async def abort(self, *, job_id: UUID, queue: str) -> bool:
        self.aborted.append((job_id, queue))
        return True


async def _seed_episode_graph(uow: UnitOfWork) -> dict[str, Any]:
    """One episode wired to every child table FK behaviour cares about."""

    show = await ShowService(uow).create("Delete Show")
    person = await PersonService(uow).create(show.id, "Delete Person")
    episode = await uow.repository(Episode).add(
        Episode(show_id=show.id, title="Pilot", status="ready", workspace=WORKSPACE)
    )
    source = await uow.repository(Source).add(
        Source(
            episode_id=episode.id,
            kind="angle",
            key="cam0",
            path=f"{WORKSPACE}/angles/cam0.mp4",
        )
    )
    track = await uow.repository(FaceTrack).add(
        FaceTrack(
            episode_id=episode.id,
            source_id=source.id,
            start_s=0.0,
            end_s=1.0,
            cx=0.5,
            cy=0.5,
            w=0.2,
            h=0.2,
            cluster="cam0:c1",
        )
    )
    project = await uow.repository(EditProject).add(EditProject(episode_id=episode.id))
    voiceprint = await uow.repository(Voiceprint).add(
        Voiceprint(
            person_id=person.id,
            episode_id=episode.id,
            model="test",
            embedding=[0.0] * 191 + [1.0],
            quality=0.5,
        )
    )
    faceprint = await uow.repository(Faceprint).add(
        Faceprint(
            person_id=person.id,
            episode_id=episode.id,
            model="test",
            embedding=[0.0] * 511 + [1.0],
            quality=0.5,
        )
    )
    queued_job = await uow.repository(Job).add(
        Job(
            episode_id=episode.id,
            kind="analyze_episode",
            status="queued",
            input_hash="delete-queued",
            params={},
        )
    )
    succeeded_job = await uow.repository(Job).add(
        Job(
            episode_id=episode.id,
            kind="detect_faces",
            status="succeeded",
            input_hash="delete-succeeded",
            params={},
        )
    )
    uow.session.add_all(
        [
            SpeakerTurn(episode_id=episode.id, cluster="S0", start_s=0.0, end_s=1.0),
            PersonMatch(
                episode_id=episode.id,
                cluster="S0",
                person_id=person.id,
                face_track_id=track.id,
                confirmed=True,
                method="human",
                score=1.0,
                margin=1.0,
            ),
            Label(
                episode_id=episode.id,
                kind="turn",
                start_s=0.0,
                end_s=1.0,
                value={"cluster": "S0"},
            ),
            MatchEvent(
                episode_id=episode.id,
                cluster="S0",
                action="assign",
                person_id=person.id,
                payload={},
            ),
            EditProjectRevision(
                project_id=project.id,
                revision=1,
                source="web",
                schema_version=1,
                sha256="abc",
                size_bytes=3,
                path="analysis/edit/revisions/000001.fcproj",
            ),
        ]
    )
    await uow.session.flush()
    return {
        "show": show,
        "person": person,
        "episode": episode,
        "source": source,
        "voiceprint": voiceprint,
        "faceprint": faceprint,
        "queued_job": queued_job,
        "succeeded_job": succeeded_job,
        "project": project,
    }


async def _count(uow: UnitOfWork, model: Any, **filters: Any) -> int:
    stmt = select(func.count()).select_from(model)
    for field, value in filters.items():
        stmt = stmt.where(getattr(model, field) == value)
    return int((await uow.session.scalar(stmt)) or 0)


async def test_delete_cascades_detaches_and_cleans_the_bucket(uow) -> None:  # type: ignore[no-untyped-def]
    seeded = await _seed_episode_graph(uow)
    episode = seeded["episode"]
    store = FakeObjectStore()
    prefix = f"datasets/{WORKSPACE}/"
    store.put(f"{prefix}angles/cam0.mp4", b"master")
    store.put(f"{prefix}analysis/voiceprints.json", b"{}")
    store.put("datasets/shows/other/episode/angles/cam9.mp4", b"keep me")
    from app.storage.base import MultipartUploadEntry

    store.uploads.append(
        MultipartUploadEntry(key=f"{prefix}angles/upload.mp4", upload_id="upload-1")
    )
    store.uploads.append(
        MultipartUploadEntry(key="datasets/shows/other/upload.mp4", upload_id="upload-2")
    )
    queue = FakeJobQueue()

    await EpisodeService(uow, store=store).delete(episode.id, queue=queue)  # type: ignore[arg-type]

    assert await uow.repository(Episode).get(episode.id) is None
    # FK SET NULL actions run in the database; refresh survivor rows so the
    # assertions below re-read their nulled episode_id (a fresh request
    # session would never see the stale identity-map attributes).
    for survivor in (
        seeded["voiceprint"],
        seeded["faceprint"],
        seeded["queued_job"],
        seeded["succeeded_job"],
    ):
        await uow.session.refresh(survivor)
    for model in (
        Source,
        FaceTrack,
        SpeakerTurn,
        PersonMatch,
        Label,
        MatchEvent,
        EditProject,
    ):
        assert await _count(uow, model, episode_id=episode.id) == 0, model.__name__
    assert (
        await _count(uow, EditProjectRevision, project_id=seeded["project"].id) == 0
    )

    # Show-level prints survive with the episode link nulled.
    voiceprint = await uow.repository(Voiceprint).require(seeded["voiceprint"].id)
    assert voiceprint.episode_id is None
    assert voiceprint.person_id == seeded["person"].id
    faceprint = await uow.repository(Faceprint).require(seeded["faceprint"].id)
    assert faceprint.episode_id is None
    assert faceprint.person_id == seeded["person"].id

    # Job history is detached; the queued job was cancelled, the succeeded
    # one is untouched, and only the cancelled row was aborted in arq.
    queued = await uow.repository(Job).require(seeded["queued_job"].id)
    assert queued.episode_id is None
    assert queued.status == "cancelled"
    succeeded = await uow.repository(Job).require(seeded["succeeded_job"].id)
    assert succeeded.episode_id is None
    assert succeeded.status == "succeeded"
    assert [job_id for job_id, _queue in queue.aborted] == [seeded["queued_job"].id]

    # Bucket: prefix emptied (multipart aborted first), neighbours untouched.
    assert store.aborted == [(f"{prefix}angles/upload.mp4", "upload-1")]
    assert [upload.upload_id for upload in store.uploads] == ["upload-2"]
    assert not any(key.startswith(prefix) for key in store.objects)
    assert store.objects["datasets/shows/other/episode/angles/cam9.mp4"] == b"keep me"


async def test_delete_missing_episode_raises_not_found(uow) -> None:  # type: ignore[no-untyped-def]
    from app.core.ids import new_uuid7

    with pytest.raises(NotFoundError):
        await EpisodeService(uow, store=FakeObjectStore()).delete(new_uuid7())


class _ExplodingStore(FakeObjectStore):
    """Fails object deletes until ``fail`` is cleared (row-last ordering)."""

    def __init__(self) -> None:
        super().__init__()
        self.fail = True

    async def delete(self, key: str) -> None:
        if self.fail:
            raise StorageError("object storage operation failed")
        await super().delete(key)


async def test_object_failure_keeps_the_row_and_retry_succeeds(uow) -> None:  # type: ignore[no-untyped-def]
    show = await ShowService(uow).create("Retry Show")
    episode = await uow.repository(Episode).add(
        Episode(show_id=show.id, title="Retry", status="ready", workspace=WORKSPACE)
    )
    await uow.repository(Source).add(
        Source(
            episode_id=episode.id,
            kind="angle",
            key="cam0",
            path=f"{WORKSPACE}/angles/cam0.mp4",
        )
    )
    store = _ExplodingStore()
    store.put(f"datasets/{WORKSPACE}/angles/cam0.mp4", b"master")
    service = EpisodeService(uow, store=store)

    with pytest.raises(StorageError):
        await service.delete(episode.id)

    # The row (and its children) survive an object failure so retry works.
    assert await uow.repository(Episode).get(episode.id) is not None
    assert await _count(uow, Source, episode_id=episode.id) == 1
    assert store.objects  # nothing was deleted underneath the failure

    store.fail = False
    await service.delete(episode.id)
    assert await uow.repository(Episode).get(episode.id) is None
    assert not store.objects


async def test_delete_without_workspace_or_sources_touches_no_objects(uow) -> None:  # type: ignore[no-untyped-def]
    show = await ShowService(uow).create("Bare Show")
    season, _count = await SeasonService(uow).create(show.id, "Season 1")
    episode = await EpisodeService(uow).create(
        show.id, "Bare Episode", season_id=season.id
    )
    assert episode.workspace == ""

    class NoTouchStore(FakeObjectStore):
        async def list_objects(self, prefix: str = "", *, delimiter: str | None = None):  # type: ignore[no-untyped-def]
            raise AssertionError("store must not be consulted")
            yield  # pragma: no cover - unreachable, keeps this an async generator

        async def delete(self, key: str) -> None:
            raise AssertionError("store must not be consulted")

    await EpisodeService(uow, store=NoTouchStore()).delete(episode.id)  # type: ignore[arg-type]
    assert await uow.repository(Episode).get(episode.id) is None


@pytest.fixture
def fake_store() -> FakeObjectStore:
    return FakeObjectStore()


@pytest.fixture
async def client(
    uow: UnitOfWork, fake_store: FakeObjectStore
) -> AsyncIterator[AsyncClient]:
    async def override_uow() -> AsyncIterator[UnitOfWork]:
        yield uow

    app.dependency_overrides[get_uow] = override_uow
    app.dependency_overrides[get_episode_service] = lambda: EpisodeService(
        uow, store=fake_store
    )
    transport = ASGITransport(app=app)
    try:
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            yield client
    finally:
        app.dependency_overrides.clear()


async def test_delete_route_hard_deletes_and_aborts(
    client: AsyncClient,
    uow: UnitOfWork,
    fake_store: FakeObjectStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    show = (await client.post("/api/shows", json={"name": "Route Delete Show"})).json()
    episode = await uow.repository(Episode).add(
        Episode(
            show_id=UUID(show["id"]),
            title="Routed",
            status="ready",
            workspace=WORKSPACE,
        )
    )
    job = await uow.repository(Job).add(
        Job(
            episode_id=episode.id,
            kind="analyze_episode",
            status="queued",
            input_hash="route-delete",
            params={},
        )
    )
    fake_store.put(f"datasets/{WORKSPACE}/episode.toml", b"toml")
    from app.storage.base import MultipartUploadEntry

    fake_store.uploads.append(
        MultipartUploadEntry(
            key=f"datasets/{WORKSPACE}/angles/big.mp4", upload_id="route-upload"
        )
    )

    # The router threads the lifespan pool (app.state.arq_pool) into the
    # service; swap in a sentinel pool and record JobQueue.abort calls.
    aborted: list[tuple[UUID, str]] = []

    async def record_abort(self: JobQueue, *, job_id: UUID, queue: str) -> bool:
        aborted.append((job_id, queue))
        return True

    monkeypatch.setattr(JobQueue, "abort", record_abort)
    monkeypatch.setattr(app.state, "arq_pool", object(), raising=False)

    deleted = await client.delete(f"/api/episodes/{episode.id}")
    assert deleted.status_code == 204, deleted.text
    assert (await client.get(f"/api/episodes/{episode.id}")).status_code == 404
    assert fake_store.objects == {}
    assert fake_store.aborted == [
        (f"datasets/{WORKSPACE}/angles/big.mp4", "route-upload")
    ]
    assert [job_id for job_id, _queue in aborted] == [job.id]

    await uow.session.refresh(job)  # see the DB-level SET NULL, not stale attrs
    job_body = (await client.get(f"/api/jobs/{job.id}")).json()
    assert job_body["status"] == "cancelled"
    assert job_body["episode_id"] is None

    # Deleting again (or a never-existing id) is the domain 404 envelope.
    again = await client.delete(f"/api/episodes/{episode.id}")
    assert again.status_code == 404
    assert again.json()["code"] == "NotFoundError"
