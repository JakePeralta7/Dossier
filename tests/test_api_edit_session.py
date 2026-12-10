"""Editor session HTTP surface: capability token, virtual media and resources."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import quote
from uuid import UUID, uuid4

import pytest
from httpx import ASGITransport, AsyncClient, Response

from app.api.deps import (
    get_edit_project_service,
    get_edit_session_service,
    get_edit_translation_service,
    get_job_queue,
    get_resource_service,
    get_uow,
)
from app.api.schemas.errors import ErrorOut
from app.config import settings
from app.core.ids import new_uuid7
from app.edit import proxy as proxy_edit
from app.main import app
from app.media.probe import AudioInfo, MediaError, ProbeResult, VideoInfo
from app.media.storage import resolve_under
from app.models.episode import Episode
from app.models.show import Show
from app.models.show_resource import ShowResource
from app.models.source import Source
from app.repositories.unit_of_work import UnitOfWork
from app.services.edit_sessions import SESSIONS, EditSessionService
from app.edit.proxy import sidecar_bytes as _proxy_sidecar_bytes
from app.services.edit_projects import EditProjectService
from app.services.edit_translation import EditTranslationService
from app.services.paths import proxy_file, proxy_marker_key, proxy_media_key
from app.services.resources import ResourceService
from tests.fakes import FakeObjectStore
from tests.factories import EpisodeFactory, ShowFactory
from tests.media_fixtures import make_font

WORKSPACE = "episodes/session-api"


class FakeJobQueue:
    """The arq adapter surface the enqueue path uses."""

    def __init__(self) -> None:
        self.enqueued: list[dict[str, Any]] = []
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
        return True


class ProbeStub:
    """A canned probe: one result repeats, several are consumed in order."""

    def __init__(self, *results: ProbeResult) -> None:
        self.results = list(results)
        self.calls: list[Path] = []

    async def __call__(self, path: Path | str) -> ProbeResult:
        self.calls.append(Path(path))
        if not self.results:
            raise MediaError("no canned probe result")
        if len(self.results) == 1:
            return self.results[0]
        return self.results.pop(0)


def probe_result(
    *,
    width: int = 640,
    height: int = 360,
    fps: float = 30.0,
    duration_s: float = 1.0,
    audio: bool = True,
) -> ProbeResult:
    return ProbeResult(
        path=Path("media.mp4"),
        format_name="mov,mp4",
        duration_s=duration_s,
        size_bytes=100,
        video=VideoInfo(
            index=0, codec="h264", width=width, height=height, fps=fps
        ),
        audio=(
            AudioInfo(index=1, codec="aac", sample_rate=48_000, channels=2)
            if audio
            else None
        ),
    )


@pytest.fixture(autouse=True)
def clean_sessions() -> AsyncIterator[None]:
    SESSIONS.clear()
    yield
    SESSIONS.clear()


@pytest.fixture
def queue() -> FakeJobQueue:
    return FakeJobQueue()


@pytest.fixture
def probe() -> ProbeStub:
    return ProbeStub()


@pytest.fixture
def datasets_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "datasets"
    monkeypatch.setattr(settings, "datasets_dir", root)
    return root


@pytest.fixture
def resources_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "resources"
    monkeypatch.setattr(settings, "resources_dir", root)
    return root


@pytest.fixture
def fake_store() -> FakeObjectStore:
    return FakeObjectStore()


@pytest.fixture
async def client(
    uow: UnitOfWork,
    queue: FakeJobQueue,
    probe: ProbeStub,
    datasets_dir: Path,
    resources_dir: Path,
    fake_store: FakeObjectStore,
) -> AsyncIterator[AsyncClient]:
    async def override_uow() -> AsyncIterator[UnitOfWork]:
        yield uow

    def override_sessions() -> EditSessionService:
        return EditSessionService(
            uow,
            datasets_dir=datasets_dir,
            resources_dir=resources_dir,
            probe=probe,  # type: ignore[arg-type] - a callable probe
            datasets_store=fake_store,
            exports_store=fake_store,
            resources_store=fake_store,
        )

    app.dependency_overrides[get_uow] = override_uow
    app.dependency_overrides[get_job_queue] = lambda: queue
    app.dependency_overrides[get_edit_session_service] = override_sessions
    app.dependency_overrides[get_edit_project_service] = lambda: EditProjectService(
        uow, datasets_dir=datasets_dir, store=fake_store, exports_store=fake_store
    )
    app.dependency_overrides[get_edit_translation_service] = lambda: (
        EditTranslationService(
            uow,
            datasets_dir=datasets_dir,
            resources_dir=resources_dir,
            object_store=fake_store,
        )
    )
    app.dependency_overrides[get_resource_service] = lambda: ResourceService(
        uow, resources_dir=resources_dir, store=fake_store
    )
    transport = ASGITransport(app=app)
    try:
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            yield client
    finally:
        app.dependency_overrides.clear()


@pytest.fixture
async def episode(uow: UnitOfWork) -> Episode:
    show = await uow.repository(Show).add(ShowFactory.build())
    row = await uow.repository(Episode).add(
        EpisodeFactory.build(show_id=show.id, workspace=WORKSPACE)
    )
    await uow.commit()
    uow.session.expunge(show)
    uow.session.expunge(row)
    return row


def project_bytes(**overrides: object) -> bytes:
    payload: dict[str, object] = {
        "format": "filmcraft.project",
        "schema_version": 19,
        "project": {"items": {}},
    }
    payload.update(overrides)
    return json.dumps(payload).encode("utf-8")


async def store_project(client: AsyncClient, episode_id: object) -> None:
    await store_project_bytes(client, episode_id, project_bytes())


async def store_project_bytes(
    client: AsyncClient, episode_id: object, body: bytes
) -> None:
    response = await client.put(
        f"/api/episodes/{episode_id}/edit/project", content=body
    )
    assert response.status_code == 200, response.text


async def add_source(
    uow: UnitOfWork,
    datasets_dir: Path,
    episode: Episode,
    *,
    key: str = "cam0",
    kind: str = "angle",
    suffix: str = ".mp4",
    content: bytes = b"master-bytes",
    fake: FakeObjectStore | None = None,
) -> Source:
    relative = f"media/{key}{suffix}"
    path = datasets_dir / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    if fake is not None:
        fake.objects[f"datasets/{relative}"] = content
    row = await uow.repository(Source).add(
        Source(
            episode_id=episode.id,
            kind=kind,
            key=key,
            path=relative,
            sha256="",
            root="",
        )
    )
    # The session service releases its read transaction before probing; a
    # pending insert would make that boundary raise.
    await uow.commit()
    return row


def write_proxy(
    fake: FakeObjectStore,
    episode: Episode,
    source: Source,
    *,
    source_probe: ProbeResult | None = None,
    proxy_probe: ProbeResult | None = None,
    source_id: object | None = None,
    content: bytes = b"proxy-bytes",
) -> object:
    generation = uuid4().hex
    fake.objects[proxy_media_key(episode.id, source.id, generation)] = content
    document = proxy_edit.sidecar_document(
        source_id=source.id if source_id is None else source_id,
        source=source_probe or probe_result(),
        proxy=proxy_probe or probe_result(width=640, height=360),
        max_width=settings.proxy_max_width,
        created_at="2026-12-10T12:00:00+00:00",
    )
    document["generation"] = generation
    fake.objects[proxy_marker_key(episode.id, source.id)] = _proxy_sidecar_bytes(
        document
    )
    return proxy_media_key(episode.id, source.id, generation)


def session_url(episode_id: object) -> str:
    return f"/api/episodes/{episode_id}/edit/session"


def encoded(name: str) -> str:
    return quote(name, safe="").replace(".", "%2E")


def token_headers(token: str) -> dict[str, str]:
    return {"X-Dossier-Edit-Token": token}


def assert_error(response: Response, status: int, code: str | None = None) -> ErrorOut:
    assert response.status_code == status, response.text
    error = ErrorOut.model_validate(response.json())
    if code is not None:
        assert error.code == code
    return error


async def create_session(
    client: AsyncClient, episode_id: object
) -> dict[str, Any]:
    response = await client.post(session_url(episode_id))
    assert response.status_code == 200, response.text
    return response.json()


# ------------------------------------------------------------------ session


async def test_unknown_episode_is_404(client: AsyncClient,
    fake_store: FakeObjectStore,
) -> None:
    assert_error(
        await client.post(session_url(new_uuid7())), 404, "NotFoundError"
    )


async def test_no_project_head_is_404(
    client: AsyncClient, episode: Episode
,
    fake_store: FakeObjectStore,
) -> None:
    assert_error(
        await client.post(session_url(episode.id)), 404, "NotFoundError"
    )


async def test_missing_proxy_is_409_with_a_queued_job(
    client: AsyncClient,
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    queue: FakeJobQueue,
    probe: ProbeStub,

    fake_store: FakeObjectStore,
) -> None:
    await store_project(client, episode.id)
    await add_source(uow, datasets_dir, episode, fake=fake_store)
    probe.results[:] = [probe_result()]

    response = await client.post(session_url(episode.id))

    assert response.status_code == 409, response.text
    body = response.json()
    assert body["code"] == "ProxiesPreparing"
    assert body["retry_after_s"] == 5
    assert response.headers["retry-after"] == "5"
    assert len(queue.enqueued) == 1
    enqueued = queue.enqueued[0]
    assert enqueued["kind"] == "filmcraft_proxy"
    assert enqueued["queue"] == "edit"
    assert str(enqueued["job_id"]) == body["job_id"]
    # No half session was stored.
    assert SESSIONS.get(episode.id) is None


async def test_a_proxy_with_a_stale_sidecar_is_still_409(
    client: AsyncClient,
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    probe: ProbeStub,

    fake_store: FakeObjectStore,
) -> None:
    await store_project(client, episode.id)
    source = await add_source(uow, datasets_dir, episode, fake=fake_store)
    probe.results[:] = [probe_result()]
    # Files exist, but the sidecar describes another source: the Task 15 gate,
    # not mere file existence, decides readiness.
    write_proxy(fake_store, episode, source, source_id=new_uuid7())

    response = await client.post(session_url(episode.id))
    assert response.status_code == 409, response.text
    assert response.json()["code"] == "ProxiesPreparing"


async def test_session_payload_names_media_and_resources(
    client: AsyncClient,
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    resources_dir: Path,
    probe: ProbeStub,
    tmp_path: Path,

    fake_store: FakeObjectStore,
) -> None:
    await store_project(client, episode.id)
    source = await add_source(uow, datasets_dir, episode, fake=fake_store)
    write_proxy(fake_store, episode, source)
    probe.results[:] = [probe_result(), probe_result(width=640, height=360)]
    font = make_font(tmp_path / "uploads" / "Headline.ttf")
    created = await client.post(
        f"/api/shows/{episode.show_id}/resources",
        data={"kind": "font", "name": "Headline"},
        files={"file": ("Headline.ttf", font.read_bytes())},
    )
    assert created.status_code == 201, created.text

    payload = await create_session(client, episode.id)

    assert payload["token"]
    assert "=" not in payload["token"]
    expires = datetime.fromisoformat(payload["expires_at"])
    assert expires > datetime.now(UTC) + timedelta(hours=11)
    assert payload["base_revision"] == 1
    assert payload["project"] == {
        "url": f"/api/episodes/{episode.id}/edit/project?browser=1",
        "etag": '"rev-1"',
    }
    assert len(payload["media"]) == 1
    media = payload["media"][0]
    assert media["kind"] == "angle"
    assert media["url"] == f"/api/episodes/{episode.id}/edit/media/{media['name']}"
    assert media["name"].startswith("ds-")
    assert media["name"].endswith("-1-cam0.mp4")
    assert len(payload["resources"]) == 1
    resource = payload["resources"][0]
    assert resource["kind"] == "font"
    assert resource["id"] == created.json()["id"]
    assert resource["url"] == (
        f"/api/episodes/{episode.id}/edit/resources/{resource['name']}"
    )
    # No host path (or token) is ever spelled in the payload.
    assert str(datasets_dir) not in json.dumps(payload)
    assert str(resources_dir) not in json.dumps(payload)


async def test_virtual_media_names_never_carry_a_host_path(
    client: AsyncClient,
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    probe: ProbeStub,

    fake_store: FakeObjectStore,
) -> None:
    await store_project(client, episode.id)
    relative = "media/cam0.mp4"
    (datasets_dir / relative).parent.mkdir(parents=True)
    (datasets_dir / relative).write_bytes(b"master")
    source = await uow.repository(Source).add(
        Source(
            episode_id=episode.id,
            kind="angle",
            # A row written outside the ingest sanitizer: the virtual name must
            # still be one plain segment with no traversal, drive or control.
            key="../..\\C:\\evil name\x1f",
            path=relative,
            sha256="",
            root="",
        )
    )
    await uow.commit()
    write_proxy(fake_store, episode, source)
    probe.results[:] = [probe_result(), probe_result(width=640, height=360)]

    payload = await create_session(client, episode.id)
    name = payload["media"][0]["name"]
    assert re.fullmatch(r"ds-[0-9a-f]{16}-1-[A-Za-z0-9_-]+\.mp4", name), name
    for forbidden in ("/", "\\", "..", ":", "\x1f"):
        assert forbidden not in name


async def test_base_revision_follows_the_project_head(
    client: AsyncClient, episode: Episode
,
    fake_store: FakeObjectStore,
) -> None:
    await store_project(client, episode.id)
    head = (await client.get(f"/api/episodes/{episode.id}/edit/project")).headers[
        "etag"
    ]
    saved = await client.put(
        f"/api/episodes/{episode.id}/edit/project",
        content=project_bytes(project={"items": {}, "name": "two"}),
        headers={"If-Match": head},
    )
    assert saved.status_code == 200, saved.text

    payload = await create_session(client, episode.id)
    assert payload["base_revision"] == 2
    assert payload["project"]["etag"] == '"rev-2"'


async def test_a_newer_session_invalidates_the_older_token(
    client: AsyncClient,
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    probe: ProbeStub,

    fake_store: FakeObjectStore,
) -> None:
    await store_project(client, episode.id)
    source = await add_source(uow, datasets_dir, episode, fake=fake_store)
    write_proxy(fake_store, episode, source)
    probe.results[:] = [probe_result(), probe_result(width=640, height=360)]

    first = await create_session(client, episode.id)
    second = await create_session(client, episode.id)
    assert first["token"] != second["token"]
    assert first["media"][0]["name"] != second["media"][0]["name"]

    stale = await client.get(
        first["media"][0]["url"], headers=token_headers(first["token"])
    )
    assert_error(stale, 401, "UnauthorizedError")
    fresh = await client.get(
        second["media"][0]["url"], headers=token_headers(second["token"])
    )
    assert fresh.status_code == 200

    # The project route accepts the same capability.
    assert_error(
        await client.get(
            f"/api/episodes/{episode.id}/edit/project",
            headers=token_headers(first["token"]),
        ),
        401,
        "UnauthorizedError",
    )
    assert (
        await client.get(
            f"/api/episodes/{episode.id}/edit/project",
            headers=token_headers(second["token"]),
        )
    ).status_code == 200


async def test_an_empty_episode_session_has_no_media(
    client: AsyncClient, episode: Episode
,
    fake_store: FakeObjectStore,
) -> None:
    await store_project(client, episode.id)
    payload = await create_session(client, episode.id)
    assert payload["media"] == []
    assert payload["resources"] == []


# ------------------------------------------------------------------ media


@pytest.fixture
async def ready_media(
    client: AsyncClient,
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    probe: ProbeStub,
    fake_store: FakeObjectStore,
) -> tuple[dict[str, Any], Source, UUID]:
    await store_project(client, episode.id)
    source = await add_source(uow, datasets_dir, episode, fake=fake_store)
    write_proxy(fake_store, episode, source)
    probe.results[:] = [probe_result(), probe_result(width=640, height=360)]
    return await create_session(client, episode.id), source, episode.id


async def test_media_serves_the_proxy_with_range_and_head(
    client: AsyncClient,
    ready_media: tuple[dict[str, Any], Source, UUID],
    datasets_dir: Path,

    fake_store: FakeObjectStore,
) -> None:
    session, _, _ = ready_media
    url = session["media"][0]["url"]
    headers = token_headers(session["token"])

    full = await client.get(url, headers=headers)
    assert full.status_code == 200
    assert full.content == b"proxy-bytes"
    assert full.headers["accept-ranges"] == "bytes"
    assert full.headers["cache-control"] == "no-store"
    assert full.headers["content-type"] == "video/mp4"
    # No response header ever spells a host path.
    assert str(datasets_dir) not in str(full.headers)

    partial = await client.get(url, headers={**headers, "Range": "bytes=0-4"})
    assert partial.status_code == 206
    assert partial.content == b"proxy"
    assert partial.headers["content-range"] == "bytes 0-4/11"

    # A malformed range is ignored, never a bare-text 400.
    malformed = await client.get(url, headers={**headers, "Range": "bytes=5-3"})
    assert malformed.status_code == 200
    assert malformed.content == b"proxy-bytes"

    head = await client.head(url, headers={**headers, "Range": "bytes=999999-"})
    assert head.status_code == 200
    assert head.content == b""
    assert head.headers["content-length"] == str(len(b"proxy-bytes"))
    assert head.headers["accept-ranges"] == "bytes"
    assert head.headers["cache-control"] == "no-store"


async def test_media_falls_back_to_the_master(
    client: AsyncClient, ready_media: tuple[dict[str, Any], Source, UUID], datasets_dir: Path
,
    fake_store: FakeObjectStore,
) -> None:
    session, source, episode_id = ready_media
    fake_store.objects.pop(proxy_marker_key(episode_id, source.id), None)

    response = await client.get(
        session["media"][0]["url"], headers=token_headers(session["token"])
    )
    assert response.status_code == 200
    assert response.content == b"master-bytes"


async def test_media_prefers_the_proxy_over_the_master(
    client: AsyncClient, ready_media: tuple[dict[str, Any], Source, UUID]
,
    fake_store: FakeObjectStore,
) -> None:
    session, _, _ = ready_media
    response = await client.get(
        session["media"][0]["url"], headers=token_headers(session["token"])
    )
    assert response.content == b"proxy-bytes"


@pytest.mark.parametrize("headers", [{}, {"X-Dossier-Edit-Token": "tampered"}])
async def test_media_requires_a_valid_token(
    client: AsyncClient,
    ready_media: tuple[dict[str, Any], Source, UUID],
    headers: dict[str, str],

    fake_store: FakeObjectStore,
) -> None:
    session, _, _ = ready_media
    response = await client.get(session["media"][0]["url"], headers=headers)
    assert_error(response, 401, "UnauthorizedError")


async def test_media_accepts_the_query_token(
    client: AsyncClient, ready_media: tuple[dict[str, Any], Source, UUID]
,
    fake_store: FakeObjectStore,
) -> None:
    session, _, _ = ready_media
    url = session["media"][0]["url"]
    response = await client.get(
        url, params={"token": session["token"]}
    )
    assert response.status_code == 200
    assert response.content == b"proxy-bytes"


async def test_two_different_token_values_are_rejected(
    client: AsyncClient, ready_media: tuple[dict[str, Any], Source, UUID]
,
    fake_store: FakeObjectStore,
) -> None:
    session, _, _ = ready_media
    response = await client.get(
        session["media"][0]["url"],
        params={"token": session["token"]},
        headers={"X-Dossier-Edit-Token": "another"},
    )
    assert_error(response, 401, "UnauthorizedError")


async def test_an_expired_session_is_rejected(
    client: AsyncClient, ready_media: tuple[dict[str, Any], Source, UUID], episode: Episode
,
    fake_store: FakeObjectStore,
) -> None:
    session, _, _ = ready_media
    active = SESSIONS.get(episode.id)
    assert active is not None
    SESSIONS.replace(
        replace(active, expires_at=datetime.now(UTC) - timedelta(seconds=1))
    )

    response = await client.get(
        session["media"][0]["url"], headers=token_headers(session["token"])
    )
    assert_error(response, 401, "UnauthorizedError")


async def test_media_token_is_bound_to_its_episode(
    client: AsyncClient,
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    probe: ProbeStub,

    fake_store: FakeObjectStore,
) -> None:
    await store_project(client, episode.id)
    source = await add_source(uow, datasets_dir, episode, fake=fake_store)
    write_proxy(fake_store, episode, source)
    probe.results[:] = [probe_result(), probe_result(width=640, height=360)]
    session = await create_session(client, episode.id)

    other = await uow.repository(Episode).add(
        EpisodeFactory.build(show_id=episode.show_id, workspace="episodes/other")
    )
    await uow.commit()
    response = await client.get(
        session["media"][0]["url"].replace(str(episode.id), str(other.id)),
        headers=token_headers(session["token"]),
    )
    assert_error(response, 401, "UnauthorizedError")


@pytest.mark.parametrize(
    "name",
    [
        "..",
        ".",
        "a/b",
        "a\\b",
        "C:\\windows\\win.ini",
        "/etc/passwd",
        "ds-unknown-1-cam0.mp4",
        "with\x00nul",
    ],
)
async def test_unknown_or_traversing_media_names_are_404(
    client: AsyncClient,
    ready_media: tuple[dict[str, Any], Source, UUID],
    datasets_dir: Path,
    name: str,

    fake_store: FakeObjectStore,
) -> None:
    session, _, episode_id = ready_media
    response = await client.get(
        f"/api/episodes/{episode_id}/edit/media/{encoded(name)}",
        headers=token_headers(session["token"]),
    )
    assert_error(response, 404)
    assert str(datasets_dir) not in response.text


# ------------------------------------------------------------------ resources


async def upload_font(
    client: AsyncClient, show_id: object, path: Path, name: str = "Headline"
) -> dict[str, Any]:
    response = await client.post(
        f"/api/shows/{show_id}/resources",
        data={"kind": "font", "name": name},
        files={"file": (path.name, path.read_bytes())},
    )
    assert response.status_code == 201, response.text
    return response.json()


@pytest.fixture
async def ready_resource(
    client: AsyncClient,
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    resources_dir: Path,
    probe: ProbeStub,
    fake_store: FakeObjectStore,
    tmp_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], bytes]:
    await store_project(client, episode.id)
    source = await add_source(uow, datasets_dir, episode, fake=fake_store)
    write_proxy(fake_store, episode, source)
    probe.results[:] = [probe_result(), probe_result(width=640, height=360)]
    font = make_font(tmp_path / "uploads" / "Headline.ttf")
    row = await upload_font(client, episode.show_id, font)
    session = await create_session(client, episode.id)
    return session, row, font.read_bytes()


async def test_resource_serves_active_bytes_range_and_head(
    client: AsyncClient, ready_resource: tuple[dict[str, Any], dict[str, Any], bytes]
,
    fake_store: FakeObjectStore,
) -> None:
    session, _, body = ready_resource
    url = session["resources"][0]["url"]
    headers = token_headers(session["token"])

    full = await client.get(url, headers=headers)
    assert full.status_code == 200
    assert full.content == body
    assert full.headers["cache-control"] == "no-store"

    partial = await client.get(url, headers={**headers, "Range": "bytes=0-9"})
    assert partial.status_code == 206
    assert partial.content == body[:10]

    head = await client.head(url, headers=headers)
    assert head.status_code == 200
    assert head.content == b""
    assert head.headers["content-length"] == str(len(body))


async def test_archived_resources_are_not_in_a_new_session(
    client: AsyncClient,
    ready_resource: tuple[dict[str, Any], dict[str, Any], bytes],
    episode: Episode,

    fake_store: FakeObjectStore,
) -> None:
    session, row, _ = ready_resource
    archived = await client.post(
        f"/api/shows/{episode.show_id}/resources/{row['id']}/archive"
    )
    assert archived.status_code == 200, archived.text

    fresh = await create_session(client, episode.id)
    assert fresh["resources"] == []
    # The old session was replaced, so its resource URL is no longer usable.
    stale = await client.get(
        session["resources"][0]["url"], headers=token_headers(session["token"])
    )
    assert_error(stale, 401, "UnauthorizedError")


# --------------------------------------------------------- browser project


def canonical_browser_project(media_paths: list[Path], *, workspace: Path) -> bytes:
    """A real-shaped v19 project naming the given host media paths."""

    items: dict[str, Any] = {}
    saved: dict[str, Any] = {}
    for index, path in enumerate(media_paths, start=1):
        items[str(index)] = {
            "id": index,
            "name": f"media{index}",
            "label": f"Media {index}",
            "metadata": {"note": "keep"},
            "created": "2026-12-01T10:00:00Z",
            "kind": {
                "Media": {
                    "media": {
                        "File": {"path": str(path)},
                        "info": {"duration": 1.0},
                        "proxy": {"File": {"path": str(path) + ".proxy"}},
                        "identity": {"size": 1, "fingerprint": "fp"},
                    }
                }
            },
        }
        saved[str(index)] = {"media": str(path)}
    return json.dumps(
        {
            "format": "filmcraft.project",
            "schema_version": 19,
            "generator": {"name": "FilmCraft", "version": "0.21.1"},
            "project": {
                "name": "Browser",
                "settings": {
                    # Real v19 shapes: ScratchDisks is a struct, root is a tree.
                    "scratch": {
                        "captured": str(workspace / "scratch"),
                        "videoPreviews": None,
                        "audioPreviews": None,
                        "autoSave": None,
                    },
                    "ingest": {"destination": str(workspace / "ingest")},
                },
                "root": {
                    "id": 0,
                    "name": "root",
                    "children": [{"Item": index} for index in range(1, len(media_paths) + 1)],
                },
                "items": items,
                "next_id": len(media_paths) + 1,
                "saved_media_paths": saved,
            },
            "view": {"zoom": 1.0},
        }
    ).encode("utf-8")


@pytest.fixture
async def browser_ready(
    client: AsyncClient,
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    probe: ProbeStub,
    fake_store: FakeObjectStore,
) -> tuple[dict[str, Any], Source, Path]:
    source = await add_source(uow, datasets_dir, episode, fake=fake_store)
    write_proxy(fake_store, episode, source)
    probe.results[:] = [probe_result(), probe_result(width=640, height=360)]
    master = (datasets_dir / "media" / f"{source.key}.mp4").resolve()
    await store_project_bytes(
        client,
        episode.id,
        canonical_browser_project([master], workspace=datasets_dir / WORKSPACE),
    )
    return await create_session(client, episode.id), source, master


def project_url(episode_id: object) -> str:
    return f"/api/episodes/{episode_id}/edit/project"


def assert_not_spelled(text: str, value: str) -> None:
    """Neither the raw value nor its JSON-escaped form appears in ``text``."""

    assert value not in text
    assert json.dumps(value)[1:-1] not in text


async def browser_project(
    client: AsyncClient, episode: Episode, session: dict[str, Any]
) -> dict[str, Any]:
    response = await client.get(
        project_url(episode.id),
        params={"browser": 1, "token": session["token"]},
    )
    assert response.status_code == 200, response.text
    return response.json()


async def test_browser_get_translates_and_hides_host_paths(
    client: AsyncClient,
    episode: Episode,
    browser_ready: tuple[dict[str, Any], Source, Path],
    datasets_dir: Path,

    fake_store: FakeObjectStore,
) -> None:
    session, _, master = browser_ready

    response = await client.get(
        project_url(episode.id),
        params={"browser": 1, "token": session["token"]},
    )

    assert response.status_code == 200, response.text
    assert response.headers["etag"] == '"rev-1"'
    assert response.headers["x-dossier-revision"] == "1"
    assert response.headers["cache-control"] == "no-store"
    document = response.json()
    media = document["project"]["items"]["1"]["kind"]["Media"]["media"]
    assert media["File"]["path"] == f"/files/{session['media'][0]['name']}"
    assert "proxy" not in media
    assert "identity" not in media
    assert document["project"]["root"] == {
        "id": 0,
        "name": "root",
        "children": [{"Item": 1}],
    }
    assert document["project"]["settings"]["scratch"] == {
        "captured": None,
        "videoPreviews": None,
        "audioPreviews": None,
        "autoSave": None,
    }
    assert "saved_media_paths" not in document["project"]
    for hidden in (str(master), str(datasets_dir), session["token"]):
        assert_not_spelled(response.text, hidden)

    # The browser read never mutates the canonical project.
    canonical = await client.get(project_url(episode.id))
    assert canonical.headers["etag"] == '"rev-1"'
    stored = canonical.json()
    assert (
        stored["project"]["items"]["1"]["kind"]["Media"]["media"]["File"]["path"]
        == str(master)
    )


async def test_browser_save_round_trips_and_stores_a_web_revision(
    client: AsyncClient,
    episode: Episode,
    browser_ready: tuple[dict[str, Any], Source, Path],
    datasets_dir: Path,

    fake_store: FakeObjectStore,
) -> None:
    session, _, master = browser_ready
    document = await browser_project(client, episode, session)
    document["project"]["name"] = "Edited in browser"

    saved = await client.put(
        project_url(episode.id),
        params={"browser": 1, "token": session["token"]},
        headers={"If-Match": '"rev-1"'},
        content=json.dumps(document).encode("utf-8"),
    )

    assert saved.status_code == 200, saved.text
    row = saved.json()
    assert row["revision"] == 2
    assert row["source"] == "web"
    assert row["base_revision"] == 1
    canonical = (await client.get(project_url(episode.id))).json()
    assert canonical["project"]["name"] == "Edited in browser"
    assert canonical["project"]["root"] == {
        "id": 0,
        "name": "root",
        "children": [{"Item": 1}],
    }
    assert canonical["project"]["settings"]["scratch"] == {
        "captured": str(datasets_dir / WORKSPACE / "scratch"),
        "videoPreviews": None,
        "audioPreviews": None,
        "autoSave": None,
    }
    media = canonical["project"]["items"]["1"]["kind"]["Media"]["media"]
    assert media["File"]["path"] == str(master)
    assert media["proxy"] == {"File": {"path": str(master) + ".proxy"}}
    assert media["identity"] == {"size": 1, "fingerprint": "fp"}


async def test_browser_save_requires_if_match(
    client: AsyncClient,
    episode: Episode,
    browser_ready: tuple[dict[str, Any], Source, Path],

    fake_store: FakeObjectStore,
) -> None:
    session, _, _ = browser_ready
    document = await browser_project(client, episode, session)

    response = await client.put(
        project_url(episode.id),
        params={"browser": 1, "token": session["token"]},
        content=json.dumps(document).encode("utf-8"),
    )

    assert_error(response, 428, "HTTPError")


async def test_a_stale_session_cannot_read_or_write(
    client: AsyncClient,
    episode: Episode,
    browser_ready: tuple[dict[str, Any], Source, Path],

    fake_store: FakeObjectStore,
) -> None:
    session, _, _ = browser_ready
    advanced = await client.put(
        project_url(episode.id),
        content=project_bytes(project={"items": {}, "name": "new head"}),
        headers={"If-Match": '"rev-1"'},
    )
    assert advanced.status_code == 200, advanced.text

    read = await client.get(
        project_url(episode.id),
        params={"browser": 1, "token": session["token"]},
    )
    assert_error(read, 409, "ConflictError")

    save = await client.put(
        project_url(episode.id),
        params={"browser": 1, "token": session["token"]},
        headers={"If-Match": '"rev-1"'},
        content=project_bytes(),
    )
    assert_error(save, 409, "ConflictError")
    listed = await client.get(
        f"/api/episodes/{episode.id}/edit/revisions"
    )
    assert listed.json()["total"] == 2


async def test_browser_tokens_are_required_and_episode_bound(
    client: AsyncClient,
    uow: UnitOfWork,
    episode: Episode,
    browser_ready: tuple[dict[str, Any], Source, Path],

    fake_store: FakeObjectStore,
) -> None:
    session, _, _ = browser_ready

    missing = await client.get(project_url(episode.id), params={"browser": 1})
    assert_error(missing, 401, "UnauthorizedError")
    tampered = await client.get(
        project_url(episode.id), params={"browser": 1, "token": "tampered"}
    )
    assert_error(tampered, 401, "UnauthorizedError")

    other = await uow.repository(Episode).add(
        EpisodeFactory.build(show_id=episode.show_id, workspace="episodes/other")
    )
    await uow.commit()
    crossed = await client.get(
        project_url(other.id),
        params={"browser": 1, "token": session["token"]},
    )
    assert_error(crossed, 401, "UnauthorizedError")


async def test_an_expired_browser_session_is_rejected(
    client: AsyncClient,
    episode: Episode,
    browser_ready: tuple[dict[str, Any], Source, Path],

    fake_store: FakeObjectStore,
) -> None:
    session, _, _ = browser_ready
    active = SESSIONS.get(episode.id)
    assert active is not None
    SESSIONS.replace(
        replace(active, expires_at=datetime.now(UTC) - timedelta(seconds=1))
    )

    response = await client.get(
        project_url(episode.id),
        params={"browser": 1, "token": session["token"]},
    )

    assert_error(response, 401, "UnauthorizedError")


async def test_a_media_name_from_another_session_is_rejected(
    client: AsyncClient,
    episode: Episode,
    browser_ready: tuple[dict[str, Any], Source, Path],

    fake_store: FakeObjectStore,
) -> None:
    first, _, _ = browser_ready
    second = await create_session(client, episode.id)
    assert first["media"][0]["name"] != second["media"][0]["name"]

    document = await browser_project(client, episode, second)
    document["project"]["items"]["1"]["kind"]["Media"]["media"]["File"][
        "path"
    ] = f"/files/{first['media'][0]['name']}"
    response = await client.put(
        project_url(episode.id),
        params={"browser": 1, "token": second["token"]},
        headers={"If-Match": '"rev-1"'},
        content=json.dumps(document).encode("utf-8"),
    )

    assert_error(response, 422, "InvalidOperationError")


async def test_the_translated_project_is_capped(
    client: AsyncClient,
    episode: Episode,
    browser_ready: tuple[dict[str, Any], Source, Path],
    monkeypatch: pytest.MonkeyPatch,

    fake_store: FakeObjectStore,
) -> None:
    session, _, _ = browser_ready
    monkeypatch.setattr(settings, "edit_max_project_bytes", 32)

    response = await client.get(
        project_url(episode.id),
        params={"browser": 1, "token": session["token"]},
    )

    assert_error(response, 413, "PayloadTooLargeError")


async def test_a_resource_backed_media_item_translates(
    client: AsyncClient,
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    resources_dir: Path,
    probe: ProbeStub,
    tmp_path: Path,

    fake_store: FakeObjectStore,
) -> None:
    """Brand/end-card/SFX media come from show resources, not sources."""

    source = await add_source(uow, datasets_dir, episode, fake=fake_store)
    write_proxy(fake_store, episode, source)
    probe.results[:] = [probe_result(), probe_result(width=640, height=360)]
    master = (datasets_dir / "media" / f"{source.key}.mp4").resolve()
    font = make_font(tmp_path / "uploads" / "Headline.ttf")
    created = await upload_font(client, episode.show_id, font)
    resource_row = await uow.repository(ShowResource).require(UUID(created["id"]))
    resource_path = resolve_under(resources_dir, resource_row.storage_path)
    await store_project_bytes(
        client,
        episode.id,
        canonical_browser_project(
            [master, resource_path], workspace=datasets_dir / WORKSPACE
        ),
    )

    session = await create_session(client, episode.id)
    resource_name = session["resources"][0]["name"]

    fetched = await client.get(
        project_url(episode.id),
        params={"browser": 1, "token": session["token"]},
    )
    assert fetched.status_code == 200, fetched.text
    document = fetched.json()
    resource_media = document["project"]["items"]["2"]["kind"]["Media"]["media"]
    assert resource_media["File"]["path"] == f"/files/{resource_name}"
    assert_not_spelled(fetched.text, str(resource_path))

    saved = await client.put(
        project_url(episode.id),
        params={"browser": 1, "token": session["token"]},
        headers={"If-Match": '"rev-1"'},
        content=json.dumps(document).encode("utf-8"),
    )
    assert saved.status_code == 200, saved.text

    canonical = (await client.get(project_url(episode.id))).json()
    restored = canonical["project"]["items"]["2"]["kind"]["Media"]["media"]
    assert restored["File"]["path"] == str(resource_path)
    assert restored["proxy"] == {"File": {"path": str(resource_path) + ".proxy"}}
    assert restored["identity"] == {"size": 1, "fingerprint": "fp"}


async def test_two_resources_sharing_one_blob_still_prepare_a_session(
    client: AsyncClient,
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    resources_dir: Path,
    tmp_path: Path,

    fake_store: FakeObjectStore,
) -> None:
    """Identical uploads under two names reuse one blob; that is not fatal."""

    font = make_font(tmp_path / "uploads" / "Headline.ttf")
    first = await upload_font(client, episode.show_id, font, name="Headline")
    second = await upload_font(
        client, episode.show_id, font, name="Headline Copy"
    )
    rows = [
        await uow.repository(ShowResource).require(UUID(entry["id"]))
        for entry in (first, second)
    ]
    assert rows[0].storage_path == rows[1].storage_path
    resource_path = resolve_under(resources_dir, rows[0].storage_path)
    await store_project_bytes(
        client,
        episode.id,
        canonical_browser_project(
            [resource_path], workspace=datasets_dir / WORKSPACE
        ),
    )

    session = await create_session(client, episode.id)

    # The first name in the session's resource order owns the path; the other
    # is still listed for the media route but has no translation binding.
    chosen = session["resources"][0]["name"]
    assert len(session["resources"]) == 2
    active = SESSIONS.get(episode.id)
    assert active is not None
    assert set(active.bindings) == {chosen}

    fetched = await client.get(
        project_url(episode.id),
        params={"browser": 1, "token": session["token"]},
    )
    assert fetched.status_code == 200, fetched.text
    document = fetched.json()
    media = document["project"]["items"]["1"]["kind"]["Media"]["media"]
    assert media["File"]["path"] == f"/files/{chosen}"

    saved = await client.put(
        project_url(episode.id),
        params={"browser": 1, "token": session["token"]},
        headers={"If-Match": '"rev-1"'},
        content=json.dumps(document).encode("utf-8"),
    )
    assert saved.status_code == 200, saved.text
    canonical = (await client.get(project_url(episode.id))).json()
    restored = canonical["project"]["items"]["1"]["kind"]["Media"]["media"]
    assert restored["File"]["path"] == str(resource_path)
    assert restored["proxy"] == {"File": {"path": str(resource_path) + ".proxy"}}
    assert restored["identity"] == {"size": 1, "fingerprint": "fp"}


async def test_source_and_resource_names_share_one_namespace(
    client: AsyncClient,
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    probe: ProbeStub,
    tmp_path: Path,

    fake_store: FakeObjectStore,
) -> None:
    """A source and a resource with the same stem/suffix stay distinct."""

    source = await add_source(
        uow, datasets_dir, episode, key="Headline", suffix=".ttf"
    )
    write_proxy(fake_store, episode, source)
    probe.results[:] = [probe_result(), probe_result(width=640, height=360)]
    font = make_font(tmp_path / "uploads" / "Headline.ttf")
    created = await client.post(
        f"/api/shows/{episode.show_id}/resources",
        data={"kind": "font", "name": "Headline"},
        files={"file": ("Headline.ttf", font.read_bytes())},
    )
    assert created.status_code == 201, created.text
    await store_project(client, episode.id)

    session = await create_session(client, episode.id)

    media_name = session["media"][0]["name"]
    resource_name = session["resources"][0]["name"]
    assert media_name != resource_name
    assert media_name.endswith("-1-Headline.ttf")
    # The running index continues after the sources.
    assert resource_name.endswith("-2-Headline.ttf")
    names = [entry["name"] for entry in (*session["media"], *session["resources"])]
    assert len(names) == len(set(names))
