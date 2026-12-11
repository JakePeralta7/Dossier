"""Episode HTTP surface: JSON ingest, multipart upload, ranged playback."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from starlette.responses import FileResponse

from app.api.deps import get_episode_service, get_media_service, get_uow
from app.config import settings
from app.core.ids import new_uuid7
from app.main import app
from app.models.source import Source
from app.repositories.unit_of_work import UnitOfWork
from app.services.episodes import EpisodeService
from app.services.media import MediaService
from tests.fakes import FakeObjectStore
from tests.media_fixtures import make_bundle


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
    app.dependency_overrides[get_media_service] = lambda: MediaService(
        uow, store=fake_store
    )
    transport = ASGITransport(app=app)
    try:
        async with AsyncClient(transport=transport, base_url="http://test") as test_client:
            yield test_client
    finally:
        app.dependency_overrides.clear()


@pytest.fixture
def datasets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "datasets"
    monkeypatch.setattr(settings, "datasets_dir", root)
    monkeypatch.setattr(settings, "upload_dir", tmp_path / "uploads")
    return root


async def _show(client: AsyncClient, name: str = "Media Show") -> dict[str, object]:
    response = await client.post("/api/shows", json={"name": name})
    assert response.status_code == 201, response.text
    return response.json()


async def _season_id(client: AsyncClient, show_id: object) -> str:
    response = await client.post(
        f"/api/shows/{show_id}/seasons",
        json={"name": f"Season {uuid4().hex[:8]}"},
    )
    assert response.status_code == 201, response.text
    return response.json()["id"]


async def _ingest(
    client: AsyncClient, show_id: object, source: Path
) -> dict[str, object]:
    files: list[tuple[str, tuple[str, bytes, str]]] = []
    paths: list[str] = []
    for path in sorted(source.rglob("*")):
        if path.is_file():
            paths.append(path.relative_to(source).as_posix())
            files.append(
                ("files", (path.name, path.read_bytes(), "application/octet-stream"))
            )
    response = await client.post(
        f"/api/shows/{show_id}/episodes/upload",
        data={
            "title": "Media Episode",
            "season_id": await _season_id(client, show_id),
            "paths": json.dumps(paths),
        },
        files=files,
    )
    assert response.status_code == 201, response.text
    return response.json()


async def _media_target(
    client: AsyncClient, datasets: Path, fake_store: FakeObjectStore, *, name: str = "Media Show"
) -> tuple[str, bytes]:
    """Ingest a bundle and return the first source's media URL and bytes."""

    source_dir = make_bundle(datasets / "incoming" / "bundle", spec=True)
    show = await _show(client, name)
    episode = await _ingest(client, show["id"], source_dir)
    source = episode["sources"][0]
    url = f"/api/episodes/{episode['id']}/media/{source['id']}"
    return url, fake_store.objects[f"datasets/{source['path']}"]


async def test_media_full_and_ranged_playback(
    client: AsyncClient, datasets: Path
,
    fake_store: FakeObjectStore,
) -> None:
    source_dir = make_bundle(datasets / "incoming" / "bundle", spec=True)
    show = await _show(client)
    episode = await _ingest(client, show["id"], source_dir)

    assert episode["status"] == "ready"
    sources = episode["sources"]
    assert len(sources) == 4
    source = sources[0]
    url = f"/api/episodes/{episode['id']}/media/{source['id']}"
    body = fake_store.objects[f"datasets/{source['path']}"]
    size = len(body)

    full = await client.get(url)
    assert full.status_code == 200
    assert full.headers["accept-ranges"] == "bytes"
    assert int(full.headers["content-length"]) == size
    assert full.content == body

    partial = await client.get(url, headers={"Range": "bytes=10-29"})
    assert partial.status_code == 206
    assert partial.headers["content-range"] == f"bytes 10-29/{size}"
    assert int(partial.headers["content-length"]) == 20
    assert partial.content == body[10:30]

    suffix = await client.get(url, headers={"Range": "bytes=-8"})
    assert suffix.status_code == 206
    assert suffix.headers["content-range"] == f"bytes {size - 8}-{size - 1}/{size}"
    assert suffix.content == body[-8:]

    bad = await client.get(url, headers={"Range": f"bytes={size}-"})
    assert bad.status_code == 416
    assert bad.headers["content-range"] == f"bytes */{size}"

    # Malformed ranges are ignored, not answered with 400 or 416.
    malformed = await client.get(url, headers={"Range": "bytes=abc"})
    assert malformed.status_code == 200
    assert malformed.content == body


async def test_media_head_returns_get_headers_without_a_body(
    client: AsyncClient, datasets: Path, monkeypatch: pytest.MonkeyPatch
,
    fake_store: FakeObjectStore,
) -> None:
    url, _ = await _media_target(client, datasets, fake_store)
    get = await client.get(url)
    assert get.status_code == 200

    async def refuse(self: FileResponse, scope: object, receive: object, send: object) -> None:
        raise AssertionError("HEAD must not run the FileResponse body")

    monkeypatch.setattr(FileResponse, "__call__", refuse)

    head = await client.head(url)
    assert head.status_code == 200
    assert head.content == b""
    assert head.headers["content-disposition"] == "inline"
    for name in (
        "accept-ranges",
        "content-length",
        "content-type",
        "last-modified",
        "content-disposition",
    ):
        assert head.headers[name] == get.headers[name], name


async def test_media_single_range_and_unsatisfiable(
    client: AsyncClient, datasets: Path
,
    fake_store: FakeObjectStore,
) -> None:
    url, body = await _media_target(client, datasets, fake_store)
    size = len(body)

    ranged = await client.get(url, headers={"Range": "bytes=0-3"})
    assert ranged.status_code == 206
    assert ranged.headers["content-range"] == f"bytes 0-3/{size}"
    assert ranged.headers["content-length"] == "4"
    assert ranged.content == body[:4]

    unsatisfiable = await client.get(url, headers={"Range": "bytes=999999999-"})
    assert unsatisfiable.status_code == 416
    assert unsatisfiable.headers["content-range"] == f"bytes */{size}"


async def test_media_if_range_uses_the_validator(
    client: AsyncClient, datasets: Path, fake_store: FakeObjectStore,
) -> None:
    url, body = await _media_target(client, datasets, fake_store)
    initial = await client.get(url)
    # Bucket responses carry Last-Modified, not an application ETag.
    assert "etag" not in initial.headers
    last_modified = initial.headers["last-modified"]

    matching = await client.get(
        url, headers={"Range": "bytes=0-3", "If-Range": last_modified}
    )
    assert matching.status_code == 206
    assert matching.content == body[:4]

    stale = await client.get(
        url, headers={"Range": "bytes=0-3", "If-Range": '"stale"'}
    )
    assert stale.status_code == 200
    assert stale.content == body


async def test_media_if_range_accepts_last_modified(
    client: AsyncClient, datasets: Path
,
    fake_store: FakeObjectStore,
) -> None:
    url, body = await _media_target(client, datasets, fake_store)
    last_modified = (await client.get(url)).headers["last-modified"]

    matching = await client.get(
        url, headers={"Range": "bytes=0-3", "If-Range": last_modified}
    )
    assert matching.status_code == 206
    assert matching.content == body[:4]

    stale = await client.get(
        url,
        headers={
            "Range": "bytes=0-3",
            "If-Range": "Thu, 01 Jan 1970 00:00:00 GMT",
        },
    )
    assert stale.status_code == 200
    assert stale.content == body


async def test_media_multi_range_returns_the_full_body(
    client: AsyncClient, datasets: Path
,
    fake_store: FakeObjectStore,
) -> None:
    url, body = await _media_target(client, datasets, fake_store)

    valid = await client.get(url, headers={"Range": "bytes=0-1,3-4"})
    assert valid.status_code == 200
    assert valid.headers["content-length"] == str(len(body))
    assert valid.content == body

    partially_unsatisfiable = await client.get(
        url, headers={"Range": "bytes=0-1,999999999-"}
    )
    assert partially_unsatisfiable.status_code == 200
    assert partially_unsatisfiable.content == body


async def test_media_oversized_range_digits_return_the_full_body(
    client: AsyncClient, datasets: Path
,
    fake_store: FakeObjectStore,
) -> None:
    """A 5000-digit Range must not reach int() (Python's digit cap -> 500)."""

    url, body = await _media_target(client, datasets, fake_store)
    huge = "9" * 5000

    for header in (f"bytes={huge}-", f"bytes=0-{huge}", f"bytes=-{huge}"):
        response = await client.get(url, headers={"Range": header})
        assert response.status_code == 200, header[:20]
        assert response.content == body

    # An 18-digit offset is still a real (unsatisfiable) range, not dropped.
    bounded = await client.get(url, headers={"Range": f"bytes={'9' * 18}-"})
    assert bounded.status_code == 416


async def test_media_rejects_wrong_episode_and_missing_source(
    client: AsyncClient, datasets: Path
,
    fake_store: FakeObjectStore,
) -> None:
    source_dir = make_bundle(datasets / "incoming" / "bundle", spec=True)
    show = await _show(client)
    episode = await _ingest(client, show["id"], source_dir)
    source_id = episode["sources"][0]["id"]

    other = (
        await client.post(
            f"/api/shows/{show['id']}/episodes",
            json={
                "title": "No media",
                "season_id": await _season_id(client, show["id"]),
            },
        )
    ).json()

    wrong_episode = await client.get(
        f"/api/episodes/{other['id']}/media/{source_id}"
    )
    assert wrong_episode.status_code == 404

    missing = await client.get(
        f"/api/episodes/{episode['id']}/media/{new_uuid7()}"
    )
    assert missing.status_code == 404


async def test_media_rejects_traversal(
    client: AsyncClient, uow: UnitOfWork, datasets: Path
,
    fake_store: FakeObjectStore,
) -> None:
    source_dir = make_bundle(datasets / "incoming" / "bundle", spec=True)
    show = await _show(client)
    episode = await _ingest(client, show["id"], source_dir)

    evil = await uow.repository(Source).add(
        Source(
            episode_id=UUID(str(episode["id"])),
            kind="angle",
            key="evil",
            path="../outside.mp4",
            sha256="",
        )
    )

    response = await client.get(
        f"/api/episodes/{episode['id']}/media/{evil.id}"
    )
    assert response.status_code == 422
    assert response.json()["code"] == "InvalidOperationError"


async def test_multipart_upload_route(client: AsyncClient, datasets: Path,
    fake_store: FakeObjectStore,
) -> None:
    source_dir = make_bundle(datasets / "incoming" / "bundle", spec=True)
    show = await _show(client)

    relatives: list[str] = []
    files: list[tuple[str, tuple[str, bytes, str]]] = []
    for path in sorted(source_dir.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(source_dir).as_posix()
        relatives.append(relative)
        files.append(
            ("files", (relative, path.read_bytes(), "application/octet-stream"))
        )

    response = await client.post(
        f"/api/shows/{show['id']}/episodes/upload",
        data={
            "title": "Uploaded Episode",
            "season_id": await _season_id(client, show["id"]),
            "paths": json.dumps(relatives),
        },
        files=files,
    )

    assert response.status_code == 201, response.text
    episode = response.json()
    assert episode["title"] == "Uploaded Episode"
    assert episode["status"] == "ready"
    assert len(episode["sources"]) == 4
    for source in episode["sources"]:
        assert f"datasets/{source['path']}" in fake_store.objects


async def test_multipart_upload_rejects_path_escape(
    client: AsyncClient, datasets: Path
,
    fake_store: FakeObjectStore,
) -> None:
    show = await _show(client, "Upload Escape Show")

    response = await client.post(
        f"/api/shows/{show['id']}/episodes/upload",
        data={
            "title": "Evil",
            "season_id": await _season_id(client, show["id"]),
            "paths": json.dumps(["../evil.mp4"]),
        },
        files=[("files", ("../evil.mp4", b"not media", "video/mp4"))],
    )

    assert response.status_code == 422
    assert response.json()["code"] == "InvalidOperationError"


async def test_ingest_route_rejects_source_path_for_managed_episode(
    client: AsyncClient, datasets: Path
,
    fake_store: FakeObjectStore,
) -> None:
    source_dir = make_bundle(datasets / "incoming" / "bundle", spec=True)
    show = await _show(client, "Reingest Show")

    created = await client.post(
        f"/api/shows/{show['id']}/episodes",
        json={
            "title": "Pending",
            "season_id": await _season_id(client, show["id"]),
        },
    )
    assert created.status_code == 201
    pending = created.json()
    assert pending["status"] == "pending"
    assert pending["sources"] == []

    # The bare server-path mode was removed: a managed episode can only be
    # re-ingested in place (it has no stored sources, so that fails too).
    ingested = await client.post(
        f"/api/episodes/{pending['id']}/ingest",
        json={"source_path": str(source_dir)},
    )
    assert ingested.status_code == 422, ingested.text

    missing_path = await client.post(
        f"/api/episodes/{pending['id']}/ingest", json={}
    )
    assert missing_path.status_code == 422


async def test_create_rejects_bare_source_path_and_unknown_keys(
    client: AsyncClient, datasets: Path
) -> None:
    show = await _show(client, "Bare Path Show")
    season_id = await _season_id(client, show["id"])

    bare = await client.post(
        f"/api/shows/{show['id']}/episodes",
        json={
            "title": "Bare",
            "season_id": season_id,
            "source_path": "shows/bare/episode-1",
        },
    )
    assert bare.status_code == 422

    legacy = await client.post(
        f"/api/shows/{show['id']}/episodes",
        json={
            "title": "Legacy",
            "season_id": season_id,
            "server_path": "shows/bare/episode-1",
        },
    )
    assert legacy.status_code == 422
