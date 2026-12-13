"""Editor session HTTP surface: capability token, virtual media and resources."""

from __future__ import annotations

import io
import json
import zipfile
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import quote
from uuid import UUID

import pytest
from httpx import AsyncClient, Response

from app.api.deps import (
    get_edit_bundle_service,
    get_edit_project_service,
    get_edit_session_service,
    get_edit_translation_service,
    get_job_queue,
    get_resource_service,
)
from app.api.schemas.errors import ErrorOut
from app.config import settings
from app.core.ids import new_uuid7
from app.media.storage import resolve_under
from app.models.episode import Episode
from app.models.show import Show
from app.models.show_resource import ShowResource
from app.models.source import Source
from app.repositories.unit_of_work import UnitOfWork
from app.services import edit_sessions as edit_sessions_module
from app.services.edit_bundles import EditBundleService
from app.services.edit_projects import EditProjectService
from app.services.edit_sessions import SESSIONS, EditSessionService
from app.services.edit_translation import EditTranslationService
from app.services.resources import ResourceService
from tests.factories import EpisodeFactory, ShowFactory
from tests.fakes import FakeJobQueue, FakeObjectStore
from tests.media_fixtures import make_font

WORKSPACE = "episodes/session-api"


@pytest.fixture(autouse=True)
def clean_sessions() -> AsyncIterator[None]:
    SESSIONS.clear()
    yield
    SESSIONS.clear()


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
def api_overrides(
    uow: UnitOfWork,
    queue: FakeJobQueue,
    datasets_dir: Path,
    resources_dir: Path,
    fake_store: FakeObjectStore,
) -> dict[Any, Any]:
    def override_sessions() -> EditSessionService:
        return EditSessionService(
            uow,
            datasets_dir=datasets_dir,
            resources_dir=resources_dir,
            datasets_store=fake_store,
            exports_store=fake_store,
            resources_store=fake_store,
        )

    return {
        get_job_queue: lambda: queue,
        get_edit_session_service: override_sessions,
        get_edit_project_service: lambda: EditProjectService(
            uow, store=fake_store, exports_store=fake_store
        ),
        get_edit_bundle_service: lambda: EditBundleService(
            uow,
            datasets_dir=datasets_dir,
            resources_dir=resources_dir,
            object_store=fake_store,
        ),
        get_edit_translation_service: lambda: EditTranslationService(
            uow,
            datasets_dir=datasets_dir,
            resources_dir=resources_dir,
            object_store=fake_store,
        ),
        get_resource_service: lambda: ResourceService(
            uow, resources_dir=resources_dir, store=fake_store
        ),
    }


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
        )
    )
    # The session service releases its read transaction before probing; a
    # pending insert would make that boundary raise.
    await uow.commit()
    return row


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


async def test_build_enqueues_filmcraft_build_job(
    client: AsyncClient, episode: Episode, queue: FakeJobQueue
) -> None:
    response = await client.post(f"/api/episodes/{episode.id}/edit/build")

    assert response.status_code == 202, response.text
    body = response.json()
    assert body["kind"] == "filmcraft_build"
    assert body["episode_id"] == str(episode.id)
    assert queue.enqueued[-1]["kind"] == "filmcraft_build"
    assert queue.enqueued[-1]["queue"] == "edit"
    assert queue.enqueued[-1]["params"] == {"episode_id": str(episode.id)}


async def test_build_for_missing_episode_is_404(client: AsyncClient) -> None:
    assert_error(
        await client.post(f"/api/episodes/{new_uuid7()}/edit/build"),
        404,
        "NotFoundError",
    )


async def test_session_payload_names_media_and_resources(
    client: AsyncClient,
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    resources_dir: Path,
    tmp_path: Path,

    fake_store: FakeObjectStore,
) -> None:
    await store_project(client, episode.id)
    await add_source(uow, datasets_dir, episode, fake=fake_store)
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

    fake_store: FakeObjectStore,
) -> None:
    await store_project(client, episode.id)
    relative = "media/cam0.mp4"
    (datasets_dir / relative).parent.mkdir(parents=True)
    (datasets_dir / relative).write_bytes(b"master")
    # Masters sessions HEAD the master object, so it must exist in the bucket
    # even though this test is only about the virtual name.
    fake_store.objects[f"datasets/{relative}"] = b"master"
    await uow.repository(Source).add(
        Source(
            episode_id=episode.id,
            kind="angle",
            # A row written outside the ingest sanitizer: the virtual name must
            # still be one plain segment with no traversal, drive or control.
            key="../..\\C:\\evil name\x1f",
            path=relative,
            sha256="",
        )
    )
    await uow.commit()

    payload = await create_session(client, episode.id)
    name = payload["media"][0]["name"]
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

    fake_store: FakeObjectStore,
) -> None:
    await store_project(client, episode.id)
    await add_source(uow, datasets_dir, episode, fake=fake_store)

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
    fake_store: FakeObjectStore,
) -> tuple[dict[str, Any], Source, UUID]:
    await store_project(client, episode.id)
    source = await add_source(uow, datasets_dir, episode, fake=fake_store)
    return await create_session(client, episode.id), source, episode.id


async def test_media_serves_the_master_with_range_and_head(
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
    assert full.content == b"master-bytes"
    assert full.headers["accept-ranges"] == "bytes"
    assert full.headers["cache-control"] == "no-store"
    assert full.headers["content-type"] == "video/mp4"
    # No response header ever spells a host path.
    assert str(datasets_dir) not in str(full.headers)

    partial = await client.get(url, headers={**headers, "Range": "bytes=0-4"})
    assert partial.status_code == 206
    assert partial.content == b"maste"
    assert partial.headers["content-range"] == "bytes 0-4/12"

    # A malformed range is ignored, never a bare-text 400.
    malformed = await client.get(url, headers={**headers, "Range": "bytes=5-3"})
    assert malformed.status_code == 200
    assert malformed.content == b"master-bytes"

    head = await client.head(url, headers={**headers, "Range": "bytes=999999-"})
    assert head.status_code == 200
    assert head.content == b""
    assert head.headers["content-length"] == str(len(b"master-bytes"))
    assert head.headers["accept-ranges"] == "bytes"
    assert head.headers["cache-control"] == "no-store"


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
    assert response.content == b"master-bytes"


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


@pytest.mark.parametrize("surface", ["media", "browser"])
async def test_an_expired_session_is_rejected(
    surface: str,
    client: AsyncClient,
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    monkeypatch: pytest.MonkeyPatch,

    fake_store: FakeObjectStore,
) -> None:
    """Both capability surfaces reject a session minted already expired."""

    source = await add_source(uow, datasets_dir, episode, fake=fake_store)
    if surface == "browser":
        master = (datasets_dir / "media" / f"{source.key}.mp4").resolve()
        await store_project_bytes(
            client,
            episode.id,
            canonical_browser_project([master], workspace=datasets_dir / WORKSPACE),
        )
    else:
        await store_project(client, episode.id)

    original_mint = edit_sessions_module.mint
    monkeypatch.setattr(
        edit_sessions_module,
        "mint",
        lambda episode_id: original_mint(episode_id, ttl_s=-60),
    )
    session = await create_session(client, episode.id)

    if surface == "browser":
        response = await client.get(
            project_url(episode.id),
            params={"browser": 1, "token": session["token"]},
        )
    else:
        response = await client.get(
            session["media"][0]["url"], headers=token_headers(session["token"])
        )
    assert_error(response, 401, "UnauthorizedError")


async def test_media_token_is_bound_to_its_episode(
    client: AsyncClient,
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,

    fake_store: FakeObjectStore,
) -> None:
    await store_project(client, episode.id)
    await add_source(uow, datasets_dir, episode, fake=fake_store)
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
    fake_store: FakeObjectStore,
    tmp_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], bytes]:
    await store_project(client, episode.id)
    await add_source(uow, datasets_dir, episode, fake=fake_store)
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
    fake_store: FakeObjectStore,
) -> tuple[dict[str, Any], Source, Path]:
    source = await add_source(uow, datasets_dir, episode, fake=fake_store)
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
    tmp_path: Path,

    fake_store: FakeObjectStore,
) -> None:
    """Brand/end-card/SFX media come from show resources, not sources."""

    source = await add_source(uow, datasets_dir, episode, fake=fake_store)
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
    tmp_path: Path,

    fake_store: FakeObjectStore,
) -> None:
    """A source and a resource with the same stem/suffix stay distinct."""

    await add_source(
        uow, datasets_dir, episode, key="Headline", suffix=".ttf", fake=fake_store
    )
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
    names = [entry["name"] for entry in (*session["media"], *session["resources"])]
    assert len(names) == len(set(names))

    # Both names stay routable under the one session token.
    headers = token_headers(session["token"])
    assert (await client.get(session["media"][0]["url"], headers=headers)).status_code == 200
    assert (
        await client.get(session["resources"][0]["url"], headers=headers)
    ).status_code == 200


# ------------------------------------------------------------- master media


async def test_a_session_lists_each_master_and_never_queues_a_job(
    client: AsyncClient,
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    queue: FakeJobQueue,

    fake_store: FakeObjectStore,
) -> None:
    """Opening the editor streams the master; no encode is ever queued."""

    await store_project(client, episode.id)
    await add_source(uow, datasets_dir, episode, fake=fake_store)

    payload = await create_session(client, episode.id)

    (media,) = payload["media"]
    assert media["kind"] == "angle"
    assert media["name"].startswith("ds-")
    assert media["name"].endswith("-1-cam0.mp4")
    # The master's own size is the browser's cost, stated up front.
    assert media["size_bytes"] == len(b"master-bytes")
    assert queue.enqueued == []

    served = await client.get(media["url"], headers=token_headers(payload["token"]))
    assert served.status_code == 200
    assert served.content == b"master-bytes"
    assert served.headers["cache-control"] == "no-store"


async def test_a_missing_master_is_a_404_not_a_job(
    client: AsyncClient,
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    queue: FakeJobQueue,

    fake_store: FakeObjectStore,
) -> None:
    """A master that is gone cannot be fixed by encoding: no 409, no job."""

    await store_project(client, episode.id)
    await add_source(uow, datasets_dir, episode, fake=fake_store)
    fake_store.objects.pop("datasets/media/cam0.mp4")

    response = await client.post(session_url(episode.id))

    assert_error(response, 404, "NotFoundError")
    assert queue.enqueued == []


async def test_one_entry_per_physical_master_with_its_mics_bound_to_it(
    client: AsyncClient,
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    queue: FakeJobQueue,

    fake_store: FakeObjectStore,
) -> None:
    """The mic rows inside one container share its master: listed once."""

    angle = await add_source(
        uow, datasets_dir, episode, key="cam0", fake=fake_store
    )
    # Three microphone "sources" embedded in the same MOV: each is its own
    # row and stream, but the physical file is the angle's.
    for stream_index, key in enumerate(("mic1", "mic2", "mic3"), start=2):
        await uow.repository(Source).add(
            Source(
                episode_id=episode.id,
                kind="mic",
                key=key,
                path=angle.path,
                stream_index=stream_index,
                sha256="",
            )
        )
    await uow.commit()
    master = (datasets_dir / angle.path).resolve()
    # A stored build lists one media item per logical source, all naming the
    # one shared container.
    await store_project_bytes(
        client,
        episode.id,
        canonical_browser_project([master, master, master, master], workspace=master.parent),
    )

    payload = await create_session(client, episode.id)

    (media,) = payload["media"]
    assert media["size_bytes"] == len(b"master-bytes")
    assert queue.enqueued == []
    # Every item's master path still resolves - to the single session name.
    document = await browser_project(client, episode, payload)
    paths = {
        document["project"]["items"][str(index)]["kind"]["Media"]["media"]["File"]["path"]
        for index in range(1, 5)
    }
    assert paths == {f"/files/{media['name']}"}


async def test_media_names_follow_the_master_file(
    client: AsyncClient,
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,

    fake_store: FakeObjectStore,
) -> None:
    """The virtual name carries the master's own stem and suffix."""

    await store_project(client, episode.id)
    await add_source(
        uow, datasets_dir, episode, key="cam0", suffix=".mov", fake=fake_store
    )

    payload = await create_session(client, episode.id)

    (media,) = payload["media"]
    assert media["name"].endswith("-1-cam0.mov")
    assert media["url"] == f"/api/episodes/{episode.id}/edit/media/{media['name']}"
    served = await client.get(media["url"], headers=token_headers(payload["token"]))
    assert served.status_code == 200
    assert served.headers["content-type"] == "video/quicktime"


# ------------------------------------------------------------ desktop bundle


@pytest.fixture
async def bundle_ready(
    client: AsyncClient,
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    resources_dir: Path,
    fake_store: FakeObjectStore,
    tmp_path: Path,
) -> tuple[dict[str, Any], Episode, bytes, bytes]:
    """A session whose head project opens one master and one show resource."""

    source = await add_source(uow, datasets_dir, episode, fake=fake_store)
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
    return session, episode, b"master-bytes", font.read_bytes()


def bundle_url(episode_id: object) -> str:
    return f"/api/episodes/{episode_id}/edit/bundle"


def bundle_download_url(episode_id: object) -> str:
    return f"/api/episodes/{episode_id}/edit/bundle/download"


async def test_a_desktop_bundle_states_its_size_then_serves_the_archive(
    client: AsyncClient,
    bundle_ready: tuple[dict[str, Any], Episode, bytes, bytes],
) -> None:
    session, episode, _, _ = bundle_ready
    headers = token_headers(session["token"])

    info = await client.get(bundle_url(episode.id), headers=headers)

    assert info.status_code == 200, info.text
    bundle = info.json()
    assert bundle["url"] == bundle_download_url(episode.id)
    assert bundle["files"] == 2
    assert bundle["archive_name"].endswith("-r1-desktop.zip")
    # The size hint, the archive name and the URL never carry the capability.
    assert_not_spelled(info.text, session["token"])

    download = await client.get(bundle["url"], headers=headers)

    assert download.status_code == 200, download.text
    assert download.headers["content-type"] == "application/zip"
    disposition = download.headers["content-disposition"]
    assert disposition.startswith("attachment;")
    assert bundle["archive_name"] in disposition
    assert download.headers["cache-control"] == "no-store"
    archive = zipfile.ZipFile(io.BytesIO(download.content))
    assert archive.testzip() is None
    # What the operator was told is exactly what the archive holds.
    assert bundle["size_bytes"] == sum(
        member.file_size for member in archive.infolist()
    )


async def test_the_bundle_layout_matches_the_session_files(
    client: AsyncClient,
    bundle_ready: tuple[dict[str, Any], Episode, bytes, bytes],
    datasets_dir: Path,
    resources_dir: Path,
) -> None:
    session, episode, master_bytes, font_bytes = bundle_ready
    media_name = session["media"][0]["name"]
    resource_name = session["resources"][0]["name"]

    response = await client.get(
        bundle_download_url(episode.id), headers=token_headers(session["token"])
    )

    assert response.status_code == 200, response.text
    archive = zipfile.ZipFile(io.BytesIO(response.content))
    names = archive.namelist()
    project_name = names[0]
    assert project_name.endswith("-r1.fcproj")
    assert names == [
        project_name,
        f"files/{media_name}",
        f"files/{resource_name}",
    ]
    assert archive.read(f"files/{media_name}") == master_bytes
    assert archive.read(f"files/{resource_name}") == font_bytes

    project = json.loads(archive.read(project_name))
    # A desktop build opens a stored relative path from the project's folder,
    # so the project names files/<name> beside itself, never a host path.
    for index, name in ((1, media_name), (2, resource_name)):
        media = project["project"]["items"][str(index)]["kind"]["Media"]["media"]
        assert media["File"]["path"] == f"files/{name}"
    assert "saved_media_paths" not in project["project"]
    text = archive.read(project_name).decode("utf-8")
    for hidden in (str(datasets_dir), str(resources_dir), session["token"]):
        assert_not_spelled(text, hidden)


async def test_the_bundle_leaves_out_a_master_the_project_never_opens(
    client: AsyncClient,
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    fake_store: FakeObjectStore,
) -> None:
    source = await add_source(uow, datasets_dir, episode, fake=fake_store)
    master = (datasets_dir / "media" / f"{source.key}.mp4").resolve()
    await store_project_bytes(
        client,
        episode.id,
        canonical_browser_project([master], workspace=datasets_dir / WORKSPACE),
    )
    await add_source(
        uow,
        datasets_dir,
        episode,
        key="unused",
        suffix=".mov",
        content=b"unused-master",
        fake=fake_store,
    )
    session = await create_session(client, episode.id)
    assert len(session["media"]) == 2

    info = await client.get(
        bundle_url(episode.id), headers=token_headers(session["token"])
    )
    assert info.status_code == 200, info.text
    assert info.json()["files"] == 1

    response = await client.get(
        bundle_download_url(episode.id),
        headers=token_headers(session["token"]),
    )
    archive = zipfile.ZipFile(io.BytesIO(response.content))
    assert archive.namelist() == [
        archive.namelist()[0],
        f"files/{session['media'][0]['name']}",
    ]


async def test_a_missing_master_is_the_error_envelope_before_streaming(
    client: AsyncClient,
    bundle_ready: tuple[dict[str, Any], Episode, bytes, bytes],
    fake_store: FakeObjectStore,
) -> None:
    session, episode, _, _ = bundle_ready
    fake_store.objects.pop("datasets/media/cam0.mp4")
    headers = token_headers(session["token"])

    download = await client.get(bundle_download_url(episode.id), headers=headers)

    assert_error(download, 404, "NotFoundError")
    info = await client.get(bundle_url(episode.id), headers=headers)
    assert_error(info, 404, "NotFoundError")


@pytest.mark.parametrize("headers", [{}, {"X-Dossier-Edit-Token": "tampered"}])
async def test_the_bundle_requires_a_valid_session_token(
    client: AsyncClient,
    bundle_ready: tuple[dict[str, Any], Episode, bytes, bytes],
    headers: dict[str, str],
) -> None:
    _, episode, _, _ = bundle_ready

    for url in (bundle_url(episode.id), bundle_download_url(episode.id)):
        assert_error(await client.get(url, headers=headers), 401, "UnauthorizedError")


async def test_the_bundle_token_is_bound_to_its_episode(
    client: AsyncClient,
    uow: UnitOfWork,
    bundle_ready: tuple[dict[str, Any], Episode, bytes, bytes],
) -> None:
    session, episode, _, _ = bundle_ready
    other = await uow.repository(Episode).add(
        EpisodeFactory.build(show_id=episode.show_id, workspace="episodes/other")
    )
    await uow.commit()

    response = await client.get(
        bundle_download_url(other.id),
        headers=token_headers(session["token"]),
    )

    assert_error(response, 401, "UnauthorizedError")


async def test_the_bundle_accepts_the_query_token(
    client: AsyncClient,
    bundle_ready: tuple[dict[str, Any], Episode, bytes, bytes],
) -> None:
    session, episode, _, _ = bundle_ready

    response = await client.get(
        bundle_download_url(episode.id), params={"token": session["token"]}
    )

    assert response.status_code == 200
    assert zipfile.ZipFile(io.BytesIO(response.content)).testzip() is None


async def test_a_moved_head_refuses_the_bundle(
    client: AsyncClient,
    bundle_ready: tuple[dict[str, Any], Episode, bytes, bytes],
) -> None:
    session, episode, _, _ = bundle_ready
    advanced = await client.put(
        f"/api/episodes/{episode.id}/edit/project",
        content=project_bytes(project={"items": {}, "name": "new head"}),
        headers={"If-Match": '"rev-1"'},
    )
    assert advanced.status_code == 200, advanced.text
    headers = token_headers(session["token"])

    for url in (bundle_url(episode.id), bundle_download_url(episode.id)):
        assert_error(await client.get(url, headers=headers), 409, "ConflictError")


async def test_a_bundle_head_reports_the_size_without_building_the_archive(
    client: AsyncClient,
    bundle_ready: tuple[dict[str, Any], Episode, bytes, bytes],
) -> None:
    session, episode, _, _ = bundle_ready
    headers = token_headers(session["token"])
    info = await client.get(bundle_url(episode.id), headers=headers)
    assert info.status_code == 200, info.text

    head = await client.head(bundle_download_url(episode.id), headers=headers)

    assert head.status_code == 200
    assert head.content == b""
    assert head.headers["x-dossier-bundle-bytes"] == str(info.json()["size_bytes"])
    assert head.headers["content-type"] == "application/zip"
    # No body is sent, so no Content-Length describes one.
    assert "content-length" not in head.headers


async def test_the_bundle_project_round_trips_through_the_save_route(
    client: AsyncClient,
    bundle_ready: tuple[dict[str, Any], Episode, bytes, bytes],
) -> None:
    """A desktop edit re-uploads the bundle's own .fcproj as a new revision."""

    session, episode, _, _ = bundle_ready
    media_name = session["media"][0]["name"]
    resource_name = session["resources"][0]["name"]
    download = await client.get(
        bundle_download_url(episode.id), headers=token_headers(session["token"])
    )
    assert download.status_code == 200, download.text
    archive = zipfile.ZipFile(io.BytesIO(download.content))
    project_name = archive.namelist()[0]
    document = json.loads(archive.read(project_name))
    document["project"]["name"] = "Edited on the desktop"
    # A desktop save writes the media's location on the operator's machine
    # beside each relative path, and records what it read of the file there.
    operator = "C:/Users/op/Downloads/episode-r1"
    document["project"]["saved_media_paths"] = {
        "1": {"media": f"{operator}/files/{media_name}"},
        "2": {"media": f"{operator}/files/{resource_name}"},
    }
    for index, name in ((1, media_name), (2, resource_name)):
        media = document["project"]["items"][str(index)]["kind"]["Media"]["media"]
        media["last_read"] = {"file": f"{operator}/files/{name}", "stamp": "0x1"}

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

    # The canonical store holds the host paths again, restored from the base.
    base = json.loads(
        (
            await client.get(
                f"/api/episodes/{episode.id}/edit/revisions/1"
            )
        ).content
    )
    canonical = (await client.get(project_url(episode.id))).json()
    assert canonical["project"]["name"] == "Edited on the desktop"
    assert canonical["project"]["saved_media_paths"] == (
        base["project"]["saved_media_paths"]
    )
    for key in ("1", "2"):
        assert canonical["project"]["items"][key]["kind"]["Media"]["media"] == (
            base["project"]["items"][key]["kind"]["Media"]["media"]
        )

    # A session opened on the new revision resolves every item again, so the
    # browser editor, render and export all see the media.
    fresh = await create_session(client, episode.id)
    assert fresh["base_revision"] == 2
    fetched = await client.get(
        project_url(episode.id),
        params={"browser": 1, "token": fresh["token"]},
    )
    assert fetched.status_code == 200, fetched.text
    reopened = fetched.json()
    expected = {
        "1": f"/files/{fresh['media'][0]['name']}",
        "2": f"/files/{fresh['resources'][0]['name']}",
    }
    for key, path in expected.items():
        assert reopened["project"]["items"][key]["kind"]["Media"]["media"]["File"][
            "path"
        ] == path


async def test_a_desktop_reupload_after_the_session_is_gone_says_to_reopen(
    client: AsyncClient,
    bundle_ready: tuple[dict[str, Any], Episode, bytes, bytes],
) -> None:
    """A restart or TTL expiry cannot authenticate an old bundle; say so."""

    session, episode, _, _ = bundle_ready
    download = await client.get(
        bundle_download_url(episode.id), headers=token_headers(session["token"])
    )
    archive = zipfile.ZipFile(io.BytesIO(download.content))
    document = archive.read(archive.namelist()[0])
    SESSIONS.clear()  # a restart drops the process-local session

    response = await client.put(
        project_url(episode.id),
        params={"browser": 1, "token": session["token"]},
        headers={"If-Match": '"rev-1"'},
        content=document,
    )

    error = assert_error(response, 401, "UnauthorizedError")
    assert "reopen the episode" in error.detail
