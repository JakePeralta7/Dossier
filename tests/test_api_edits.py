"""Edit project HTTP surface: head bytes, CAS saves, revisions and exports."""

from __future__ import annotations

import hashlib
import json
from collections.abc import AsyncIterator
from pathlib import Path
from urllib.parse import quote
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient, Response

from app.api.deps import (
    get_edit_project_service,
    get_edit_session_service,
    get_edit_translation_service,
    get_uow,
)
from app.api.schemas.errors import ErrorOut
from app.config import settings
from app.core.ids import new_uuid7
from app.main import app
from app.models.episode import Episode
from app.models.show import Show
from app.repositories.unit_of_work import UnitOfWork
from app.services.edit_projects import EditProjectService
from app.services.edit_sessions import EditSessionService
from app.services.edit_translation import EditTranslationService
from app.services.paths import export_marker_key, export_media_key
from tests.factories import EpisodeFactory, ShowFactory
from tests.fakes import FakeObjectStore

WORKSPACE = "episodes/edit-api"


def project_bytes(**overrides: object) -> bytes:
    payload: dict[str, object] = {
        "format": "filmcraft",
        "schema_version": 19,
        "items": {},
    }
    payload.update(overrides)
    return json.dumps(payload).encode("utf-8")


def url(episode_id: object, suffix: str = "") -> str:
    return f"/api/episodes/{episode_id}/edit{suffix}"


def encoded(name: str) -> str:
    """Percent-encode a path parameter, forcing dots so ``..`` stays one segment."""

    return quote(name, safe="").replace(".", "%2E")


def assert_error(response: Response, status: int, code: str | None = None) -> ErrorOut:
    assert response.status_code == status, response.text
    error = ErrorOut.model_validate(response.json())
    if code is not None:
        assert error.code == code
    return error


@pytest.fixture
def fake_store() -> FakeObjectStore:
    return FakeObjectStore()


def _seed_export(
    fake: FakeObjectStore,
    episode_id: object,
    revision: int,
    name: str,
    payload: bytes,
    *,
    marker: bool = True,
) -> None:
    generation = uuid4().hex
    fake.objects[export_media_key(episode_id, revision, name, generation)] = payload
    if marker:
        fake.objects[export_marker_key(episode_id, revision, name)] = json.dumps(
            {
                "generation": generation,
                "size_bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        ).encode("utf-8")


@pytest.fixture
async def client(
    uow: UnitOfWork, fake_store: FakeObjectStore
) -> AsyncIterator[AsyncClient]:
    async def override_uow() -> AsyncIterator[UnitOfWork]:
        yield uow

    app.dependency_overrides[get_uow] = override_uow
    app.dependency_overrides[get_edit_project_service] = lambda: EditProjectService(
        uow, store=fake_store, exports_store=fake_store
    )
    app.dependency_overrides[get_edit_translation_service] = lambda: (
        EditTranslationService(uow, object_store=fake_store)
    )
    app.dependency_overrides[get_edit_session_service] = lambda: EditSessionService(
        uow,
        datasets_store=fake_store,
        exports_store=fake_store,
        resources_store=fake_store,
    )
    transport = ASGITransport(app=app)
    try:
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            yield client
    finally:
        app.dependency_overrides.clear()


@pytest.fixture
def datasets_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "datasets"
    monkeypatch.setattr(settings, "datasets_dir", root)
    return root


@pytest.fixture
def exports_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "exports"
    monkeypatch.setattr(settings, "exports_dir", root)
    return root


@pytest.fixture
async def episode(uow: UnitOfWork) -> Episode:
    show = await uow.repository(Show).add(ShowFactory.build())
    row = await uow.repository(Episode).add(
        EpisodeFactory.build(show_id=show.id, workspace=WORKSPACE)
    )
    await uow.commit()
    # Detach: a service rollback expires attached instances.
    uow.session.expunge(show)
    uow.session.expunge(row)
    return row


async def put(
    client: AsyncClient,
    episode_id: object,
    body: bytes,
    *,
    if_match: str | bytes | None = None,
    headers: dict[str, str | bytes] | None = None,
) -> Response:
    request_headers: dict[str, str | bytes] = dict(headers or {})
    if if_match is not None:
        request_headers["If-Match"] = if_match
    return await client.put(
        url(episode_id, "/project"), content=body, headers=request_headers
    )


# --------------------------------------------------------------- project GET/PUT


async def test_first_put_then_get_returns_the_exact_bytes(
    client: AsyncClient, episode: Episode
) -> None:
    body = project_bytes(marker="first")

    created = await put(client, episode.id, body)
    assert created.status_code == 200, created.text
    row = created.json()
    assert row["revision"] == 1
    assert row["source"] == "web"
    assert row["base_revision"] is None
    assert row["schema_version"] == 19
    assert row["sha256"] == hashlib.sha256(body).hexdigest()
    assert row["size_bytes"] == len(body)
    assert row["created_at"]
    # The storage path is metadata only: it never reaches the client.
    assert "path" not in row

    fetched = await client.get(url(episode.id, "/project"))
    assert fetched.status_code == 200
    assert fetched.content == body
    assert fetched.headers["etag"] == '"rev-1"'
    assert fetched.headers["x-dossier-revision"] == "1"
    assert fetched.headers["content-type"] == "application/octet-stream"
    assert fetched.headers["cache-control"] == "no-store"


async def test_second_put_with_the_head_etag_creates_revision_two(
    client: AsyncClient, episode: Episode
) -> None:
    await put(client, episode.id, project_bytes(marker="one"))
    second = project_bytes(marker="two")

    response = await put(client, episode.id, second, if_match='"rev-1"')
    assert response.status_code == 200, response.text
    row = response.json()
    assert row["revision"] == 2
    assert row["source"] == "web"
    assert row["base_revision"] == 1

    fetched = await client.get(url(episode.id, "/project"))
    assert fetched.content == second
    assert fetched.headers["etag"] == '"rev-2"'
    assert fetched.headers["x-dossier-revision"] == "2"


async def test_stale_if_match_is_409_and_writes_nothing(
    client: AsyncClient, episode: Episode
) -> None:
    await put(client, episode.id, project_bytes(marker="one"))
    await put(client, episode.id, project_bytes(marker="two"), if_match='"rev-1"')

    stale = await put(
        client, episode.id, project_bytes(marker="stale"), if_match='"rev-1"'
    )
    assert_error(stale, 409, "ConflictError")

    listed = await client.get(url(episode.id, "/revisions"))
    assert [item["revision"] for item in listed.json()["items"]] == [2, 1]
    assert listed.json()["total"] == 2
    head = await client.get(url(episode.id, "/project"))
    assert head.headers["etag"] == '"rev-2"'


async def test_missing_if_match_after_the_first_save_is_428(
    client: AsyncClient, episode: Episode
) -> None:
    await put(client, episode.id, project_bytes())

    blind = await put(client, episode.id, project_bytes(marker="blind"))
    assert_error(blind, 428, "HTTPError")


async def test_base_revision_header_is_accepted(
    client: AsyncClient, episode: Episode
) -> None:
    await put(client, episode.id, project_bytes())

    response = await put(
        client,
        episode.id,
        project_bytes(marker="header"),
        headers={"X-Dossier-Base-Revision": "1"},
    )
    assert response.status_code == 200, response.text
    assert response.json()["revision"] == 2
    assert response.json()["base_revision"] == 1

    # str.isdigit() accepts superscript two; the parser must not. (Sent as
    # latin-1 bytes, exactly as a client would put them on the wire.)
    unicode_header = await put(
        client,
        episode.id,
        project_bytes(marker="unicode"),
        headers={"X-Dossier-Base-Revision": "²".encode("latin-1")},
    )
    assert_error(unicode_header, 422)


@pytest.mark.parametrize(
    "value",
    [
        "rev-1",
        '"rev-1", "rev-2"',
        'W/"rev-1"',
        '"rev-abc"',
        '"rev-0"',
        '"rev-01"',
        "*",
        "",
        # str.isdigit() accepts superscript two; the parser must not. Sent as
        # latin-1 bytes, exactly as a client would put them on the wire.
        pytest.param('"rev-²"'.encode("latin-1"), id="non-ascii-digit"),
        pytest.param('"rev-' + "1" * 5000 + '"', id="5000-digits"),
    ],
)
async def test_malformed_if_match_is_422(
    client: AsyncClient, episode: Episode, value: str | bytes
) -> None:
    await put(client, episode.id, project_bytes())

    response = await put(client, episode.id, project_bytes(), if_match=value)
    assert_error(response, 422)
    head = await client.get(url(episode.id, "/project"))
    assert head.headers["etag"] == '"rev-1"'


async def test_unknown_episode_is_404(client: AsyncClient) -> None:
    missing = new_uuid7()
    assert_error(
        await client.get(url(missing, "/project")), 404, "NotFoundError"
    )
    assert_error(
        await client.get(url(missing, "/revisions")), 404, "NotFoundError"
    )
    assert_error(
        await client.get(url(missing, "/revisions/1")), 404, "NotFoundError"
    )
    assert_error(
        await put(client, missing, project_bytes()), 404, "NotFoundError"
    )
    assert_error(
        await client.get(url(missing, "/exports/1/clip.mp4")), 404, "NotFoundError"
    )


async def test_no_project_is_404_for_the_head_and_unknown_revision(
    client: AsyncClient, episode: Episode
) -> None:
    assert_error(
        await client.get(url(episode.id, "/project")), 404, "NotFoundError"
    )
    assert_error(
        await client.get(url(episode.id, "/revisions/1")), 404, "NotFoundError"
    )

    listed = await client.get(url(episode.id, "/revisions"))
    assert listed.status_code == 200
    assert listed.json() == {"items": [], "total": 0, "limit": 50, "offset": 0}


async def test_browser_mode_requires_a_session(
    client: AsyncClient, episode: Episode
) -> None:
    """The browser project is a capability view: no token, no bytes."""

    missing = await client.get(url(episode.id, "/project"), params={"browser": 1})
    assert_error(missing, 401, "UnauthorizedError")
    tampered = await client.get(
        url(episode.id, "/project"), params={"browser": 1, "token": "tampered"}
    )
    assert_error(tampered, 401, "UnauthorizedError")


async def test_browser_put_without_a_token_is_401_and_writes_nothing(
    client: AsyncClient, episode: Episode
) -> None:
    response = await client.put(
        url(episode.id, "/project"),
        params={"browser": 1},
        content=project_bytes(),
    )
    assert_error(response, 401, "UnauthorizedError")
    assert_error(await client.get(url(episode.id, "/project")), 404)


async def test_unknown_revision_is_404(client: AsyncClient, episode: Episode) -> None:
    await put(client, episode.id, project_bytes())
    assert_error(
        await client.get(url(episode.id, "/revisions/2")), 404, "NotFoundError"
    )


async def test_oversized_declared_body_is_413(
    client: AsyncClient,
    episode: Episode,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "edit_max_project_bytes", 64)

    response = await put(client, episode.id, b"x" * 65)
    assert_error(response, 413, "PayloadTooLargeError")
    assert_error(await client.get(url(episode.id, "/project")), 404)


async def test_absurdly_long_content_length_is_413(
    client: AsyncClient, episode: Episode
) -> None:
    response = await client.put(
        url(episode.id, "/project"),
        content=b"{}",
        headers={"Content-Length": "1" * 5000},
    )
    assert_error(response, 413, "PayloadTooLargeError")
    assert_error(await client.get(url(episode.id, "/project")), 404)


async def test_client_disconnect_during_the_put_body_is_a_quiet_400(
    client: AsyncClient, episode: Episode
) -> None:
    """A disconnect mid-body, driven through the real ASGI transport."""

    sent: list[dict[str, object]] = []
    calls = {"count": 0}

    async def receive() -> dict[str, object]:
        calls["count"] += 1
        if calls["count"] == 1:
            return {"type": "http.request", "body": b"{}", "more_body": True}
        return {"type": "http.disconnect"}

    async def send(message: dict[str, object]) -> None:
        sent.append(message)

    await app(
        {
            "type": "http",
            "http_version": "1.1",
            "method": "PUT",
            "path": url(episode.id, "/project"),
            "query_string": b"",
            "headers": [(b"host", b"test")],
            "client": ("testclient", 50000),
            "server": ("testserver", 80),
        },
        receive,
        send,
    )

    start = next(m for m in sent if m["type"] == "http.response.start")
    assert start["status"] == 400
    body_message = next(m for m in sent if m["type"] == "http.response.body")
    assert ErrorOut.model_validate_json(body_message.get("body", b"")).code == (
        "HTTPError"
    )
    assert_error(await client.get(url(episode.id, "/project")), 404)


async def test_oversized_streamed_body_stops_at_the_cap(
    client: AsyncClient,
    episode: Episode,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "edit_max_project_bytes", 64)

    async def body() -> AsyncIterator[bytes]:
        for _ in range(100):
            yield b"x" * 16

    # No Content-Length: the cap must hold while the stream arrives.
    response = await client.put(url(episode.id, "/project"), content=body())
    assert_error(response, 413, "PayloadTooLargeError")
    assert_error(await client.get(url(episode.id, "/project")), 404)


@pytest.mark.parametrize(
    "body",
    [
        b"",
        b"not json",
        b"[]",
        json.dumps({"schema_version": 19}).encode(),
        json.dumps({"format": "", "schema_version": 19}).encode(),
        json.dumps({"format": "filmcraft"}).encode(),
        json.dumps({"format": "filmcraft", "schema_version": 18}).encode(),
    ],
)
async def test_invalid_project_content_is_422(
    client: AsyncClient, episode: Episode, body: bytes
) -> None:
    response = await put(client, episode.id, body)
    assert_error(response, 422, "InvalidOperationError")
    assert_error(await client.get(url(episode.id, "/project")), 404)


# --------------------------------------------------------------- revisions list


async def test_revision_list_is_newest_first_and_paginated(
    client: AsyncClient, episode: Episode
) -> None:
    await put(client, episode.id, project_bytes(marker="one"))
    await put(client, episode.id, project_bytes(marker="two"), if_match='"rev-1"')
    await put(client, episode.id, project_bytes(marker="three"), if_match='"rev-2"')

    first = await client.get(url(episode.id, "/revisions"), params={"limit": 2})
    assert first.status_code == 200
    data = first.json()
    assert data["total"] == 3
    assert data["limit"] == 2
    assert data["offset"] == 0
    assert [item["revision"] for item in data["items"]] == [3, 2]
    assert all("path" not in item for item in data["items"])
    assert all(item["source"] == "web" for item in data["items"])
    assert data["items"][0]["base_revision"] == 2
    assert data["items"][1]["base_revision"] == 1

    second = await client.get(
        url(episode.id, "/revisions"), params={"limit": 2, "offset": 2}
    )
    assert [item["revision"] for item in second.json()["items"]] == [1]
    assert second.json()["total"] == 3


async def test_revision_bytes_match_the_stored_revision(
    client: AsyncClient, episode: Episode
) -> None:
    first = project_bytes(marker="one")
    second = project_bytes(marker="two")
    await put(client, episode.id, first)
    await put(client, episode.id, second, if_match='"rev-1"')

    response = await client.get(url(episode.id, "/revisions/1"))
    assert response.status_code == 200
    assert response.content == first
    assert response.headers["etag"] == '"rev-1"'
    assert response.headers["x-dossier-revision"] == "1"
    assert response.headers["cache-control"] == "no-store"


# --------------------------------------------------------------- exports


async def test_export_download_bytes_range_and_attachment(
    client: AsyncClient, episode: Episode, exports_dir: Path, fake_store: FakeObjectStore
) -> None:
    await put(client, episode.id, project_bytes())
    payload = b"0123456789" * 10
    _seed_export(fake_store, episode.id, 1, "rough-cut.mp4", payload)
    export_url = url(episode.id, "/exports/1/rough-cut.mp4")

    full = await client.get(export_url)
    assert full.status_code == 200
    assert full.content == payload
    assert full.headers["accept-ranges"] == "bytes"
    assert full.headers["content-disposition"].startswith("attachment")
    assert "rough-cut.mp4" in full.headers["content-disposition"]

    partial = await client.get(export_url, headers={"Range": "bytes=10-19"})
    assert partial.status_code == 206
    assert partial.content == payload[10:20]
    assert partial.headers["content-range"] == f"bytes 10-19/{len(payload)}"

    # A malformed range is ignored, never a bare-text 400.
    ignored = await client.get(export_url, headers={"Range": "bytes=5-3"})
    assert ignored.status_code == 200
    assert ignored.content == payload

    unsatisfiable = await client.get(
        export_url, headers={"Range": f"bytes={len(payload)}-"}
    )
    assert unsatisfiable.status_code == 416
    assert unsatisfiable.headers["content-range"] == f"bytes */{len(payload)}"
    assert ErrorOut.model_validate(unsatisfiable.json()).code == "RangeNotSatisfiable"


async def test_export_media_without_a_sidecar_is_invisible(
    client: AsyncClient, episode: Episode, exports_dir: Path, fake_store: FakeObjectStore
) -> None:
    """Phase 3 §2 tightening: the sidecar is the publish marker."""

    await put(client, episode.id, project_bytes())
    export_url = url(episode.id, "/exports/1/unmarked.mp4")

    assert_error(await client.get(export_url), 404, "NotFoundError")

    _seed_export(fake_store, episode.id, 1, "unmarked.mp4", b"payload")
    visible = await client.get(export_url)
    assert visible.status_code == 200
    assert visible.content == b"payload"


@pytest.mark.parametrize(
    "name",
    [
        "..",
        ".",
        "a/b",
        "a\\b",
        "C:\\windows\\win.ini",
        "/etc/passwd",
        "clip.mp4:ads",
        "with\x00nul",
        "with\x7fdel",
    ],
)
async def test_export_names_cannot_escape(
    client: AsyncClient,
    episode: Episode,
    exports_dir: Path,
    fake_store: FakeObjectStore,
    name: str,
) -> None:
    await put(client, episode.id, project_bytes())
    _seed_export(fake_store, episode.id, 1, "clip.mp4", b"safe")

    response = await client.get(url(episode.id, f"/exports/1/{encoded(name)}"))
    assert_error(response, 404)
    # The server's export root is never named back to the client.
    assert str(exports_dir) not in response.text


async def test_export_unknown_revision_or_file_is_404(
    client: AsyncClient, episode: Episode, exports_dir: Path, fake_store: FakeObjectStore
) -> None:
    await put(client, episode.id, project_bytes())
    _seed_export(fake_store, episode.id, 1, "present.mp4", b"data")

    assert_error(
        await client.get(url(episode.id, "/exports/1/missing.mp4")),
        404,
        "NotFoundError",
    )
    # Objects for a revision the database does not know stay hidden.
    _seed_export(fake_store, episode.id, 2, "present.mp4", b"stray")
    assert_error(
        await client.get(url(episode.id, "/exports/2/present.mp4")),
        404,
        "NotFoundError",
    )
    # A marker without its media object is not a downloadable file.
    gen = uuid4().hex
    fake_store.objects[export_marker_key(episode.id, 1, "folder.mp4")] = json.dumps(
        {"generation": gen, "size_bytes": 3, "sha256": "0" * 64}
    ).encode("utf-8")
    assert_error(
        await client.get(url(episode.id, "/exports/1/folder.mp4")), 404
    )


async def test_export_without_a_project_is_404(
    client: AsyncClient, episode: Episode, exports_dir: Path, fake_store: FakeObjectStore
) -> None:
    _seed_export(fake_store, episode.id, 1, "clip.mp4", b"orphan")

    assert_error(
        await client.get(url(episode.id, "/exports/1/clip.mp4")),
        404,
        "NotFoundError",
    )
