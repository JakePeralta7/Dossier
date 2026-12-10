"""Show resource HTTP surface: lifecycle, caps, file serving and thumbnails."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient, Response

from app.api.deps import get_resource_service, get_uow
from app.api.schemas.errors import ErrorOut
from app.config import settings
from app.core.ids import new_uuid7
from app.main import app
from app.repositories.unit_of_work import UnitOfWork
from app.services.resources import ResourceService
from tests.fakes import FakeObjectStore
from tests.media_fixtures import make_audio, make_font, make_image, make_video

PRIVATE_REVALIDATE = "private, max-age=0, must-revalidate"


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
    app.dependency_overrides[get_resource_service] = lambda: ResourceService(
        uow, store=fake_store
    )
    transport = ASGITransport(app=app)
    try:
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            yield client
    finally:
        app.dependency_overrides.clear()


@pytest.fixture
def resources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "resources"
    monkeypatch.setattr(settings, "resources_dir", root)
    return root


def assert_error(response: Response, status: int, code: str | None = None) -> ErrorOut:
    assert response.status_code == status, response.text
    error = ErrorOut.model_validate(response.json())
    if code is not None:
        assert error.code == code
    return error


async def _show(client: AsyncClient, name: str = "Resources Show") -> dict[str, object]:
    response = await client.post("/api/shows", json={"name": name})
    assert response.status_code == 201, response.text
    return response.json()


def _files(path: Path, filename: str | None = None) -> dict[str, tuple[str, bytes]]:
    return {"file": (filename or path.name, path.read_bytes())}


async def _create(
    client: AsyncClient,
    show_id: object,
    *,
    kind: str,
    name: str,
    path: Path,
    filename: str | None = None,
    metadata: object = None,
) -> Response:
    data: dict[str, str] = {"kind": kind, "name": name}
    if metadata is not None:
        data["metadata"] = (
            metadata if isinstance(metadata, str) else json.dumps(metadata)
        )
    return await client.post(
        f"/api/shows/{show_id}/resources",
        data=data,
        files=_files(path, filename),
    )


async def _replace(
    client: AsyncClient,
    show_id: object,
    resource_id: object,
    path: Path,
    *,
    metadata: object = None,
) -> Response:
    data: dict[str, str] = {}
    if metadata is not None:
        data["metadata"] = (
            metadata if isinstance(metadata, str) else json.dumps(metadata)
        )
    return await client.post(
        f"/api/shows/{show_id}/resources/{resource_id}/replace",
        data=data,
        files=_files(path),
    )


def _resource_url(show_id: object, resource_id: object, suffix: str = "") -> str:
    return f"/api/shows/{show_id}/resources/{resource_id}{suffix}"


async def test_resource_lifecycle_over_http(
    client: AsyncClient, resources: Path, tmp_path: Path
) -> None:
    show = await _show(client)
    font = make_font(tmp_path / "uploads" / "Headline.ttf")
    body = font.read_bytes()

    created = await _create(
        client,
        show["id"],
        kind="font",
        name="Headline",
        path=font,
        metadata={"attribution": "Acme Studio", "license": "OFL"},
    )
    assert created.status_code == 201, created.text
    row = created.json()
    assert row["show_id"] == show["id"]
    assert row["kind"] == "font"
    assert row["name"] == "Headline"
    assert row["filename"] == "Headline.ttf"
    assert row["mime"] == "font/ttf"
    assert row["size_bytes"] == len(body)
    assert row["sha256"] == hashlib.sha256(body).hexdigest()
    assert row["archived_at"] is None
    assert row["metadata"]["attribution"] == "Acme Studio"
    assert row["metadata"]["license"] == "OFL"
    assert row["metadata"]["family"] == "Dossier Test"

    listed = await client.get(f"/api/shows/{show['id']}/resources")
    assert listed.status_code == 200
    assert listed.json()["total"] == 1
    assert listed.json()["items"][0]["id"] == row["id"]

    patched = await client.patch(
        _resource_url(show["id"], row["id"]),
        json={"name": "Headline Alt", "metadata": {"license": "MIT"}},
    )
    assert patched.status_code == 200, patched.text
    renamed = patched.json()
    assert renamed["name"] == "Headline Alt"
    assert renamed["metadata"]["license"] == "MIT"
    # Caller metadata is replaced; validator-proved facts survive.
    assert "attribution" not in renamed["metadata"]
    assert renamed["metadata"]["family"] == "Dossier Test"

    replacement = make_font(tmp_path / "uploads" / "new.ttf", family="New Family")
    replaced = await _replace(client, show["id"], row["id"], replacement)
    assert replaced.status_code == 201, replaced.text
    new = replaced.json()
    assert new["id"] != row["id"]
    assert new["name"] == "Headline Alt"
    assert new["archived_at"] is None
    assert new["metadata"]["family"] == "New Family"

    active = await client.get(f"/api/shows/{show['id']}/resources")
    assert active.json()["total"] == 1
    assert [item["id"] for item in active.json()["items"]] == [new["id"]]

    everything = await client.get(
        f"/api/shows/{show['id']}/resources", params={"include_archived": True}
    )
    assert everything.json()["total"] == 2

    # The old revision keeps resolving its own (different) blob.
    old_file = await client.get(_resource_url(show["id"], row["id"], "/file"))
    assert old_file.status_code == 200
    assert old_file.content == body

    archived = await client.post(_resource_url(show["id"], new["id"], "/archive"))
    assert archived.status_code == 200
    assert archived.json()["archived_at"] is not None

    restored = await client.post(_resource_url(show["id"], row["id"], "/restore"))
    assert restored.status_code == 200
    assert restored.json()["archived_at"] is None

    collision = await client.post(_resource_url(show["id"], new["id"], "/restore"))
    assert_error(collision, 409, "ConflictError")


async def test_resource_list_filters_and_unknown_show(
    client: AsyncClient, resources: Path, tmp_path: Path
) -> None:
    show = await _show(client, "Filter Show")
    font = make_font(tmp_path / "uploads" / "a.ttf")
    image = make_image(tmp_path / "uploads" / "logo.png")
    font_row = (await _create(client, show["id"], kind="font", name="F1", path=font)).json()
    await _create(client, show["id"], kind="brand", name="B1", path=image)

    fonts = await client.get(
        f"/api/shows/{show['id']}/resources", params={"kind": "font"}
    )
    assert fonts.status_code == 200
    assert fonts.json()["total"] == 1
    assert fonts.json()["items"][0]["id"] == font_row["id"]

    unknown_kind = await client.get(
        f"/api/shows/{show['id']}/resources", params={"kind": "nope"}
    )
    assert_error(unknown_kind, 422, "InvalidOperationError")

    missing_show = await client.get(
        f"/api/shows/{new_uuid7()}/resources"
    )
    assert_error(missing_show, 404, "NotFoundError")

    paged = await client.get(
        f"/api/shows/{show['id']}/resources", params={"limit": 1, "offset": 1}
    )
    assert paged.status_code == 200
    assert paged.json()["total"] == 2
    assert len(paged.json()["items"]) == 1


async def test_cross_show_resource_ids_are_404(
    client: AsyncClient, resources: Path, tmp_path: Path
) -> None:
    owner = await _show(client, "Owner Show")
    other = await _show(client, "Other Show")
    image = make_image(tmp_path / "uploads" / "logo.png")
    row = (
        await _create(client, owner["id"], kind="brand", name="Logo", path=image)
    ).json()

    url = _resource_url(other["id"], row["id"])
    assert_error(await client.patch(url, json={"name": "Stolen"}), 404, "NotFoundError")
    assert_error(await _replace(client, other["id"], row["id"], image), 404, "NotFoundError")
    assert_error(await client.post(url + "/archive"), 404, "NotFoundError")
    assert_error(await client.post(url + "/restore"), 404, "NotFoundError")
    assert_error(await client.get(url + "/file"), 404, "NotFoundError")
    assert_error(await client.get(url + "/thumb"), 404, "NotFoundError")

    # The owner still sees all of it.
    assert (await client.get(_resource_url(owner["id"], row["id"], "/file"))).status_code == 200
    assert (await client.get(_resource_url(owner["id"], row["id"], "/thumb"))).status_code == 200


async def test_upload_rejections_use_the_error_contract(
    client: AsyncClient, resources: Path, tmp_path: Path
) -> None:
    show = await _show(client, "Reject Show")
    font = make_font(tmp_path / "uploads" / "a.ttf")

    malformed = await _create(
        client, show["id"], kind="font", name="Bad", path=font, metadata="{oops"
    )
    assert_error(malformed, 422, "HTTPError")

    not_an_object = await _create(
        client, show["id"], kind="font", name="Bad", path=font, metadata=[1, 2]
    )
    assert_error(not_an_object, 422, "InvalidOperationError")

    path_key = await _create(
        client,
        show["id"],
        kind="font",
        name="Bad",
        path=font,
        metadata={"path": r"C:\secret\font.ttf"},
    )
    assert_error(path_key, 422, "InvalidOperationError")

    unknown_kind = await _create(
        client, show["id"], kind="nope", name="Bad", path=font
    )
    assert_error(unknown_kind, 422, "InvalidOperationError")

    wrong_extension = await _create(
        client, show["id"], kind="font", name="Bad", path=font, filename="notes.txt"
    )
    assert_error(wrong_extension, 415, "UnsupportedMediaTypeError")

    image = make_image(tmp_path / "uploads" / "really.png")
    probe_mismatch = await _create(
        client, show["id"], kind="sfx", name="Bad", path=image, filename="really.mp3"
    )
    assert_error(probe_mismatch, 415, "UnsupportedMediaTypeError")

    missing_show = await _create(
        client, new_uuid7(), kind="font", name="Bad", path=font
    )
    assert_error(missing_show, 404, "NotFoundError")


async def test_size_and_quota_caps(
    client: AsyncClient,
    resources: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    show = await _show(client, "Caps Show")
    font = make_font(tmp_path / "uploads" / "a.ttf")

    original_max_bytes = settings.resources_max_bytes
    monkeypatch.setattr(settings, "resources_max_bytes", font.stat().st_size - 1)
    oversized = await _create(client, show["id"], kind="font", name="Big", path=font)
    assert_error(oversized, 413, "PayloadTooLargeError")
    monkeypatch.setattr(settings, "resources_max_bytes", original_max_bytes)

    monkeypatch.setattr(settings, "resources_max_per_show", 1)
    first = await _create(client, show["id"], kind="font", name="One", path=font)
    assert first.status_code == 201, first.text
    over_quota = await _create(client, show["id"], kind="font", name="Two", path=font)
    assert_error(over_quota, 409, "ConflictError")

    # With the quota out of the way the duplicate name is the only conflict.
    monkeypatch.setattr(settings, "resources_max_per_show", 200)
    duplicate = await _create(client, show["id"], kind="font", name="one", path=font)
    error = assert_error(duplicate, 409, "ConflictError")
    assert "already exists" in error.detail


async def test_rename_collision_is_409(
    client: AsyncClient, resources: Path, tmp_path: Path
) -> None:
    show = await _show(client, "Rename Show")
    font = make_font(tmp_path / "uploads" / "a.ttf")
    await _create(client, show["id"], kind="font", name="One", path=font)
    two = (
        await _create(client, show["id"], kind="font", name="Two", path=font)
    ).json()

    collision = await client.patch(
        _resource_url(show["id"], two["id"]), json={"name": "ONE"}
    )
    assert_error(collision, 409, "ConflictError")


async def test_resource_file_bytes_validator_and_range(
    client: AsyncClient, resources: Path, tmp_path: Path
) -> None:
    show = await _show(client, "File Show")
    image = make_image(tmp_path / "uploads" / "logo.png")
    body = image.read_bytes()
    row = (
        await _create(client, show["id"], kind="brand", name="Logo", path=image)
    ).json()
    url = _resource_url(show["id"], row["id"], "/file")

    full = await client.get(url)
    assert full.status_code == 200
    assert full.content == body
    assert full.headers["content-type"] == "image/png"
    assert full.headers["content-disposition"] == "inline"
    assert full.headers["accept-ranges"] == "bytes"
    assert full.headers["etag"] == f'"{row["sha256"]}"'
    assert full.headers["cache-control"] == PRIVATE_REVALIDATE

    cached = await client.get(url, headers={"If-None-Match": full.headers["etag"]})
    assert cached.status_code == 304
    assert cached.content == b""
    assert cached.headers["etag"] == full.headers["etag"]
    assert cached.headers["cache-control"] == PRIVATE_REVALIDATE

    star = await client.get(url, headers={"If-None-Match": "*"})
    assert star.status_code == 304

    weak = await client.get(
        url, headers={"If-None-Match": f'W/{full.headers["etag"]}'}
    )
    assert weak.status_code == 304

    stale = await client.get(url, headers={"If-None-Match": '"stale"'})
    assert stale.status_code == 200
    assert stale.content == body

    partial = await client.get(url, headers={"Range": "bytes=0-3"})
    assert partial.status_code == 206
    assert partial.content == body[:4]
    assert partial.headers["content-range"] == f"bytes 0-3/{len(body)}"

    malformed = await client.get(url, headers={"Range": "bytes=abc"})
    assert malformed.status_code == 200
    assert malformed.content == body

    # Malformed and multi-range values are ignored, never a bare-text 400.
    for header in ("bytes=5-3", "bytes=-0", "bytes=0-1,3-4", "bytes=-"):
        ignored = await client.get(url, headers={"Range": header})
        assert ignored.status_code == 200, header
        assert ignored.content == body, header

    # A zero-width range is still a well-formed range.
    single_byte = await client.get(url, headers={"Range": "bytes=0-0"})
    assert single_byte.status_code == 206
    assert single_byte.content == body[:1]
    assert single_byte.headers["content-range"] == f"bytes 0-0/{len(body)}"

    unsatisfiable = await client.get(url, headers={"Range": f"bytes={len(body)}-"})
    assert unsatisfiable.status_code == 416
    assert unsatisfiable.headers["content-range"] == f"bytes */{len(body)}"
    error = ErrorOut.model_validate(unsatisfiable.json())
    assert error.code == "RangeNotSatisfiable"

    head = await client.head(url)
    assert head.status_code == 200
    assert head.content == b""
    for name in (
        "accept-ranges",
        "cache-control",
        "content-disposition",
        "content-length",
        "content-type",
        "etag",
    ):
        assert head.headers[name] == full.headers[name], name

    head_cached = await client.head(url, headers={"If-None-Match": full.headers["etag"]})
    assert head_cached.status_code == 304
    assert head_cached.content == b""

    # Range is defined for GET only: HEAD ignores it (no 416 body).
    head_ranged = await client.head(url, headers={"Range": f"bytes={len(body)}-"})
    assert head_ranged.status_code == 200
    assert head_ranged.content == b""
    assert head_ranged.headers["content-length"] == full.headers["content-length"]


async def test_resource_thumbnails(
    client: AsyncClient, resources: Path, fake_store: FakeObjectStore, tmp_path: Path
) -> None:
    show = await _show(client, "Thumb Show")
    image = make_image(tmp_path / "uploads" / "logo.png")
    image_row = (
        await _create(client, show["id"], kind="brand", name="Logo", path=image)
    ).json()
    thumb_url = _resource_url(show["id"], image_row["id"], "/thumb")

    thumb = await client.get(thumb_url)
    assert thumb.status_code == 200
    assert thumb.headers["content-type"] == "image/jpeg"
    assert thumb.headers["cache-control"] == PRIVATE_REVALIDATE
    assert thumb.content[:2] == b"\xff\xd8"
    assert fake_store.objects[f".thumbs/{image_row['sha256']}.jpg"]

    etag = thumb.headers["etag"]
    assert etag == f'"thumb-{image_row["sha256"]}"'
    cached = await client.get(thumb_url, headers={"If-None-Match": etag})
    assert cached.status_code == 304
    assert cached.content == b""
    assert cached.headers["etag"] == etag
    assert cached.headers["cache-control"] == PRIVATE_REVALIDATE

    stale = await client.get(thumb_url, headers={"If-None-Match": '"stale"'})
    assert stale.status_code == 200
    assert stale.content == thumb.content

    video = make_video(tmp_path / "uploads" / "end.mp4")
    video_row = (
        await _create(client, show["id"], kind="end_card", name="Outro", path=video)
    ).json()
    video_thumb = await client.get(_resource_url(show["id"], video_row["id"], "/thumb"))
    assert video_thumb.status_code == 200
    assert video_thumb.content[:2] == b"\xff\xd8"

    audio = make_audio(tmp_path / "uploads" / "boop.wav")
    audio_row = (
        await _create(client, show["id"], kind="sfx", name="Boop", path=audio)
    ).json()
    assert (
        await client.get(_resource_url(show["id"], audio_row["id"], "/thumb"))
    ).status_code == 404

    font = make_font(tmp_path / "uploads" / "a.ttf")
    font_row = (
        await _create(client, show["id"], kind="font", name="Headline", path=font)
    ).json()
    assert_error(
        await client.get(_resource_url(show["id"], font_row["id"], "/thumb")),
        404,
        "NotFoundError",
    )


async def test_thumbnail_missing_or_undecodable_source(
    client: AsyncClient, resources: Path, fake_store: FakeObjectStore, tmp_path: Path
) -> None:
    show = await _show(client, "Broken Thumb Show")

    gone = make_image(tmp_path / "uploads" / "gone.png", size=(160, 120))
    gone_row = (
        await _create(client, show["id"], kind="brand", name="Gone", path=gone)
    ).json()
    for key in [k for k in fake_store.objects if k.endswith(f"/{gone_row['sha256']}/{gone_row['filename']}")]:
        fake_store.objects.pop(key)
    assert_error(
        await client.get(_resource_url(show["id"], gone_row["id"], "/thumb")),
        404,
        "NotFoundError",
    )

    broken = make_image(tmp_path / "uploads" / "broken.png", size=(200, 140))
    broken_row = (
        await _create(client, show["id"], kind="brand", name="Broken", path=broken)
    ).json()
    blobs = [
        key for key in fake_store.objects if key.endswith(f"/{broken_row['sha256']}/{broken_row['filename']}")
    ]
    assert len(blobs) == 1
    fake_store.objects[blobs[0]] = b"not an image"
    broken_thumb = await client.get(
        _resource_url(show["id"], broken_row["id"], "/thumb")
    )
    error = assert_error(broken_thumb, 415, "UnsupportedMediaTypeError")
    # The response must not leak where the blob lives.
    assert str(tmp_path) not in broken_thumb.text
    assert not re.search(r"[A-Za-z]:[\\/]", error.detail)
    assert "\\" not in error.detail
