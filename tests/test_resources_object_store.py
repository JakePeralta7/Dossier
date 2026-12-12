"""Resources on an object store: fake-store lifecycle, API serving, GC gate,
settings-independent cutover tooling. Local mode is covered unchanged by
``test_resources.py``/``test_api_resources.py``; here the store is injected.
"""

from __future__ import annotations

import io
import logging
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from httpx import AsyncClient
from starlette.requests import Request

from app.api.deps import get_resource_service
from app.api.responses import store_file_response
from app.core.exceptions import (
    NotFoundError,
    StorageError,
)
from app.media.resources import PromotedResource, discard_blob
from app.media.storage import UploadItem
from app.models.show import Show
from app.repositories.unit_of_work import UnitOfWork
from app.services.gc import ResourceGcService
from app.services.resources import ResourceService
from app.storage.base import (
    ObjectStore,
    StreamedObject,
)
from tests.factories import ShowFactory
from tests.fakes import FakeObjectStore
from tests.media_fixtures import make_font, make_image

PRIVATE_REVALIDATE = "private, max-age=0, must-revalidate"


@contextmanager
def upload(data: bytes | Path, filename: str) -> Iterator[UploadItem]:
    if isinstance(data, bytes):
        with io.BytesIO(data) as stream:
            yield UploadItem(filename=filename, stream=stream)
    else:
        with Path(data).open("rb") as stream:
            yield UploadItem(filename=filename, stream=stream)


@pytest.fixture
def resources_dir(tmp_path: Path) -> Path:
    return tmp_path / "resources"


@pytest.fixture
def fake_store() -> FakeObjectStore:
    return FakeObjectStore()


@pytest.fixture
def service(
    uow: UnitOfWork, resources_dir: Path, fake_store: FakeObjectStore
) -> ResourceService:
    return ResourceService(uow, resources_dir=resources_dir, store=fake_store)


@pytest.fixture
async def show(uow: UnitOfWork) -> Show:
    row = await uow.repository(Show).add(ShowFactory.build())
    await uow.commit()
    uow.session.expunge(row)
    return row


@pytest.fixture
def font_path(tmp_path: Path) -> Path:
    return make_font(tmp_path / "uploads" / "Headline.ttf")


# ------------------------------------------------------------------ lifecycle


async def test_resolve_handle_carries_bucket_key_and_store(
    uow: UnitOfWork, show: Show, resources_dir: Path, fake_store: FakeObjectStore, font_path: Path
) -> None:
    service = ResourceService(uow, resources_dir=resources_dir, store=fake_store)

    with upload(font_path, "Headline.ttf") as item:
        row = await service.create(show.id, kind="font", name="One", upload=item)

    handle = await service.resolve_file(show.id, row.id)
    assert handle.key == row.storage_path


async def test_discard_blob_deletes_the_key_through_the_store(
    fake_store: FakeObjectStore,
) -> None:
    fake_store.objects["show/font/abc/file.ttf"] = b"blob"

    await discard_blob(
        PromotedResource(path=None, storage_path="show/font/abc/file.ttf"),
        store=fake_store,
    )

    assert fake_store.objects == {}


async def test_store_thumbnail_is_published_to_the_thumb_key(
    service: ResourceService, show: Show, fake_store: FakeObjectStore, tmp_path: Path
) -> None:
    png = make_image(tmp_path / "uploads" / "logo.png")
    with upload(png, "logo.png") as item:
        row = await service.create(show.id, kind="brand", name="Logo", upload=item)
    show_id, resource_id, row_sha = show.id, row.id, row.sha256

    thumb = await service.thumbnail(show_id, resource_id)

    key = f".thumbs/{row_sha}.jpg"
    assert thumb.path is None
    assert thumb.key == key
    assert thumb.sha256 == row_sha
    assert thumb.store is fake_store
    assert fake_store.objects[key][:2] == b"\xff\xd8"
    assert thumb.size_bytes == len(fake_store.objects[key])

    # A second request reuses the cached preview object.
    again = await service.thumbnail(show_id, resource_id)
    assert again.key == key


async def test_store_resolve_missing_blob_is_404(
    service: ResourceService,
    show: Show,
    fake_store: FakeObjectStore,
    font_path: Path,
) -> None:
    with upload(font_path, "a.ttf") as item:
        row = await service.create(show.id, kind="font", name="Mine", upload=item)
    fake_store.objects.pop(row.storage_path)

    with pytest.raises(NotFoundError):
        await service.resolve_file(show.id, row.id)


# --------------------------------------------------------------------- GC gate


async def test_gc_resources_fails_closed_when_store_unavailable(
    uow: UnitOfWork,
    resources_dir: Path,
    tmp_path: Path,
    fake_store: FakeObjectStore,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The session-scoped migration fixture leaves app loggers disabled.
    monkeypatch.setattr(logging.getLogger("dossier.gc"), "disabled", False)
    blob = resources_dir / "some-show/font/abc/asset.ttf"
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"blob")
    old = time.time() - 30 * 24 * 60 * 60
    os.utime(blob, (old, old))
    aged_key = f"some-show/font/{'b' * 64}/asset.ttf"
    fake_store.objects[aged_key] = b"blob"
    fake_store.last_modified[aged_key] = datetime.now(UTC) - timedelta(days=30)

    def datasets_unavailable(_config: object) -> ObjectStore:
        raise StorageError("object store is unavailable")

    monkeypatch.setattr("app.storage.datasets_store", datasets_unavailable)
    service = ResourceGcService(
        uow,
        grace_days=0,
        resources_store=fake_store,
    )
    with caplog.at_level(logging.WARNING, logger="dossier.gc"):
        result = await service.sweep()

    assert result.deleted == 0
    assert result.seen == 0
    assert blob.is_file()
    assert aged_key in fake_store.objects
    assert result.warnings
    assert str(tmp_path) not in " ".join(result.warnings)
    assert "gc_resources" in caplog.text
    assert "object store is unavailable" in caplog.text


# ------------------------------------------------------------------ API serving


@pytest.fixture
def api_overrides(
    uow: UnitOfWork, resources_dir: Path, fake_store: FakeObjectStore
) -> dict[Any, Any]:
    return {
        get_resource_service: lambda: ResourceService(
            uow, resources_dir=resources_dir, store=fake_store
        )
    }


async def _api_show(client: AsyncClient) -> dict[str, Any]:
    response = await client.post("/api/shows", json={"name": "Store Show"})
    assert response.status_code == 201, response.text
    return response.json()


async def test_resource_file_and_thumb_served_from_the_store(
    client: AsyncClient,
    fake_store: FakeObjectStore,
    tmp_path: Path,
) -> None:
    show = await _api_show(client)
    image = make_image(tmp_path / "uploads" / "logo.png")
    body = image.read_bytes()
    created = await client.post(
        f"/api/shows/{show['id']}/resources",
        data={"kind": "brand", "name": "Logo"},
        files={"file": ("logo.png", body)},
    )
    assert created.status_code == 201, created.text
    row = created.json()
    # storage_path is never exposed by the API; the key is deterministic.
    expected_key = f"{show['id']}/brand/{row['sha256']}/logo.png"
    assert fake_store.objects[expected_key] == body

    url = f"/api/shows/{show['id']}/resources/{row['id']}/file"
    full = await client.get(url)
    assert full.status_code == 200, full.text
    assert full.content == body
    assert full.headers["content-type"] == "image/png"
    assert full.headers["content-disposition"] == "inline"
    assert full.headers["accept-ranges"] == "bytes"
    assert full.headers["etag"] == f'"{row["sha256"]}"'
    assert full.headers["cache-control"] == PRIVATE_REVALIDATE
    assert full.headers["content-length"] == str(len(body))

    cached = await client.get(
        url, headers={"If-None-Match": full.headers["etag"]}
    )
    assert cached.status_code == 304
    assert cached.content == b""

    partial = await client.get(url, headers={"Range": "bytes=0-3"})
    assert partial.status_code == 206
    assert partial.content == body[:4]
    assert partial.headers["content-range"] == f"bytes 0-3/{len(body)}"

    suffix = await client.get(url, headers={"Range": "bytes=-4"})
    assert suffix.status_code == 206
    assert suffix.content == body[-4:]

    # Malformed and multi-range headers drop to a plain 200, never a bare 400.
    for header in ("bytes=abc", "bytes=5-3", "bytes=0-1,3-4"):
        ignored = await client.get(url, headers={"Range": header})
        assert ignored.status_code == 200, header
        assert ignored.content == body

    unsatisfiable = await client.get(
        url, headers={"Range": f"bytes={len(body)}-"}
    )
    assert unsatisfiable.status_code == 416
    assert unsatisfiable.headers["content-range"] == f"bytes */{len(body)}"
    assert unsatisfiable.headers["content-type"] == "application/json"
    error = unsatisfiable.json()
    assert error["code"] == "RangeNotSatisfiable"
    assert error["detail"] == "requested byte range not satisfiable"

    head = await client.head(url)
    assert head.status_code == 200
    assert head.content == b""
    for name in ("accept-ranges", "cache-control", "content-length", "etag"):
        assert head.headers[name] == full.headers[name], name

    # If-Range honours the application validator: a stale one drops to 200.
    stale = await client.get(
        url,
        headers={"Range": "bytes=0-3", "If-Range": '"stale-etag"'},
    )
    assert stale.status_code == 200
    assert stale.content == body

    fresh = await client.get(
        url,
        headers={"Range": "bytes=0-3", "If-Range": full.headers["etag"]},
    )
    assert fresh.status_code == 206
    assert fresh.content == body[:4]

    thumb_url = f"/api/shows/{show['id']}/resources/{row['id']}/thumb"
    thumb = await client.get(thumb_url)
    assert thumb.status_code == 200, thumb.text
    assert thumb.headers["content-type"] == "image/jpeg"
    assert thumb.headers["etag"] == f'"thumb-{row["sha256"]}"'
    assert thumb.content[:2] == b"\xff\xd8"
    assert fake_store.objects[f'.thumbs/{row["sha256"]}.jpg'] == thumb.content

    thumb_cached = await client.get(
        thumb_url, headers={"If-None-Match": thumb.headers["etag"]}
    )
    assert thumb_cached.status_code == 304


async def test_store_file_response_rejects_wrong_slice_from_store() -> None:
    """Defense in depth: a store returning a full body for a range request
    must fail closed at the API helper instead of emitting a corrupt 206."""

    class FullBodyRangeStore(FakeObjectStore):
        async def get_range(
            self, key: str, start: int, end: int | None = None
        ) -> StreamedObject:
            data = self.objects[key]
            return StreamedObject(
                stream=io.BytesIO(data),
                size_bytes=len(data),
                total_size=len(data),
            )

    misbehaving = FullBodyRangeStore()
    misbehaving.objects["k.bin"] = b"0123456789"
    request = Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/file",
            "headers": [(b"range", b"bytes=2-5")],
        }
    )

    with pytest.raises(StorageError) as caught:
        await store_file_response(
            request,
            misbehaving,
            "k.bin",
            media_type="application/octet-stream",
            size_bytes=10,
            etag='"abc"',
        )

    assert type(caught.value) is StorageError
