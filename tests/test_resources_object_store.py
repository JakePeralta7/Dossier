"""Resources on an object store: fake-store lifecycle, API serving, GC gate,
settings-independent cutover tooling. Local mode is covered unchanged by
``test_resources.py``/``test_api_resources.py``; here the store is injected.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, BinaryIO

import pytest
from httpx import ASGITransport, AsyncClient
from starlette.requests import Request

from app.api.deps import get_resource_service, get_uow
from app.api.responses import store_file_response
from app.config import Settings
from app.core.exceptions import (
    InvalidOperationError,
    NotFoundError,
    StorageAlreadyExistsError,
    StorageError,
    StorageNotFoundError,
    StorageRangeNotSatisfiableError,
)
from app.main import app
from app.media.resources import PromotedResource, discard_blob
from app.media.storage import UploadItem
from app.models.show import Show
from app.repositories.resource import ResourceRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.gc import ResourceGcService
from app.services.resources import ResourceService
from app.storage.base import (
    ObjectEntry,
    ObjectHead,
    ObjectStore,
    PutResult,
    StorageCapabilities,
    StreamedObject,
)
from tests.factories import ShowFactory
from tests.media_fixtures import make_font, make_image

PRIVATE_REVALIDATE = "private, max-age=0, must-revalidate"
_CAPS = StorageCapabilities(
    conditional_put=True, multipart=True, server_side_copy=True, range_get=True, listing=True
)


class FakeObjectStore:
    """In-memory protocol implementation (tests-local, no filesystem)."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.last_modified: dict[str, datetime] = {}

    @property
    def capabilities(self) -> StorageCapabilities:
        return _CAPS

    async def head(self, key: str) -> ObjectHead | None:
        data = self.objects.get(key)
        if data is None:
            return None
        return ObjectHead(
            key=key,
            size_bytes=len(data),
            last_modified=self.last_modified.get(key),
            etag='"fake-opaque"',
        )

    async def get_stream(self, key: str) -> StreamedObject:
        data = self.objects.get(key)
        if data is None:
            raise StorageNotFoundError("object was not found in object storage")
        return StreamedObject(
            stream=io.BytesIO(data), size_bytes=len(data), total_size=len(data)
        )

    async def get_range(
        self, key: str, start: int, end: int | None = None
    ) -> StreamedObject:
        data = self.objects.get(key)
        if data is None:
            raise StorageNotFoundError("object was not found in object storage")
        if start < 0 or start >= len(data):
            raise StorageRangeNotSatisfiableError("requested byte range not satisfiable")
        clamped = len(data) - 1 if end is None else min(end, len(data) - 1)
        body = data[start : clamped + 1]
        return StreamedObject(
            stream=io.BytesIO(body),
            size_bytes=len(body),
            content_range=f"bytes {start}-{clamped}/{len(data)}",
            total_size=len(data),
        )

    async def put_stream(
        self, key: str, stream: BinaryIO, *, size_hint: int | None = None
    ) -> PutResult:
        data = stream.read()
        if isinstance(data, str):
            data = data.encode()
        self.objects[key] = data
        self.last_modified[key] = datetime.now(UTC)
        return PutResult(
            key=key, sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data)
        )

    async def put_conditional(
        self, key: str, stream: BinaryIO, *, size_hint: int | None = None
    ) -> PutResult:
        if key in self.objects:
            raise StorageAlreadyExistsError("object already exists in object storage")
        return await self.put_stream(key, stream, size_hint=size_hint)

    async def list_objects(
        self, prefix: str = "", *, delimiter: str | None = None
    ) -> AsyncIterator[ObjectEntry]:
        entries: dict[str, ObjectEntry] = {}
        for key in sorted(self.objects):
            if not key.startswith(prefix):
                continue
            if delimiter:
                remainder = key[len(prefix) :]
                if delimiter in remainder:
                    group = prefix + remainder.split(delimiter, 1)[0] + delimiter
                    entries.setdefault(group, ObjectEntry(key=group, is_prefix=True))
                    continue
            entries[key] = ObjectEntry(
                key=key,
                size_bytes=len(self.objects[key]),
                last_modified=self.last_modified.get(key),
            )
        for key in sorted(entries):
            yield entries[key]

    async def delete(self, key: str) -> None:
        self.objects.pop(key, None)
        self.last_modified.pop(key, None)

    async def copy(self, source_key: str, destination_key: str) -> ObjectHead:
        if source_key not in self.objects:
            raise StorageNotFoundError("object was not found in object storage")
        self.objects[destination_key] = self.objects[source_key]
        self.last_modified[destination_key] = datetime.now(UTC)
        head = await self.head(destination_key)
        assert head is not None
        return head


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


async def test_fake_store_promote_resolve_and_dedupe_across_filenames(
    service: ResourceService,
    show: Show,
    fake_store: FakeObjectStore,
    resources_dir: Path,
    font_path: Path,
) -> None:
    show_id = show.id
    with upload(font_path, "Headline.ttf") as item:
        first = await service.create(show.id, kind="font", name="One", upload=item)
    first_sha = first.sha256
    first_key = first.storage_path
    first_id = first.id
    with upload(font_path, "Copy Of Headline.ttf") as item:
        second = await service.create(show.id, kind="font", name="Two", upload=item)
    second_key = second.storage_path

    expected_key = f"{show_id}/font/{first_sha}/Headline.ttf"
    assert first_key == expected_key
    # The reuse rule: canonical filename absent for the copy, so the existing
    # file under the SHA prefix wins - exactly today's sorted-first rule.
    assert second_key == expected_key
    assert list(fake_store.objects) == [expected_key]
    assert fake_store.objects[expected_key] == font_path.read_bytes()
    # No blob landed on the local volume; only (now empty) staging remains.
    local_blobs = [
        path
        for path in resources_dir.rglob("*")
        if path.is_file() and ".staging" not in path.relative_to(resources_dir).parts
    ]
    assert local_blobs == []

    handle = await service.resolve_file(show_id, first_id)
    assert handle.path is None
    assert handle.key == expected_key
    assert handle.store is fake_store
    assert handle.sha256 == first_sha
    assert handle.size_bytes == font_path.stat().st_size
    assert handle.mime == "font/ttf"


async def test_resolve_handle_carries_bucket_key_and_store(
    uow: UnitOfWork, show: Show, resources_dir: Path, fake_store: FakeObjectStore, font_path: Path
) -> None:
    service = ResourceService(uow, resources_dir=resources_dir, store=fake_store)

    with upload(font_path, "Headline.ttf") as item:
        row = await service.create(show.id, kind="font", name="One", upload=item)

    handle = await service.resolve_file(show.id, row.id)
    assert handle.path is None
    assert handle.key == row.storage_path
    assert handle.store is fake_store


async def test_failed_insert_keeps_blob_another_row_references(
    service: ResourceService,
    show: Show,
    uow: UnitOfWork,
    fake_store: FakeObjectStore,
    font_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with upload(font_path, "a.ttf") as item:
        first = await service.create(show.id, kind="font", name="One", upload=item)
    show_id, first_id = show.id, first.id

    async def boom(self: ResourceRepository, entity: Any) -> Any:
        raise RuntimeError("insert failed")

    monkeypatch.setattr(ResourceRepository, "add", boom)
    with upload(font_path, "b.ttf") as item, pytest.raises(RuntimeError):
        await service.create(show.id, kind="font", name="Two", upload=item)

    # The service never discards a promoted blob another row references: the
    # deduped object is untouched and the first row still resolves.
    handle = await service.resolve_file(show_id, first_id)
    assert handle.key == first.storage_path
    assert list(fake_store.objects) == [first.storage_path]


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


async def test_store_resolve_rejects_an_escaping_storage_path(
    service: ResourceService,
    show: Show,
    uow: UnitOfWork,
    font_path: Path,
) -> None:
    with upload(font_path, "a.ttf") as item:
        row = await service.create(show.id, kind="font", name="Mine", upload=item)
    row.storage_path = "../../outside/evil.ttf"
    await uow.commit()

    with pytest.raises(InvalidOperationError):
        await service.resolve_file(show.id, row.id)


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


async def test_gc_resources_s3_mode_fails_closed_with_warning(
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
    # Pre-existing bucket object an (unaborted) grace-0 sweep would delete.
    aged_key = f"some-show/font/{'a' * 64}/asset.ttf"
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
    assert aged_key in fake_store.objects  # bucket survival, not just local
    assert any(
        "object store is unavailable" in warning and "nothing was deleted" in warning
        for warning in result.warnings
    )
    assert str(tmp_path) not in " ".join(result.warnings)
    assert "gc_resources" in caplog.text
    assert "object store is unavailable" in caplog.text


async def test_gc_resources_fails_closed_when_store_unavailable(
    uow: UnitOfWork,
    resources_dir: Path,
    fake_store: FakeObjectStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
    result = await service.sweep()

    assert result.deleted == 0
    assert blob.is_file()
    assert aged_key in fake_store.objects
    assert result.warnings


# ------------------------------------------------------------------ API serving


@pytest.fixture
async def store_client(
    uow: UnitOfWork, resources_dir: Path, fake_store: FakeObjectStore
) -> AsyncIterator[AsyncClient]:
    async def override_uow() -> AsyncIterator[UnitOfWork]:
        yield uow

    def override_service() -> ResourceService:
        return ResourceService(uow, resources_dir=resources_dir, store=fake_store)

    app.dependency_overrides[get_uow] = override_uow
    app.dependency_overrides[get_resource_service] = override_service
    transport = ASGITransport(app=app)
    try:
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            yield client
    finally:
        app.dependency_overrides.clear()


async def _api_show(client: AsyncClient) -> dict[str, Any]:
    response = await client.post("/api/shows", json={"name": "Store Show"})
    assert response.status_code == 201, response.text
    return response.json()


async def test_resource_file_and_thumb_served_from_the_store(
    store_client: AsyncClient,
    fake_store: FakeObjectStore,
    tmp_path: Path,
) -> None:
    show = await _api_show(store_client)
    image = make_image(tmp_path / "uploads" / "logo.png")
    body = image.read_bytes()
    created = await store_client.post(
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
    full = await store_client.get(url)
    assert full.status_code == 200, full.text
    assert full.content == body
    assert full.headers["content-type"] == "image/png"
    assert full.headers["content-disposition"] == "inline"
    assert full.headers["accept-ranges"] == "bytes"
    assert full.headers["etag"] == f'"{row["sha256"]}"'
    assert full.headers["cache-control"] == PRIVATE_REVALIDATE
    assert full.headers["content-length"] == str(len(body))

    cached = await store_client.get(
        url, headers={"If-None-Match": full.headers["etag"]}
    )
    assert cached.status_code == 304
    assert cached.content == b""

    partial = await store_client.get(url, headers={"Range": "bytes=0-3"})
    assert partial.status_code == 206
    assert partial.content == body[:4]
    assert partial.headers["content-range"] == f"bytes 0-3/{len(body)}"

    suffix = await store_client.get(url, headers={"Range": "bytes=-4"})
    assert suffix.status_code == 206
    assert suffix.content == body[-4:]

    # Malformed and multi-range headers drop to a plain 200, never a bare 400.
    for header in ("bytes=abc", "bytes=5-3", "bytes=0-1,3-4"):
        ignored = await store_client.get(url, headers={"Range": header})
        assert ignored.status_code == 200, header
        assert ignored.content == body

    unsatisfiable = await store_client.get(
        url, headers={"Range": f"bytes={len(body)}-"}
    )
    assert unsatisfiable.status_code == 416
    assert unsatisfiable.headers["content-range"] == f"bytes */{len(body)}"
    assert unsatisfiable.headers["content-type"] == "application/json"
    error = unsatisfiable.json()
    assert error["code"] == "RangeNotSatisfiable"
    assert error["detail"] == "requested byte range not satisfiable"

    head = await store_client.head(url)
    assert head.status_code == 200
    assert head.content == b""
    for name in ("accept-ranges", "cache-control", "content-length", "etag"):
        assert head.headers[name] == full.headers[name], name

    # If-Range honours the application validator: a stale one drops to 200.
    stale = await store_client.get(
        url,
        headers={"Range": "bytes=0-3", "If-Range": '"stale-etag"'},
    )
    assert stale.status_code == 200
    assert stale.content == body

    fresh = await store_client.get(
        url,
        headers={"Range": "bytes=0-3", "If-Range": full.headers["etag"]},
    )
    assert fresh.status_code == 206
    assert fresh.content == body[:4]

    thumb_url = f"/api/shows/{show['id']}/resources/{row['id']}/thumb"
    thumb = await store_client.get(thumb_url)
    assert thumb.status_code == 200, thumb.text
    assert thumb.headers["content-type"] == "image/jpeg"
    assert thumb.headers["etag"] == f'"thumb-{row["sha256"]}"'
    assert thumb.content[:2] == b"\xff\xd8"
    assert fake_store.objects[f'.thumbs/{row["sha256"]}.jpg'] == thumb.content

    thumb_cached = await store_client.get(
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


# ---------------------------------------------------------------- cutover tool


def test_copy_tool_config_problems_never_leak_contents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tools.copy_resources_to_s3 import CopyConfig, config_problems

    secret = tmp_path / "secret.txt"
    secret.write_text("SECRET-SENTINEL-VALUE\n", encoding="utf-8")
    config = CopyConfig(
        resources_dir=tmp_path,
        access_key_file=tmp_path / "missing.txt",
        secret_key_file=secret,
    )

    problems = config_problems(config)

    assert "DOSSIER_S3_ENDPOINT_URL" in problems
    assert "DOSSIER_S3_BUCKET" in problems
    assert any("DOSSIER_S3_ACCESS_KEY_FILE" in problem for problem in problems)
    assert "SECRET-SENTINEL-VALUE" not in " ".join(problems)


def test_copy_tool_check_config_exits_2_without_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from tools.copy_resources_to_s3 import main

    secret = tmp_path / "secret.txt"
    secret.write_text("SECRET-SENTINEL-VALUE\n", encoding="utf-8")
    config = Settings(
        _env_file=None,
        resources_dir=tmp_path,
        s3_access_key_file=secret,
        s3_secret_key_file=secret,
    )

    assert main(["--check-config"], config=config) == 2
    out = capsys.readouterr().out
    assert '"ready": false' in out
    assert "SECRET-SENTINEL-VALUE" not in out


def test_copy_tool_resource_files_skip_staging(tmp_path: Path) -> None:
    from tools.copy_resources_to_s3 import resource_files

    root = tmp_path / "resources"
    (root / "show/font/abc").mkdir(parents=True)
    (root / "show/font/abc/asset.ttf").write_bytes(b"blob")
    (root / ".thumbs").mkdir()
    (root / ".thumbs/abc.jpg").write_bytes(b"jpeg")
    (root / ".staging/junk").mkdir(parents=True)
    (root / ".staging/junk/upload.ttf").write_bytes(b"scratch")

    files = resource_files(root)

    assert [key for key, _ in files] == [
        ".thumbs/abc.jpg",
        "show/font/abc/asset.ttf",
    ]


async def test_copy_resources_is_idempotent_and_repairs_mismatch(
    tmp_path: Path, fake_store: FakeObjectStore
) -> None:
    from tools.copy_resources_to_s3 import copy_resources, resource_files

    root = tmp_path / "resources"
    (root / "show/font/abc").mkdir(parents=True)
    (root / "show/font/abc/asset.ttf").write_bytes(b"blob-bytes")
    (root / ".thumbs").mkdir()
    (root / ".thumbs/abc.jpg").write_bytes(b"jpeg-bytes")
    files = resource_files(root)

    first = await copy_resources(fake_store, files)
    assert first.scanned == 2
    assert first.copied == 2
    assert first.failed == 0
    assert set(fake_store.objects) == {
        "show/font/abc/asset.ttf",
        ".thumbs/abc.jpg",
    }

    second = await copy_resources(fake_store, files)
    assert second.copied == 0
    assert second.skipped_verified == 2
    assert second.failed == 0

    # A same-size corruption is detected by SHA-256 and repaired.
    fake_store.objects["show/font/abc/asset.ttf"] = b"blob-byteX"
    third = await copy_resources(fake_store, files)
    assert third.repaired == 1
    assert third.skipped_verified == 1
    assert fake_store.objects["show/font/abc/asset.ttf"] == b"blob-bytes"

    summary = json.dumps(
        {
            "scanned": third.scanned,
            "copied": third.copied,
            "repaired": third.repaired,
            "failed": third.failed,
        }
    )
    assert str(tmp_path) not in summary
