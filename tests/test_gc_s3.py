"""Listing-based GC (Phase 5): fake-store sweeps for both GC jobs.

Local mode is covered unchanged by ``test_resource_gc.py``/``test_edit_gc.py``;
here one in-memory store plays the shared bucket for every root, with failure
injection knobs proving the fail-closed contract: any listing, manifest or
marker failure deletes nothing, and every delete re-HEADs first.
"""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import BinaryIO
from uuid import UUID, uuid4

import pytest

from app.core.exceptions import StorageError, StorageNotFoundError
from app.models.episode import Episode
from app.models.show import Show
from app.models.show_resource import ShowResource
from app.models.source import Source
from app.repositories.unit_of_work import UnitOfWork
from app.services.gc import ExportGcService, ResourceGcService
from app.services.paths import (
    export_marker_key,
    export_media_key,
    manifest_key,
    proxy_marker_key,
    proxy_media_key,
    workspace_prefix_for,
)
from app.storage.base import (
    MultipartUploadEntry,
    ObjectEntry,
    ObjectHead,
    PutResult,
    StorageCapabilities,
    StreamedObject,
)
from tests.factories import EpisodeFactory, ShowFactory, SourceFactory

_CAPS = StorageCapabilities(
    conditional_put=True, multipart=True, server_side_copy=True, range_get=True, listing=True
)
WORKSPACE = "shows/test-show/episode-one"
PREFIX = workspace_prefix_for(WORKSPACE)
NOW = datetime.now(UTC)


def aged(days: float) -> datetime:
    return NOW - timedelta(days=days)


class FakeGcStore:
    """In-memory ObjectStore with listing/GET failure injection."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.last_modified: dict[str, datetime] = {}
        self.head_override: dict[str, ObjectHead] = {}
        self.fail_list_prefixes: set[str] = set()
        self.fail_list_after: dict[str, int] = {}
        self.fail_get_keys: set[str] = set()
        self.omit_etag_keys: set[str] = set()
        self.not_listed: set[str] = set()
        self.on_first_list: object = None
        self.uploads: list[MultipartUploadEntry] = []
        self.aborted: list[tuple[str, str]] = []
        self.delete_order: list[str] = []

    def put(self, key: str, body: bytes, *, age_days: float = 0.0) -> None:
        self.objects[key] = body
        self.last_modified[key] = aged(age_days)

    @property
    def capabilities(self) -> StorageCapabilities:
        return _CAPS

    async def head(self, key: str) -> ObjectHead | None:
        if key in self.head_override:
            return self.head_override[key]
        data = self.objects.get(key)
        if data is None:
            return None
        return ObjectHead(
            key=key,
            size_bytes=len(data),
            last_modified=self.last_modified.get(key),
            etag=f'"etag-{key}"',
        )

    async def get_stream(self, key: str) -> StreamedObject:
        if key in self.fail_get_keys:
            raise StorageError("object storage operation failed")
        data = self.objects.get(key)
        if data is None:
            raise StorageNotFoundError("object was not found in object storage")
        return StreamedObject(
            stream=io.BytesIO(data), size_bytes=len(data), total_size=len(data)
        )

    async def get_range(
        self, key: str, start: int, end: int | None = None
    ) -> StreamedObject:
        raise StorageNotFoundError("object was not found in object storage")

    async def put_stream(
        self, key: str, stream: BinaryIO, *, size_hint: int | None = None
    ) -> PutResult:
        data = stream.read()
        self.put(key, data)
        return PutResult(
            key=key, sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data)
        )

    async def put_conditional(
        self, key: str, stream: BinaryIO, *, size_hint: int | None = None
    ) -> PutResult:
        return await self.put_stream(key, stream, size_hint=size_hint)

    async def list_objects(
        self, prefix: str = "", *, delimiter: str | None = None
    ) -> AsyncIterator[ObjectEntry]:
        if prefix in self.fail_list_prefixes:
            raise StorageError("object storage operation failed")
        if prefix == "" and self.on_first_list is not None:
            hook, self.on_first_list = self.on_first_list, None
            hook()  # type: ignore[operator]
        fail_after = self.fail_list_after.get(prefix)
        emitted = 0
        for key in sorted(self.objects):
            if not key.startswith(prefix) or key in self.not_listed:
                continue
            if fail_after is not None and emitted >= fail_after:
                raise StorageError("object storage operation failed")
            emitted += 1
            yield ObjectEntry(
                key=key,
                size_bytes=len(self.objects[key]),
                last_modified=self.last_modified.get(key),
                etag=None if key in self.omit_etag_keys else f'"etag-{key}"',
            )

    async def list_multipart_uploads(
        self, prefix: str = ""
    ) -> AsyncIterator[MultipartUploadEntry]:
        for upload in self.uploads:
            if upload.key.startswith(prefix):
                yield upload

    async def abort_multipart_upload(self, key: str, upload_id: str) -> None:
        self.aborted.append((key, upload_id))
        self.uploads = [
            upload
            for upload in self.uploads
            if not (upload.key == key and upload.upload_id == upload_id)
        ]

    async def delete(self, key: str) -> None:
        self.delete_order.append(key)
        self.objects.pop(key, None)
        self.last_modified.pop(key, None)

    async def copy(self, source_key: str, destination_key: str) -> ObjectHead:
        self.objects[destination_key] = self.objects[source_key]
        head = await self.head(destination_key)
        assert head is not None
        return head


@pytest.fixture
def store() -> FakeGcStore:
    return FakeGcStore()


@pytest.fixture
async def show(uow: UnitOfWork) -> Show:
    row = await uow.repository(Show).add(ShowFactory.build())
    await uow.commit()
    uow.session.expunge(row)
    return row


@pytest.fixture
async def episode(uow: UnitOfWork, show: Show) -> Episode:
    row = await uow.repository(Episode).add(
        EpisodeFactory.build(show_id=show.id, workspace=WORKSPACE)
    )
    await uow.commit()
    uow.session.expunge(row)
    return row


async def add_resource_row(
    uow: UnitOfWork, show: Show, *, sha: str, storage_path: str
) -> None:
    row = ShowResource(
        show_id=show.id,
        kind="font",
        name=f"Resource {sha[:8]}",
        filename="asset.ttf",
        mime="font/ttf",
        size_bytes=16,
        sha256=sha,
        storage_path=storage_path,
        details={},
        archived_at=None,
    )
    await uow.repository(ShowResource).add(row)
    await uow.commit()


def resource_service(uow: UnitOfWork, store: FakeGcStore) -> ResourceGcService:
    return ResourceGcService(
        uow,
        grace_days=7,
        resources_backend="s3",
        datasets_backend="s3",
        resources_store=store,
        datasets_store=store,
    )


def put_manifest(store: FakeGcStore, shas: list[str], *, age_days: float = 30.0) -> str:
    key = manifest_key(PREFIX, 1)
    body = json.dumps({"resources": [{"sha256": sha} for sha in shas]}).encode()
    store.put(key, body, age_days=age_days)
    return key


# --------------------------------------------------------------- resources


async def test_s3_resources_keep_referenced_and_sweep_aged_unreferenced(
    uow: UnitOfWork, show: Show, episode: Episode, store: FakeGcStore
) -> None:
    row_sha = "a" * 64
    manifest_sha = "b" * 64
    old_unreferenced = "c" * 64
    row_key = f"{show.id}/font/{row_sha}/asset.ttf"
    manifest_key_ref = f"{uuid4()}/font/{manifest_sha}/other.ttf"
    old_key = f"{uuid4()}/font/{old_unreferenced}/old.ttf"
    recent_key = f"{uuid4()}/font/{'d' * 64}/recent.ttf"
    store.put(row_key, b"row-bytes", age_days=30)
    store.put(manifest_key_ref, b"manifest-bytes", age_days=30)
    store.put(old_key, b"old-bytes", age_days=30)
    store.put(recent_key, b"recent-bytes", age_days=1)
    put_manifest(store, [manifest_sha])
    await add_resource_row(uow, show, sha=row_sha, storage_path=row_key)

    result = await resource_service(uow, store).sweep()

    assert result.deleted == 1
    assert result.referenced == 2
    assert old_key not in store.objects
    assert row_key in store.objects
    assert manifest_key_ref in store.objects
    assert recent_key in store.objects


async def test_s3_resources_second_run_deletes_nothing(
    uow: UnitOfWork, episode: Episode, store: FakeGcStore
) -> None:
    key = f"{uuid4()}/font/{'e' * 64}/old.ttf"
    store.put(key, b"old", age_days=30)
    put_manifest(store, [])

    service = resource_service(uow, store)
    first = await service.sweep()
    second = await service.sweep()

    assert first.deleted == 1
    assert second.deleted == 0
    assert second.bytes_freed == 0


async def test_s3_resources_partial_listing_deletes_nothing(
    uow: UnitOfWork, episode: Episode, store: FakeGcStore
) -> None:
    first_key = f"{uuid4()}/font/{'f' * 64}/a.ttf"
    second_key = f"{uuid4()}/font/{'1' * 64}/b.ttf"
    store.put(first_key, b"a", age_days=30)
    store.put(second_key, b"b", age_days=30)
    put_manifest(store, [])
    store.fail_list_after = {"": 1}

    result = await resource_service(uow, store).sweep()

    assert result.deleted == 0
    assert first_key in store.objects and second_key in store.objects
    assert any("nothing was deleted" in warning for warning in result.warnings)


async def test_s3_resources_manifest_get_failure_deletes_nothing(
    uow: UnitOfWork, episode: Episode, store: FakeGcStore
) -> None:
    key = f"{uuid4()}/font/{'2' * 64}/old.ttf"
    store.put(key, b"old", age_days=30)
    manifest = put_manifest(store, ["3" * 64])
    store.fail_get_keys = {manifest}

    result = await resource_service(uow, store).sweep()

    assert result.deleted == 0
    assert key in store.objects
    assert any("manifest" in warning for warning in result.warnings)


async def test_s3_resources_malformed_manifest_record_deletes_nothing(
    uow: UnitOfWork, episode: Episode, store: FakeGcStore
) -> None:
    key = f"{uuid4()}/font/{'4' * 64}/old.ttf"
    store.put(key, b"old", age_days=30)
    store.put(
        manifest_key(PREFIX, 1),
        json.dumps({"resources": [{"sha256": "5" * 64}, {"name": "no sha"}]}).encode(),
        age_days=30,
    )

    result = await resource_service(uow, store).sweep()

    assert result.deleted == 0
    assert key in store.objects


async def test_s3_resources_missing_etag_in_listing_keeps_candidate(
    uow: UnitOfWork, episode: Episode, store: FakeGcStore
) -> None:
    """Strict re-HEAD: a fact missing on either side is a mismatch (keep)."""

    key = f"{uuid4()}/font/{'9' * 64}/old.ttf"
    store.put(key, b"old-bytes", age_days=30)
    put_manifest(store, [])
    store.omit_etag_keys = {key}  # listing has no ETag; HEAD does

    result = await resource_service(uow, store).sweep()

    assert result.deleted == 0
    assert key in store.objects


async def test_s3_resources_rehead_mismatch_keeps_candidate(
    uow: UnitOfWork, episode: Episode, store: FakeGcStore
) -> None:
    key = f"{uuid4()}/font/{'6' * 64}/old.ttf"
    store.put(key, b"old-bytes", age_days=30)
    put_manifest(store, [])
    store.head_override[key] = ObjectHead(
        key=key,
        size_bytes=999,  # listing said len(b"old-bytes"); shape changed
        last_modified=store.last_modified[key],
        etag=f'"etag-{key}"',
    )

    result = await resource_service(uow, store).sweep()

    assert result.deleted == 0
    assert key in store.objects


async def test_s3_resources_unresolved_episode_aborts_all(
    uow: UnitOfWork, show: Show, store: FakeGcStore
) -> None:
    legacy = await uow.repository(Episode).add(
        EpisodeFactory.build(show_id=show.id, workspace="")
    )
    await uow.repository(Source).add(
        SourceFactory.build(
            episode_id=legacy.id, path="shows/gone/episode/angles/a.mp4", root=""
        )
    )
    await uow.commit()
    key = f"{uuid4()}/font/{'7' * 64}/old.ttf"
    store.put(key, b"old", age_days=30)

    result = await resource_service(uow, store).sweep()

    assert result.deleted == 0
    assert key in store.objects
    assert any("could not be resolved" in warning for warning in result.warnings)


async def test_s3_datasets_orphan_sweep(
    uow: UnitOfWork, episode: Episode, store: FakeGcStore
) -> None:
    live_key = f"{PREFIX}/analysis/edit/revisions/000001.fcproj"
    orphan_key = f"{workspace_prefix_for('shows/gone/deleted-episode')}/episode.toml"
    fresh_orphan = f"{workspace_prefix_for('shows/gone/fresh-episode')}/episode.toml"
    store.put(live_key, b"live", age_days=30)
    store.put(orphan_key, b"orphan", age_days=30)
    store.put(fresh_orphan, b"fresh", age_days=1)
    put_manifest(store, [])

    result = await resource_service(uow, store).sweep()

    assert orphan_key not in store.objects
    assert live_key in store.objects
    assert fresh_orphan in store.objects
    assert result.deleted == 1


async def test_s3_resources_aborts_stale_multipart_uploads(
    uow: UnitOfWork, episode: Episode, store: FakeGcStore
) -> None:
    store.uploads = [
        MultipartUploadEntry(
            key=f"{uuid4()}/font/big.bin", upload_id="old-upload", initiated=aged(3)
        ),
        MultipartUploadEntry(
            key=f"{uuid4()}/font/big2.bin", upload_id="fresh-upload", initiated=aged(0)
        ),
    ]
    put_manifest(store, [])

    result = await resource_service(uow, store).sweep()

    assert len(store.aborted) == 1
    assert store.aborted[0][1] == "old-upload"
    assert any("aborted 1 incomplete multipart" in w for w in result.warnings)


async def test_s3_resources_multipart_scoped_and_deduped(
    uow: UnitOfWork, episode: Episode, store: FakeGcStore
) -> None:
    """Bucket-wide listing must not abort other roots' uploads, nor twice."""
    res_key = f"{uuid4()}/font/big.bin"
    ds_key = "datasets/shows/s/ep/angles/big.mp4"
    store.uploads = [
        MultipartUploadEntry(key=res_key, upload_id="res-old", initiated=aged(3)),
        MultipartUploadEntry(key=ds_key, upload_id="ds-old", initiated=aged(3)),
        MultipartUploadEntry(
            key="exports/whatever/big.mp4", upload_id="exp-old", initiated=aged(3)
        ),
        MultipartUploadEntry(
            key="models/voice.onnx", upload_id="models-old", initiated=aged(3)
        ),
        MultipartUploadEntry(
            key="runs/asd/r/big.pt", upload_id="runs-old", initiated=aged(3)
        ),
    ]
    put_manifest(store, [])

    result = await resource_service(uow, store).sweep()

    assert sorted(store.aborted) == sorted([(res_key, "res-old"), (ds_key, "ds-old")])
    assert any("aborted 2 incomplete multipart" in w for w in result.warnings)


async def test_s3_resources_promote_committed_mid_sweep_is_kept(
    uow: UnitOfWork, episode: Episode, store: FakeGcStore
) -> None:
    """A row committed during listing is seen by the pre-delete refresh."""
    import os

    import psycopg

    from app.core.ids import new_uuid7

    url = os.environ.get(
        "DOSSIER_TEST_DATABASE_URL",
        "postgresql+psycopg://dossier:devpassword@127.0.0.1:55432/dossier_test",
    )
    dsn = url.replace("postgresql+psycopg://", "postgresql://")
    sha = "a5" * 32
    raced_show_id = new_uuid7()
    key = f"{raced_show_id}/font/{sha}/asset.ttf"
    with psycopg.connect(dsn) as conn, conn.cursor() as cursor:
        cursor.execute(
            "INSERT INTO show (id, name) VALUES (%s, %s)",
            (raced_show_id, f"Raced {raced_show_id.hex[:8]}"),
        )
        conn.commit()
    store.put(key, b"promoted-bytes", age_days=30)
    put_manifest(store, [])

    def _commit_row() -> None:
        with psycopg.connect(dsn) as conn, conn.cursor() as cursor:
            cursor.execute(
                "INSERT INTO show_resource "
                "(show_id, kind, name, filename, mime, size_bytes, sha256, "
                "storage_path, metadata, archived_at) VALUES "
                "(%s,'font','Raced','asset.ttf','font/ttf',14,%s,%s,'{}'::jsonb,NULL)",
                (raced_show_id, sha, key),
            )
            conn.commit()

    store.on_first_list = _commit_row
    try:
        result = await resource_service(uow, store).sweep()
        assert result.deleted == 0
        assert key in store.objects
    finally:
        with psycopg.connect(dsn) as conn, conn.cursor() as cursor:
            cursor.execute("DELETE FROM show_resource WHERE sha256 = %s", (sha,))
            cursor.execute("DELETE FROM show WHERE id = %s", (raced_show_id,))
            conn.commit()


async def test_s3_resources_result_is_counts_only(
    uow: UnitOfWork, episode: Episode, store: FakeGcStore, tmp_path: Path
) -> None:
    key = f"{uuid4()}/font/{'8' * 64}/old.ttf"
    store.put(key, b"old", age_days=30)
    put_manifest(store, [])

    result = await resource_service(uow, store).sweep()

    assert str(tmp_path) not in repr(result)
    assert all(isinstance(value, int) for value in result.counts().values())


# ----------------------------------------------------------------- exports


def export_service(uow: UnitOfWork, store: FakeGcStore, **overrides: object) -> ExportGcService:
    return ExportGcService(
        uow,
        retention_days=int(overrides.get("retention_days", 30)),  # type: ignore[arg-type]
        temp_grace_days=1,
        exports_backend="s3",
        datasets_backend="s3",
        exports_store=store,
        datasets_store=store,
    )


def put_unit(
    store: FakeGcStore, episode_id: UUID, revision: int, name: str, *, age_days: float
) -> tuple[str, str]:
    generation = uuid4().hex
    marker = export_marker_key(episode_id, revision, name)
    media = export_media_key(episode_id, revision, name, generation)
    store.put(marker, json.dumps({"generation": generation}).encode(), age_days=age_days)
    store.put(media, b"media-bytes", age_days=age_days)
    return marker, media


async def test_s3_exports_marker_first_unit_deletion(
    uow: UnitOfWork, store: FakeGcStore
) -> None:
    marker, media = put_unit(store, uuid4(), 3, "ep.mp4", age_days=40)

    result = await export_service(uow, store).sweep()

    assert result.seen == 1
    assert result.deleted == 2
    assert marker not in store.objects and media not in store.objects
    assert store.delete_order == [marker, media]


async def test_s3_exports_fresh_unit_and_zero_retention_kept(
    uow: UnitOfWork, store: FakeGcStore
) -> None:
    marker, media = put_unit(store, uuid4(), 1, "ep.mp4", age_days=1)

    fresh = await export_service(uow, store).sweep()
    assert fresh.deleted == 0 and marker in store.objects

    zero = await export_service(uow, store, retention_days=0).sweep()
    assert zero.seen == 1 and zero.deleted == 0
    assert marker in store.objects and media in store.objects


async def test_s3_exports_orphan_kept_when_marker_published_mid_sweep(
    uow: UnitOfWork, store: FakeGcStore
) -> None:
    """A marker PUT after the listing snapshot protects its media."""
    episode_id = uuid4()
    generation = uuid4().hex
    media = export_media_key(episode_id, 2, "raced.mp4", generation)
    marker = export_marker_key(episode_id, 2, "raced.mp4")
    store.put(media, b"media", age_days=2)
    store.put(marker, json.dumps({"generation": generation}).encode(), age_days=0)
    store.not_listed = {marker}  # published after the snapshot listing

    result = await export_service(uow, store).sweep()

    assert media in store.objects
    assert result.deleted == 0


async def test_s3_exports_orphan_swept_when_marker_names_other_generation(
    uow: UnitOfWork, store: FakeGcStore
) -> None:
    episode_id = uuid4()
    media = export_media_key(episode_id, 2, "old-gen.mp4", uuid4().hex)
    marker = export_marker_key(episode_id, 2, "old-gen.mp4")
    store.put(media, b"media", age_days=2)
    store.put(
        marker,
        json.dumps({"generation": uuid4().hex}).encode(),
        age_days=0,
    )
    store.not_listed = {marker}

    result = await export_service(uow, store).sweep()

    assert media not in store.objects
    assert result.deleted == 1


async def test_s3_exports_orphan_media_sweep_by_temp_age(
    uow: UnitOfWork, store: FakeGcStore
) -> None:
    episode_id = uuid4()
    stale = export_media_key(episode_id, 2, "lost.mp4", uuid4().hex)
    fresh = export_media_key(episode_id, 2, "new.mp4", uuid4().hex)
    store.put(stale, b"stale", age_days=2)
    store.put(fresh, b"fresh", age_days=0)

    result = await export_service(uow, store).sweep()

    assert stale not in store.objects
    assert fresh in store.objects
    assert result.deleted == 1


async def test_s3_exports_live_proxy_is_not_a_retention_unit(
    uow: UnitOfWork, store: FakeGcStore
) -> None:
    episode_id = uuid4()
    source_id = uuid4()
    generation = uuid4().hex
    marker = proxy_marker_key(episode_id, source_id)
    media = proxy_media_key(episode_id, source_id, generation)
    store.put(marker, json.dumps({"generation": generation}).encode(), age_days=40)
    store.put(media, b"proxy", age_days=40)

    result = await export_service(uow, store).sweep()

    assert result.seen == 0
    assert result.deleted == 0
    assert marker in store.objects and media in store.objects


async def test_s3_exports_marker_read_failure_deletes_nothing(
    uow: UnitOfWork, store: FakeGcStore
) -> None:
    marker, media = put_unit(store, uuid4(), 1, "ep.mp4", age_days=40)
    store.fail_get_keys = {marker}

    result = await export_service(uow, store).sweep()

    assert result.deleted == 0
    assert marker in store.objects and media in store.objects
    assert any("marker" in warning for warning in result.warnings)


async def test_s3_exports_malformed_marker_deletes_nothing(
    uow: UnitOfWork, store: FakeGcStore
) -> None:
    episode_id = uuid4()
    marker = export_marker_key(episode_id, 1, "ep.mp4")
    media = export_media_key(episode_id, 1, "ep.mp4", uuid4().hex)
    store.put(marker, b'{"name": "no generation"}', age_days=40)
    store.put(media, b"media", age_days=40)

    result = await export_service(uow, store).sweep()

    assert result.deleted == 0
    assert marker in store.objects and media in store.objects


async def test_s3_exports_listing_failure_deletes_nothing(
    uow: UnitOfWork, store: FakeGcStore
) -> None:
    marker, media = put_unit(store, uuid4(), 1, "ep.mp4", age_days=40)
    store.fail_list_prefixes = {"exports/"}

    result = await export_service(uow, store).sweep()

    assert result.deleted == 0
    assert marker in store.objects and media in store.objects


async def test_s3_exports_idempotent_rerun(uow: UnitOfWork, store: FakeGcStore) -> None:
    put_unit(store, uuid4(), 1, "ep.mp4", age_days=40)
    service = export_service(uow, store)

    first = await service.sweep()
    second = await service.sweep()

    assert first.deleted == 2
    assert second.deleted == 0
    assert second.bytes_freed == 0


async def test_s3_exports_sweeps_dataset_edit_temps(
    uow: UnitOfWork, store: FakeGcStore
) -> None:
    stale = f"{PREFIX}/analysis/edit/revisions/.000001.fcproj.tmp-{'a' * 32}"
    fresh = f"{PREFIX}/analysis/edit/revisions/.000002.fcproj.tmp-{'b' * 32}"
    staging = f"{PREFIX}/analysis/edit/.staging/job-1/project.fcproj"
    store.put(stale, b"temp", age_days=2)
    store.put(fresh, b"temp", age_days=0)
    store.put(staging, b"temp", age_days=2)

    result = await export_service(uow, store).sweep()

    assert stale not in store.objects
    assert staging not in store.objects
    assert fresh in store.objects
    assert result.deleted == 2
