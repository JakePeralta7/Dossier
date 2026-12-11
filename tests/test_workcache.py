"""Phase 4: managed masters on the object store + working-set cache.

The bucket is the shared in-memory ``FakeObjectStore`` (counting GETs/PUTs);
services get it injected, which is the only production code path.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

import anyio
import pytest

from app.config import settings
from app.core.exceptions import (
    InvalidOperationError,
    StorageError,
    StorageNotFoundError,
)
from app.edit.proxy import sidecar_bytes, sidecar_document
from app.edit.ticks import rate_fraction, seconds_to_ticks
from app.media.probe import AudioInfo, ProbeResult, VideoInfo, probe_async
from app.media.storage import UploadItem
from app.models.episode import Episode
from app.models.show import Show
from app.models.show_resource import ShowResource
from app.models.source import Source
from app.models.speaker_turn import SpeakerTurn
from app.repositories.episode import EpisodeRepository, SourceRepository
from app.repositories.resource import ResourceRepository
from app.repositories.track import SpeakerTurnRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services import edit_build as edit_build_module
from app.services.edit_build import EditBuildService
from app.services.edit_exports import EditExportService
from app.services.edit_projects import EditProjectService
from app.services.edit_sessions import EditSessionService
from app.services.ingest import IngestService
from app.services.media import MediaService
from app.services.paths import (
    audio_cache_key,
    audio_cache_sidecar_key,
    proxy_marker_key,
    proxy_media_key,
    workspace_prefix_for,
)
from app.services.shows import ShowService
from app.services.tracks import TrackService, _SourceRef
from app.storage.base import StreamedObject
from app.storage.cache import CacheRequest, WorkingSetCache
from tests.factories import EpisodeFactory, ShowFactory
from tests.fakes import CountingStore as _SharedCountingStore
from tests.filmcraft_fakes import FakeRunner
from tests.media_fixtures import make_bundle, make_video, require_ffmpeg

WORKSPACE = "episodes/ep-one"


class CountingStore(_SharedCountingStore):
    """Fake bucket counting GETs, optionally failing PUTs mid-sequence."""

    def __init__(self, *_args: object, fail_put_at: int | None = None) -> None:
        super().__init__(fail_put_at=fail_put_at)


@pytest.fixture
def bucket(tmp_path: Path) -> CountingStore:
    return CountingStore()


@pytest.fixture
def cache(tmp_path: Path) -> WorkingSetCache:
    return WorkingSetCache(tmp_path / "cache", max_bytes=10 * 1024 * 1024)


async def put_bytes(store: CountingStore, key: str, data: bytes) -> str:
    result = await store.put_stream(key, io.BytesIO(data), size_hint=len(data))
    return result.sha256


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


async def list_keys(store: CountingStore, prefix: str) -> list[str]:
    return sorted(
        [entry.key async for entry in store.list_objects(prefix) if not entry.is_prefix]
    )


# ------------------------------------------------------------ cache unit tests


async def test_materialize_fills_verifies_and_hits(
    bucket: CountingStore, cache: WorkingSetCache
) -> None:
    digest = await put_bytes(bucket, "datasets/x/angles/cam.mp4", b"master-bytes")

    path = await cache.materialize(
        bucket, "datasets/x/angles/cam.mp4", expect_sha256=digest
    )

    assert path == cache.path_for("datasets/x/angles/cam.mp4")
    assert path.read_bytes() == b"master-bytes"
    assert bucket.get_count == 1

    again = await cache.materialize(
        bucket, "datasets/x/angles/cam.mp4", expect_sha256=digest
    )
    assert again == path
    assert bucket.get_count == 1  # HEAD+SHA hit: no refetch


async def test_corrupt_cache_same_size_is_refetched(
    bucket: CountingStore, cache: WorkingSetCache
) -> None:
    digest = await put_bytes(bucket, "datasets/x/cam.mp4", b"master-bytes!")
    path = await cache.materialize(bucket, "datasets/x/cam.mp4", expect_sha256=digest)

    corrupted = bytearray(path.read_bytes())
    corrupted[0] ^= 0xFF
    path.write_bytes(bytes(corrupted))
    assert path.stat().st_size == len(b"master-bytes!")

    repaired = await cache.materialize(
        bucket, "datasets/x/cam.mp4", expect_sha256=digest
    )
    assert repaired.read_bytes() == b"master-bytes!"
    assert bucket.get_count == 2


async def test_corrupt_cache_wrong_size_is_refetched(
    bucket: CountingStore, cache: WorkingSetCache
) -> None:
    await put_bytes(bucket, "datasets/x/cam.mp4", b"master-bytes")
    path = await cache.materialize(bucket, "datasets/x/cam.mp4")
    path.write_bytes(b"short")

    repaired = await cache.materialize(bucket, "datasets/x/cam.mp4")
    assert repaired.read_bytes() == b"master-bytes"


async def test_bucket_object_replaced_invalidates_cache(
    bucket: CountingStore, cache: WorkingSetCache
) -> None:
    await put_bytes(bucket, "datasets/x/cam.mp4", b"version-one")
    path = await cache.materialize(bucket, "datasets/x/cam.mp4")
    # Replace the bucket object and force a distinct LastModified.
    await put_bytes(bucket, "datasets/x/cam.mp4", b"version-two!")
    from datetime import UTC, datetime, timedelta

    bucket.last_modified["datasets/x/cam.mp4"] = datetime.now(UTC) + timedelta(seconds=10)

    refreshed = await cache.materialize(bucket, "datasets/x/cam.mp4")
    assert refreshed == path
    assert refreshed.read_bytes() == b"version-two!"


async def test_materialize_missing_object_and_size_mismatch(
    bucket: CountingStore, cache: WorkingSetCache
) -> None:
    with pytest.raises(StorageNotFoundError):
        await cache.materialize(bucket, "datasets/absent.mp4")

    await put_bytes(bucket, "datasets/x/cam.mp4", b"12345")
    with pytest.raises(StorageError):
        await cache.materialize(bucket, "datasets/x/cam.mp4", expect_size=99)
    assert not cache.path_for("datasets/x/cam.mp4").exists()


async def test_download_size_mismatch_is_rejected(
    tmp_path: Path, cache: WorkingSetCache
) -> None:
    class ShortStore(CountingStore):
        async def get_stream(self, key: str) -> StreamedObject:
            return StreamedObject(stream=io.BytesIO(b"short"), size_bytes=5)

    store = ShortStore()
    await put_bytes(store, "datasets/x/cam.mp4", b"much-longer-master")
    with pytest.raises(StorageError):
        await cache.materialize(store, "datasets/x/cam.mp4")
    assert not cache.path_for("datasets/x/cam.mp4").exists()


async def test_pin_prevents_eviction_and_refcounts(
    bucket: CountingStore, cache: WorkingSetCache
) -> None:
    await put_bytes(bucket, "datasets/a.mp4", b"aaaa")
    await put_bytes(bucket, "datasets/b.mp4", b"bbbb")
    pinned_path = await cache.materialize(bucket, "datasets/a.mp4")
    other = await cache.materialize(bucket, "datasets/b.mp4")

    cache.pin([pinned_path, pinned_path])
    cache.evict(max_bytes=4)
    assert pinned_path.is_file()
    assert not other.exists()

    cache.unpin([pinned_path])
    cache.evict(max_bytes=0)
    assert pinned_path.is_file()  # one reference remains

    cache.unpin([pinned_path])
    cache.evict(max_bytes=0)
    assert not pinned_path.is_file()


async def test_lru_evicts_unpinned_oldest_first(
    bucket: CountingStore, cache: WorkingSetCache
) -> None:
    paths: dict[str, Path] = {}
    for name in ("old", "mid", "new"):
        await put_bytes(bucket, f"datasets/{name}.mp4", name.encode())
        paths[name] = await cache.materialize(bucket, f"datasets/{name}.mp4")
    now = time.time()
    os.utime(paths["old"], (now - 300, now - 300))
    os.utime(paths["mid"], (now - 200, now - 200))
    os.utime(paths["new"], (now - 100, now - 100))

    removed = cache.evict(max_bytes=6)

    assert removed == 1
    assert not paths["old"].exists()
    assert paths["mid"].is_file() and paths["new"].is_file()


async def test_preflight_fails_before_fill_when_over_capacity(tmp_path: Path) -> None:
    store = CountingStore()
    await put_bytes(store, "datasets/big.mp4", b"x" * 64)
    tiny = WorkingSetCache(tmp_path / "tiny", max_bytes=16)

    with pytest.raises(InvalidOperationError, match="working-set cache limit"):
        await tiny.pin_and_materialize([CacheRequest(store, "datasets/big.mp4")])

    assert store.get_count == 0
    assert not tiny.path_for("datasets/big.mp4").exists()
    assert tiny.pinned_paths() == frozenset()


async def test_concurrent_pins_sum_against_capacity(
    bucket: CountingStore, cache: WorkingSetCache
) -> None:
    await put_bytes(bucket, "datasets/a.mp4", b"a" * 100)
    await put_bytes(bucket, "datasets/b.mp4", b"b" * 100)
    limited = WorkingSetCache(cache.root, max_bytes=150)

    paths = await limited.pin_and_materialize(
        [CacheRequest(bucket, "datasets/a.mp4")]
    )
    assert limited.pinned_paths() == frozenset(paths)
    with pytest.raises(InvalidOperationError, match="working-set cache limit"):
        await limited.pin_and_materialize([CacheRequest(bucket, "datasets/b.mp4")])
    # The failed second job took no pin: only the first job's path is held.
    assert limited.pinned_paths() == frozenset(paths)
    limited.unpin(paths)


async def test_unpin_on_cancellation(bucket: CountingStore, cache: WorkingSetCache) -> None:
    await put_bytes(bucket, "datasets/a.mp4", b"aaaa")
    entered = anyio.Event()

    async def hold() -> None:
        async with cache.pinned([CacheRequest(bucket, "datasets/a.mp4")]):
            entered.set()
            await anyio.sleep_forever()  # noqa: ASYNC110 - cancelled below

    with anyio.CancelScope() as scope:
        async with anyio.create_task_group() as group:
            group.start_soon(hold)
            await entered.wait()
            scope.cancel()
    assert cache.pinned_paths() == frozenset()
    assert cache.path_for("datasets/a.mp4").is_file()


# ------------------------------------------------------------ ingest on the store


async def test_managed_upload_puts_masters_to_bucket_only(
    uow: UnitOfWork, tmp_path: Path, bucket: CountingStore, cache: WorkingSetCache
) -> None:
    require_ffmpeg()
    datasets_dir = tmp_path / "datasets"
    source_bundle = make_bundle(tmp_path / "source", spec=True)
    show = await ShowService(uow).create("Phase4 Show")
    service = IngestService(
        uow,
        datasets_dir=datasets_dir,
        upload_dir=tmp_path / "uploads",
        store=bucket,
        cache=cache,
    )
    items = [
        {
            "filename": f"MyEpisode/{path.relative_to(source_bundle).as_posix()}",
            "data": path.read_bytes(),
        }
        for path in sorted(source_bundle.rglob("*"))
        if path.is_file()
    ]
    from app.media.storage import UploadItem

    episode = await service.create_from_upload(
        show.id,
        "Uploaded",
        [UploadItem(item["filename"], io.BytesIO(item["data"])) for item in items],
    )

    assert episode.status == "ready"
    assert episode.workspace.startswith("shows/phase4-show/uploaded-")
    suffix = episode.workspace.rsplit("-", 1)[1]
    assert suffix == episode.id.hex
    for item in episode.sources:
        key = f"datasets/{item.path}"
        head = await bucket.head(key)
        assert head is not None, key
        streamed = await bucket.get_stream(key)
        try:
            object_bytes = streamed.stream.read()
        finally:
            streamed.stream.close()
        if item.sha256:
            assert item.sha256 == sha(object_bytes)
        # Masters never land on the datasets volume in s3 mode.
        assert not (datasets_dir / item.path).is_file()
    # episode.toml is both an object and the local training mirror.
    prefix = workspace_prefix_for(episode.workspace)
    assert await bucket.head(f"{prefix}/episode.toml") is not None
    assert (datasets_dir / episode.workspace / "episode.toml").is_file()
    # Staging is cleaned either way.
    assert list((tmp_path / "uploads").iterdir()) == []


def _upload_items(source: Path) -> list[UploadItem]:
    return [
        UploadItem(
            filename=f"bundle/{path.relative_to(source).as_posix()}",
            stream=io.BytesIO(path.read_bytes()),
        )
        for path in sorted(source.rglob("*"))
        if path.is_file()
    ]


async def test_managed_ingest_dedupe_and_slug_collision(
    uow: UnitOfWork, tmp_path: Path, bucket: CountingStore, cache: WorkingSetCache
) -> None:
    require_ffmpeg()
    datasets_dir = tmp_path / "datasets"
    show = await ShowService(uow).create("Collision Show")
    service = IngestService(
        uow,
        datasets_dir=datasets_dir,
        upload_dir=tmp_path / "uploads",
        store=bucket,
        cache=cache,
    )
    first_bundle = make_bundle(datasets_dir / "incoming-one" / "bundle", spec=True)
    first = await service.create_from_upload(show.id, "Same Title", _upload_items(first_bundle))
    keys_after_first = await list_keys(bucket, "datasets/shows/")

    # The identical bundle dedupes to the same episode without new objects.
    again = await service.create_from_upload(show.id, "Same Title", _upload_items(first_bundle))
    assert again.id == first.id
    keys_after_again = await list_keys(bucket, "datasets/shows/")
    assert keys_after_again == keys_after_first

    # A different bundle under the same slug lands in its own UUID prefix.
    second_bundle = make_bundle(datasets_dir / "incoming-two" / "bundle", spec=True)
    make_video(second_bundle / "angles" / "cam0.mp4", size=(176, 120))
    second = await service.create_from_upload(show.id, "Same Title", _upload_items(second_bundle))
    assert second.id != first.id
    assert second.workspace != first.workspace
    assert second.workspace.startswith(first.workspace.rsplit("-", 1)[0] + "-")
    for item in second.sources:
        assert await bucket.head(f"datasets/{item.path}") is not None


async def test_mid_put_failure_leaves_no_visible_episode(
    uow: UnitOfWork, tmp_path: Path, cache: WorkingSetCache
) -> None:
    require_ffmpeg()
    datasets_dir = tmp_path / "datasets"
    failing = CountingStore(fail_put_at=2)
    source_bundle = make_bundle(datasets_dir / "incoming" / "bundle", spec=True)
    show = await ShowService(uow).create("Failure Show")
    service = IngestService(
        uow,
        datasets_dir=datasets_dir,
        upload_dir=tmp_path / "uploads",
        store=failing,
        cache=cache,
    )

    with pytest.raises(StorageError):
        await service.create_from_upload(show.id, "Boom", _upload_items(source_bundle))

    episodes = await uow.repo(EpisodeRepository).list_for_show(show.id)
    assert len(episodes) == 1
    assert episodes[0].status == "failed"
    assert await uow.repo(SourceRepository).list_for_episode(episodes[0].id) == []
    leaked = await list_keys(failing, "datasets/shows/")
    assert leaked == []
    assert not (datasets_dir / "shows").exists() or not any(
        (datasets_dir / "shows").rglob("angles/*")
    )


# ------------------------------------------------------------ build/export pinning


def _install_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    result = ProbeResult(
        path=Path("program.mp4"),
        format_name="mp4",
        duration_s=10.0,
        size_bytes=1,
        video=VideoInfo(index=0, codec="h264", width=640, height=360, fps=25.0),
        audio=AudioInfo(index=1, codec="aac", sample_rate=48_000, channels=2),
    )

    async def fake_probe(path: Path | str) -> ProbeResult:
        return result

    monkeypatch.setattr(edit_build_module, "probe_async", fake_probe)


async def _build_episode(
    uow: UnitOfWork,
    *,
    bucket: CountingStore,
    with_brand: bool = False,
) -> tuple[Episode, str]:
    """Episode with bucket-only masters; returns (episode, brand key)."""

    show = await uow.repository(Show).add(ShowFactory.build())
    episode = await uow.repository(Episode).add(
        EpisodeFactory.build(
            show_id=show.id, workspace=WORKSPACE, title="Episode One", duration_s=10.0
        )
    )
    for key, name, role in (
        ("program", "program.mp4", "program"),
        ("cam-1", "cam-1.mp4", ""),
    ):
        data = f"fake-{name}".encode()
        stored_path = f"{WORKSPACE}/angles/{name}"
        digest = await put_bytes(bucket, f"datasets/{stored_path}", data)
        await uow.repo(SourceRepository).add(
            Source(
                episode_id=episode.id,
                kind="angle",
                key=key,
                path=stored_path,
                role=role,
                sha256=digest,
            )
        )
    await uow.repo(SpeakerTurnRepository).add(
        SpeakerTurn(
            episode_id=episode.id,
            cluster="S0",
            start_s=0.0,
            end_s=2.5,
            origin="model",
            confidence=1.0,
        )
    )
    brand_key = ""
    if with_brand:
        brand = b"brand-image-bytes"
        brand_key = f"{show.id}/brand/{sha(brand)}/brand.png"
        await put_bytes(bucket, brand_key, brand)
        await uow.repo(ResourceRepository).add(
            ShowResource(
                show_id=show.id,
                kind="brand",
                name="Brand",
                filename="brand.png",
                mime="image/png",
                size_bytes=len(brand),
                sha256=sha(brand),
                storage_path=brand_key,
                details={},
            )
        )
    await uow.commit()
    return episode, brand_key


async def test_build_materializes_pin_set_at_cache_paths(
    uow: UnitOfWork,
    tmp_path: Path,
    bucket: CountingStore,
    cache: WorkingSetCache,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_probe(monkeypatch)
    episode, brand_key = await _build_episode(uow, bucket=bucket, with_brand=True)
    runner = FakeRunner()
    service = EditBuildService(
        uow,
        datasets_dir=tmp_path / "datasets",
        resources_dir=tmp_path / "resources",
        runner=runner,
        store=bucket,
        resources_store=bucket,
        cache=cache,
    )

    outcome = await service.build(episode.id)

    assert outcome.revision == 1
    import_paths = [
        Path(command["params"]["paths"][0])
        for command in runner.scripts[0]
        if command["id"] == "file.import"
    ]
    assert import_paths
    for path in import_paths:
        assert path.is_relative_to(cache.root)
        assert path.is_file()
    assert cache.path_for(brand_key, cache_relpath=f"resources/{brand_key}") in import_paths
    # Pins released after the job (files remain as unpinned LRU entries).
    assert cache.pinned_paths() == frozenset()


async def test_build_preflight_failure_aborts_before_cli(
    uow: UnitOfWork,
    tmp_path: Path,
    bucket: CountingStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_probe(monkeypatch)
    episode, _brand = await _build_episode(uow, bucket=bucket)
    tiny = WorkingSetCache(tmp_path / "tiny", max_bytes=4)
    runner = FakeRunner()
    service = EditBuildService(
        uow,
        datasets_dir=tmp_path / "datasets",
        resources_dir=tmp_path / "resources",
        runner=runner,
        store=bucket,
        resources_store=bucket,
        cache=tiny,
    )

    with pytest.raises(InvalidOperationError, match="working-set cache limit"):
        await service.build(episode.id)
    assert runner.scripts == []
    assert tiny.pinned_paths() == frozenset()


async def test_build_failure_unpins(
    uow: UnitOfWork,
    tmp_path: Path,
    bucket: CountingStore,
    cache: WorkingSetCache,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_probe(monkeypatch)
    episode, _brand = await _build_episode(uow, bucket=bucket)
    runner = FakeRunner(fail_on=(0, 2))
    service = EditBuildService(
        uow,
        datasets_dir=tmp_path / "datasets",
        resources_dir=tmp_path / "resources",
        runner=runner,
        store=bucket,
        resources_store=bucket,
        cache=cache,
    )

    with pytest.raises(InvalidOperationError, match="FilmCraft build failed"):
        await service.build(episode.id)
    assert cache.pinned_paths() == frozenset()


def _sequence_project_bytes(media_path: str | None = None) -> bytes:
    rate = rate_fraction(30.0)
    items: dict[str, Any] = {}
    if media_path is not None:
        items['1'] = {
            'kind': {'Media': {'media': {'File': {'path': media_path}}}}
        }
    items['4'] = {
        'kind': {
            'Sequence': {
                'settings': {
                    'width': 640,
                    'height': 360,
                    'frame_rate': {
                        'num': rate.numerator,
                        'den': rate.denominator,
                    },
                    'sample_rate': 48_000,
                },
                'video_tracks': [
                    {
                        'items': [
                            {
                                'start': seconds_to_ticks(0.0),
                                'duration': seconds_to_ticks(3.0),
                            }
                        ]
                    }
                ],
                'audio_tracks': [
                    {
                        'items': [
                            {
                                'start': 0,
                                'duration': seconds_to_ticks(3.0),
                            }
                        ]
                    }
                ],
                'caption_tracks': [],
            }
        }
    }
    document = {
        'format': 'filmcraft.project',
        'schema_version': 19,
        'project': {'items': items},
    }
    return json.dumps(document).encode()


async def test_export_repins_revision_media_before_cli(
    uow: UnitOfWork,
    tmp_path: Path,
    bucket: CountingStore,
    cache: WorkingSetCache,
) -> None:
    episode, _brand = await _build_episode(uow, bucket=bucket)
    projects = EditProjectService(
        uow, datasets_dir=tmp_path / "datasets", store=bucket
    )
    await projects.store(
        episode.id,
        content=_sequence_project_bytes(
            str(cache.path_for(f"datasets/{WORKSPACE}/angles/program.mp4"))
        ),
        source="worker",
        base_revision=None,
        schema_version=19,
        expected_head=None,
        manifest={},
    )
    await uow.commit()

    async def fake_probe(path: Path | str) -> ProbeResult:
        return ProbeResult(
            path=Path(path),
            format_name="mp4",
            duration_s=3.0,
            size_bytes=11,
            video=VideoInfo(
                index=0, codec="h264", width=640, height=360, fps=30.0, pix_fmt="yuv420p"
            ),
            audio=AudioInfo(index=1, codec="aac", sample_rate=48_000, channels=2),
        )

    runner = FakeRunner(export_bytes=b"fake-export")
    service = EditExportService(
        uow,
        datasets_dir=tmp_path / "datasets",
        exports_dir=tmp_path / "exports",
        resources_dir=tmp_path / "resources",
        runner=runner,
        probe=fake_probe,
        store=bucket,
        exports_store=bucket,
        resources_store=bucket,
        cache=cache,
    )
    outcome = await service.export(episode.id, 1, name="cut.mp4")

    assert outcome.name == "cut.mp4"
    assert runner.scripts  # the CLI ran after pinning
    master_cache = cache.path_for(f"datasets/{WORKSPACE}/angles/program.mp4")
    assert master_cache.is_file()
    assert cache.pinned_paths() == frozenset()


async def test_flac_extraction_reads_bucket_master_from_cache(
    uow: UnitOfWork,
    tmp_path: Path,
    bucket: CountingStore,
    cache: WorkingSetCache,
) -> None:
    require_ffmpeg()
    datasets_dir = tmp_path / "datasets"
    show = await uow.repository(Show).add(ShowFactory.build())
    episode = await uow.repository(Episode).add(
        EpisodeFactory.build(show_id=show.id, workspace=WORKSPACE)
    )
    master_file = make_video(tmp_path / "master.mp4", audio=True, duration=1.0)
    data = master_file.read_bytes()
    stored_path = f"{WORKSPACE}/angles/prog.mp4"
    await put_bytes(bucket, f"datasets/{stored_path}", data)
    source = await uow.repo(SourceRepository).add(
        Source(
            episode_id=episode.id,
            kind="angle",
            key="prog",
            path=stored_path,
            stream_index=1,
            sha256=sha(data),
        )
    )
    await uow.commit()
    uow.session.expunge(source)
    service = TrackService(
        uow, datasets_dir=datasets_dir, store=bucket, cache=cache
    )
    prefix = workspace_prefix_for(WORKSPACE)

    local, stream_index = await service._audio_input(  # noqa: SLF001
        datasets_dir / WORKSPACE, _SourceRef.of(source), workspace_prefix=prefix
    )

    assert stream_index is None and local.is_file()
    assert await bucket.head(audio_cache_key(prefix, source.id)) is not None
    sidecar = json.loads(
        (await bucket.get_stream(audio_cache_sidecar_key(prefix, source.id))).stream.read()
    )
    assert sidecar["sha256"] == sha(local.read_bytes())
    # The decoded-from master came through the cache, not a local copy.
    assert not (datasets_dir / stored_path).exists()


# ------------------------------------------------------------ playback + sessions


async def test_media_streams_bucket_master_and_prefers_flac(
    uow: UnitOfWork, tmp_path: Path, bucket: CountingStore
) -> None:
    show = await uow.repository(Show).add(ShowFactory.build())
    episode = await uow.repository(Episode).add(
        EpisodeFactory.build(show_id=show.id, workspace=WORKSPACE)
    )
    master_key = f"datasets/{WORKSPACE}/angles/cam.mp4"
    await put_bytes(bucket, master_key, b"master")
    source = await uow.repo(SourceRepository).add(
        Source(
            episode_id=episode.id,
            kind="angle",
            key="cam",
            path=f"{WORKSPACE}/angles/cam.mp4",
            sha256=sha(b"master"),
        )
    )
    flac_source = await uow.repo(SourceRepository).add(
        Source(
            episode_id=episode.id,
            kind="mic",
            key="speaker0",
            path=f"{WORKSPACE}/angles/cam.mp4",
            stream_index=1,
        )
    )
    await uow.commit()
    service = MediaService(uow, datasets_dir=tmp_path / "datasets", store=bucket)

    handle = await service.resolve(episode.id, source.id)
    assert handle.path is None and handle.key == master_key
    assert handle.size == len(b"master")

    # Stored stream source without a FLAC pair also streams the bucket master.
    flac_handle = await service.resolve(episode.id, flac_source.id)
    assert flac_handle.key == master_key

    # With a valid sidecar pair, the bucket FLAC wins.
    prefix = workspace_prefix_for(WORKSPACE)
    flac_data = b"flac-bytes"
    await put_bytes(bucket, audio_cache_key(prefix, flac_source.id), flac_data)
    await put_bytes(
        bucket,
        audio_cache_sidecar_key(prefix, flac_source.id),
        (
            json.dumps({"sha256": sha(flac_data), "size_bytes": len(flac_data)}) + "\n"
        ).encode(),
    )
    preferred = await service.resolve(episode.id, flac_source.id)
    assert preferred.key == audio_cache_key(prefix, flac_source.id)


async def test_media_reference_source_stays_on_filesystem(
    uow: UnitOfWork, tmp_path: Path, bucket: CountingStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unconverted reference rows fail visibly (no SMB in-place reads)."""

    from app.core.exceptions import NotFoundError

    root = tmp_path / "media-root"
    (root / "show").mkdir(parents=True)
    (root / "show" / "clip.mp4").write_bytes(b"reference")
    monkeypatch.setattr(settings, "media_roots", json.dumps(
        [{"name": "podcasts", "kind": "local", "path": str(root)}]
    ))
    show = await uow.repository(Show).add(ShowFactory.build())
    episode = await uow.repository(Episode).add(
        EpisodeFactory.build(
            show_id=show.id, workspace=WORKSPACE, storage="reference"
        )
    )
    source = await uow.repo(SourceRepository).add(
        Source(
            episode_id=episode.id,
            kind="angle",
            key="cam",
            path="show/clip.mp4",
            root="podcasts",
        )
    )
    await uow.commit()
    service = MediaService(uow, datasets_dir=tmp_path / "datasets", store=bucket)

    with pytest.raises(NotFoundError):
        await service.resolve(episode.id, source.id)


async def test_media_unconverted_reference_refuses_colliding_bucket_master(
    uow: UnitOfWork, tmp_path: Path, bucket: CountingStore
) -> None:
    """A HEAD hit at the derived key must not serve an unconverted row.

    Mirrors the tracks/edit digest-pin refusal: an unverified bucket
    object is never this reference row's master, even when its bytes
    would not match the row digest.
    """

    from app.core.exceptions import NotFoundError

    show = await uow.repository(Show).add(ShowFactory.build())
    episode = await uow.repository(Episode).add(
        EpisodeFactory.build(
            show_id=show.id, workspace=WORKSPACE, storage="reference"
        )
    )
    source = await uow.repo(SourceRepository).add(
        Source(
            episode_id=episode.id,
            kind="angle",
            key="cam",
            path="show/clip.mp4",
            root="podcasts",
            sha256=sha(b"reference-bytes"),
        )
    )
    await uow.commit()
    # Collision: an unrelated object already sits at datasets/<stored path>.
    await put_bytes(bucket, "datasets/show/clip.mp4", b"colliding-bytes")

    service = MediaService(uow, datasets_dir=tmp_path / "datasets", store=bucket)

    with pytest.raises(NotFoundError):
        await service.resolve(episode.id, source.id)
    assert await bucket.head("datasets/show/clip.mp4") is not None


def _canonical_project(media_path: str) -> bytes:
    return json.dumps(
        {
            "format": "filmcraft.project",
            "schema_version": 19,
            "project": {
                "items": {
                    "1": {
                        "id": 1,
                        "kind": {
                            "Media": {
                                "media": {
                                    "File": {"path": media_path},
                                    "info": {"duration": 1.0},
                                }
                            }
                        },
                    }
                },
                "saved_media_paths": {"1": {"media": media_path}},
            },
        }
    ).encode()


async def test_session_prepare_bucket_master_and_stream_fallback(
    uow: UnitOfWork,
    tmp_path: Path,
    bucket: CountingStore,
    cache: WorkingSetCache,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_ffmpeg()
    # Canonical cache spellings derive from settings in the API process.
    monkeypatch.setattr(settings, "storage_cache_dir", cache.root)
    datasets_dir = tmp_path / "datasets"
    show = await uow.repository(Show).add(ShowFactory.build())
    episode = await uow.repository(Episode).add(
        EpisodeFactory.build(show_id=show.id, workspace=WORKSPACE, title="Episode One")
    )
    master_file = make_video(tmp_path / "master.mp4", audio=True, duration=1.0)
    master_data = master_file.read_bytes()
    stored_path = f"{WORKSPACE}/angles/cam.mp4"
    master_key = f"datasets/{stored_path}"
    await put_bytes(bucket, master_key, master_data)
    source = await uow.repo(SourceRepository).add(
        Source(
            episode_id=episode.id,
            kind="angle",
            key="cam",
            path=stored_path,
            sha256=sha(master_data),
        )
    )
    await uow.commit()

    # Proxy generation in the bucket with a sidecar recording real facts.
    master_probe = await probe_async(master_file)
    proxy_file = make_video(tmp_path / "proxy.mp4", audio=True, duration=1.0)
    proxy_data = proxy_file.read_bytes()
    proxy_probe = await probe_async(proxy_file)
    generation = uuid4().hex
    document = sidecar_document(
        source_id=source.id,
        source=master_probe,
        proxy=proxy_probe,
        max_width=settings.proxy_max_width,
        created_at="2026-01-01T00:00:00Z",
    )
    await put_bytes(
        bucket, proxy_media_key(episode.id, source.id, generation), proxy_data
    )
    await put_bytes(
        bucket,
        proxy_marker_key(episode.id, source.id),
        sidecar_bytes({**document, "generation": generation}),
    )

    canonical = str(cache.path_for(master_key))
    projects = EditProjectService(uow, datasets_dir=datasets_dir, store=bucket)
    await projects.store(
        episode.id,
        content=_canonical_project(canonical),
        source="worker",
        base_revision=None,
        schema_version=19,
        expected_head=None,
        manifest={},
    )
    await uow.commit()

    service = EditSessionService(
        uow,
        datasets_dir=datasets_dir,
        resources_dir=tmp_path / "resources",
        datasets_store=bucket,
        exports_store=bucket,
        resources_store=bucket,
    )
    preparation = await service.prepare(episode.id)
    assert preparation.session is not None, preparation.missing_source_ids
    session = preparation.session
    (entry,) = session.media.values()
    assert entry.master is None
    assert entry.master_key == master_key

    served = await service.media(episode.id, entry.name, token=session.token)
    assert served.key == proxy_media_key(episode.id, source.id, generation)

    # Without the proxy marker the master fallback streams the bucket master.
    await bucket.delete(proxy_marker_key(episode.id, source.id))
    fallback = await service.media(episode.id, entry.name, token=session.token)
    assert fallback.key == master_key
    assert fallback.size_bytes == len(master_data)


# ------------------------------------------------------------ review fixes (C1/I1-I4)


async def _fake_export_probe(path: Path | str) -> ProbeResult:
    return ProbeResult(
        path=Path(path),
        format_name="mp4",
        duration_s=3.0,
        size_bytes=11,
        video=VideoInfo(
            index=0, codec="h264", width=640, height=360, fps=30.0, pix_fmt="yuv420p"
        ),
        audio=AudioInfo(index=1, codec="aac", sample_rate=48_000, channels=2),
    )


async def _store_export_revision(
    uow: UnitOfWork, tmp_path: Path, bucket: CountingStore, episode: Episode, content: bytes
) -> None:
    projects = EditProjectService(
        uow, datasets_dir=tmp_path / "datasets", store=bucket
    )
    await projects.store(
        episode.id,
        content=content,
        source="worker",
        base_revision=None,
        schema_version=19,
        expected_head=None,
        manifest={},
    )
    await uow.commit()


def _export_service(
    uow: UnitOfWork,
    tmp_path: Path,
    bucket: CountingStore,
    cache: WorkingSetCache,
    runner: FakeRunner,
) -> EditExportService:
    return EditExportService(
        uow,
        datasets_dir=tmp_path / "datasets",
        exports_dir=tmp_path / "exports",
        resources_dir=tmp_path / "resources",
        runner=runner,
        probe=_fake_export_probe,
        store=bucket,
        exports_store=bucket,
        resources_store=bucket,
        cache=cache,
    )


async def test_default_cache_is_process_singleton(
    uow: UnitOfWork,
    tmp_path: Path,
    bucket: CountingStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C1: fresh per-job services share pins/preflight via one instance."""

    monkeypatch.setattr(settings, "storage_cache_dir", tmp_path / "shared-cache")
    monkeypatch.setattr(settings, "storage_cache_max_bytes", 150)
    first = TrackService(uow, datasets_dir=tmp_path / "datasets", store=bucket)
    second = TrackService(uow, datasets_dir=tmp_path / "datasets", store=bucket)
    assert first._cache is second._cache  # noqa: SLF001
    assert first._cache is not None

    await put_bytes(bucket, "datasets/a.mp4", b"a" * 100)
    await put_bytes(bucket, "datasets/b.mp4", b"b" * 100)
    pinned = await first._cache.pin_and_materialize(
        [CacheRequest(bucket, "datasets/a.mp4")]
    )
    # The second job's preflight sees the first job's pins (100 + 100 > 150).
    with pytest.raises(InvalidOperationError, match="working-set cache limit"):
        await second._cache.ensure_capacity([CacheRequest(bucket, "datasets/b.mp4")])
    # Eviction through either service cannot remove the other's pinned file.
    second._cache.evict(max_bytes=0)
    assert pinned[0].is_file()
    first._cache.unpin(pinned)


async def test_cross_container_lease_protects_and_expires(
    tmp_path: Path, bucket: CountingStore
) -> None:
    """I1: B's fresh lease survives A's eviction; a stale lease does not."""

    root = tmp_path / "shared-volume"
    container_a = WorkingSetCache(
        root, max_bytes=1024 * 1024, lease_ttl_s=30.0, lease_heartbeat_s=10.0
    )
    container_b = WorkingSetCache(
        root, max_bytes=1024 * 1024, lease_ttl_s=30.0, lease_heartbeat_s=10.0
    )
    await put_bytes(bucket, "datasets/x.mp4", b"leased-data")
    pinned = await container_b.pin_and_materialize(
        [CacheRequest(bucket, "datasets/x.mp4")]
    )

    container_a.evict(max_bytes=0)
    assert pinned[0].is_file()

    # Simulate B dying mid-run: its lease goes stale past the TTL.
    leases = list((root / ".leases").glob("*.lease"))
    assert leases
    stale = time.time() - 3600
    for lease in leases:
        os.utime(lease, (stale, stale))
    container_a.evict(max_bytes=0)
    assert not pinned[0].exists()
    container_b.unpin(pinned)


async def test_tracks_corrupt_cache_rejected_by_sha(
    uow: UnitOfWork, tmp_path: Path, bucket: CountingStore, cache: WorkingSetCache
) -> None:
    """I3: tracks _SourceRef digests reject a same-size corrupt cache file."""

    show = await uow.repository(Show).add(ShowFactory.build())
    episode = await uow.repository(Episode).add(
        EpisodeFactory.build(show_id=show.id, workspace=WORKSPACE)
    )
    data = b"master-bytes-for-tracks"
    stored_path = f"{WORKSPACE}/angles/prog.mp4"
    await put_bytes(bucket, f"datasets/{stored_path}", data)
    angle = await uow.repo(SourceRepository).add(
        Source(
            episode_id=episode.id,
            kind="angle",
            key="prog",
            path=stored_path,
            sha256=sha(data),
        )
    )
    stream = await uow.repo(SourceRepository).add(
        Source(
            episode_id=episode.id,
            kind="mic",
            key="speaker0",
            path=stored_path,
            stream_index=1,
        )
    )
    await uow.commit()
    service = TrackService(
        uow, datasets_dir=tmp_path / "datasets", store=bucket, cache=cache
    )
    angle_ref = _SourceRef.of(angle)
    stream_ref = _SourceRef.of(stream)
    assert angle_ref.sha256 == sha(data)

    filled = await service._master_for_extraction(angle_ref)  # noqa: SLF001
    corrupted = bytearray(filled.read_bytes())
    corrupted[0] ^= 0xFF
    filled.write_bytes(bytes(corrupted))

    repaired = await service._master_for_extraction(angle_ref)  # noqa: SLF001
    assert repaired.read_bytes() == data

    # Sibling-digest path: pinning only the stream row still verifies SHA
    # via digest_sources (the angle sibling carries the file digest).
    corrupted2 = bytearray(repaired.read_bytes())
    corrupted2[0] ^= 0xFF
    repaired.write_bytes(bytes(corrupted2))
    from app.services.workcache import pinned_source_path

    async with pinned_source_path(
        bucket, cache, [stream_ref], stream.id,
        digest_sources=[angle_ref, stream_ref],
    ) as pinned_path:
        assert pinned_path.read_bytes() == data


async def test_export_pins_only_embedded_subset(
    uow: UnitOfWork, tmp_path: Path, bucket: CountingStore
) -> None:
    """I4: a subset revision fits a cap the whole-episode superset exceeds."""

    episode, _brand = await _build_episode(uow, bucket=bucket)
    # Inflate the unused angle far beyond the cap.
    await put_bytes(bucket, f"datasets/{WORKSPACE}/angles/cam-1.mp4", b"c" * 5000)
    small = WorkingSetCache(tmp_path / "small-cache", max_bytes=200)
    program_cache_path = str(
        small.path_for(f"datasets/{WORKSPACE}/angles/program.mp4")
    )
    await _store_export_revision(
        uow,
        tmp_path,
        bucket,
        episode,
        _sequence_project_bytes(program_cache_path),
    )
    runner = FakeRunner(export_bytes=b"fake-export")
    service = _export_service(uow, tmp_path, bucket, small, runner)

    outcome = await service.export(episode.id, 1, name="cut.mp4")

    assert outcome.name == "cut.mp4"
    assert runner.scripts
    assert small.pinned_paths() == frozenset()


async def test_export_cross_era_local_path_materializes_exact_copy(
    uow: UnitOfWork, tmp_path: Path, bucket: CountingStore, cache: WorkingSetCache
) -> None:
    """I2: a local-era embedded path resolves via a job-scoped exact copy."""

    episode, _brand = await _build_episode(uow, bucket=bucket)
    datasets_dir = tmp_path / "datasets"
    local_era = datasets_dir / f"{WORKSPACE}/angles/program.mp4"
    assert not local_era.exists()
    await _store_export_revision(
        uow,
        tmp_path,
        bucket,
        episode,
        _sequence_project_bytes(str(local_era)),
    )
    runner = FakeRunner(export_bytes=b"fake-export")
    service = _export_service(uow, tmp_path, bucket, cache, runner)

    outcome = await service.export(episode.id, 1, name="cut.mp4")

    assert outcome.name == "cut.mp4"
    assert runner.scripts
    # The exact-path copy was job-scoped: removed on release.
    assert not local_era.exists()
    assert cache.pinned_paths() == frozenset()


async def test_export_missing_embedded_media_fails_before_cli(
    uow: UnitOfWork, tmp_path: Path, bucket: CountingStore, cache: WorkingSetCache
) -> None:
    """I2 (minimum): unresolvable embedded path fails pre-CLI, counts only."""

    episode, _brand = await _build_episode(uow, bucket=bucket)
    await _store_export_revision(
        uow,
        tmp_path,
        bucket,
        episode,
        _sequence_project_bytes(
            "/other-cache-root/datasets/episodes/ep-one/angles/program.mp4"
        ),
    )
    runner = FakeRunner(export_bytes=b"fake-export")
    service = _export_service(uow, tmp_path, bucket, cache, runner)

    with pytest.raises(InvalidOperationError, match="not available on this worker"):
        await service.export(episode.id, 1, name="cut.mp4")
    assert runner.scripts == []
    assert cache.pinned_paths() == frozenset()


async def test_bulk_flac_extraction_rejects_corrupt_cache_by_sibling_sha(
    uow: UnitOfWork, tmp_path: Path, bucket: CountingStore, cache: WorkingSetCache
) -> None:
    """I3 residual: bulk extraction (diarize mics subset) verifies SHA via
    the angle sibling that owns the multitrack file's digest."""

    require_ffmpeg()
    datasets_dir = tmp_path / "datasets"
    show = await uow.repository(Show).add(ShowFactory.build())
    episode = await uow.repository(Episode).add(
        EpisodeFactory.build(show_id=show.id, workspace=WORKSPACE)
    )
    master_file = make_video(tmp_path / "master.mp4", audio=True, duration=1.0)
    data = master_file.read_bytes()
    stored_path = f"{WORKSPACE}/angles/prog.mp4"
    master_key = f"datasets/{stored_path}"
    await put_bytes(bucket, master_key, data)
    angle = await uow.repo(SourceRepository).add(
        Source(
            episode_id=episode.id,
            kind="angle",
            key="prog",
            path=stored_path,
            sha256=sha(data),
        )
    )
    stream = await uow.repo(SourceRepository).add(
        Source(
            episode_id=episode.id,
            kind="mic",
            key="speaker0",
            path=stored_path,
            stream_index=1,
        )
    )
    await uow.commit()
    uow.session.expunge(angle)
    uow.session.expunge(stream)
    service = TrackService(
        uow, datasets_dir=datasets_dir, store=bucket, cache=cache
    )
    angle_ref = _SourceRef.of(angle)
    stream_ref = _SourceRef.of(stream)
    assert stream_ref.sha256 == ""

    # Pre-fill then same-size-corrupt the cached master.
    cached = await cache.materialize(bucket, master_key)
    corrupted = bytearray(cached.read_bytes())
    corrupted[0] ^= 0xFF
    cached.write_bytes(bytes(corrupted))

    prefix = workspace_prefix_for(WORKSPACE)
    root = datasets_dir / WORKSPACE
    await service._ensure_audio_caches(  # noqa: SLF001
        root,
        [stream_ref],
        workspace_prefix=prefix,
        digest_sources=[angle_ref, stream_ref],
    )

    # The corrupt cache entry was rejected and refetched before extraction.
    assert cached.read_bytes() == data
    flac_key = audio_cache_key(prefix, stream.id)
    assert await bucket.head(flac_key) is not None
    local_flac = root / "analysis" / "audio" / f"{stream.id}.flac"
    sidecar = json.loads(
        (await bucket.get_stream(audio_cache_sidecar_key(prefix, stream.id))).stream.read()
    )
    assert sidecar["sha256"] == sha(local_flac.read_bytes())
    from app.media.audio import decode_audio_async

    assert (await decode_audio_async(local_flac)).size > 0


async def test_proxy_subset_verifies_via_sibling_digest(
    uow: UnitOfWork, tmp_path: Path, bucket: CountingStore, cache: WorkingSetCache
) -> None:
    """I3 residual: a subset proxy request for a stream row still verifies
    the master SHA owned by its angle sibling."""

    require_ffmpeg()
    show = await uow.repository(Show).add(ShowFactory.build())
    episode = await uow.repository(Episode).add(
        EpisodeFactory.build(show_id=show.id, workspace=WORKSPACE, title="Episode One")
    )
    master_file = make_video(tmp_path / "master.mp4", audio=True, duration=1.0)
    data = master_file.read_bytes()
    stored_path = f"{WORKSPACE}/angles/prog.mp4"
    master_key = f"datasets/{stored_path}"
    await put_bytes(bucket, master_key, data)
    await uow.repo(SourceRepository).add(
        Source(
            episode_id=episode.id,
            kind="angle",
            key="prog",
            path=stored_path,
            sha256=sha(data),
        )
    )
    stream = await uow.repo(SourceRepository).add(
        Source(
            episode_id=episode.id,
            kind="mic",
            key="speaker0",
            path=stored_path,
            stream_index=1,
        )
    )
    await uow.commit()

    cached = await cache.materialize(bucket, master_key)
    corrupted = bytearray(cached.read_bytes())
    corrupted[0] ^= 0xFF
    cached.write_bytes(bytes(corrupted))

    service = EditExportService(
        uow,
        datasets_dir=tmp_path / "datasets",
        exports_dir=tmp_path / "exports",
        resources_dir=tmp_path / "resources",
        store=bucket,
        exports_store=bucket,
        resources_store=bucket,
        cache=cache,
    )
    outcome = await service.proxy(episode.id, source_ids=[stream.id])

    assert outcome.generated == 1
    assert cached.read_bytes() == data


async def test_build_pins_only_selected_resources(
    uow: UnitOfWork,
    tmp_path: Path,
    bucket: CountingStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """I4 (build): an unselected duplicate brand never pins or preflights."""

    _install_probe(monkeypatch)
    episode, _brand_key = await _build_episode(uow, bucket=bucket, with_brand=True)
    huge = b"z" * 5000
    zeta_key = f"{episode.show_id}/brand/{sha(huge)}/zeta.png"
    await put_bytes(bucket, zeta_key, huge)
    await uow.repo(ResourceRepository).add(
        ShowResource(
            show_id=episode.show_id,
            kind="brand",
            name="Zeta Brand",
            filename="zeta.png",
            mime="image/png",
            size_bytes=len(huge),
            sha256=sha(huge),
            storage_path=zeta_key,
            details={},
        )
    )
    await uow.commit()
    small = WorkingSetCache(tmp_path / "small-cache", max_bytes=200)
    runner = FakeRunner()
    service = EditBuildService(
        uow,
        datasets_dir=tmp_path / "datasets",
        resources_dir=tmp_path / "resources",
        runner=runner,
        store=bucket,
        resources_store=bucket,
        cache=small,
    )

    outcome = await service.build(episode.id)

    assert outcome.revision == 1
    assert not small.path_for(
        zeta_key, cache_relpath=f"resources/{zeta_key}"
    ).exists()
    assert small.pinned_paths() == frozenset()
