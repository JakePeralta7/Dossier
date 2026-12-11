"""Deliverables on the object store (Phase 3): fake-store lifecycle.

The bucket is authoritative throughout (plus the deliberate §2
sidecar-marker updates); here an in-memory ``ObjectStore`` is injected into
the deliverable services, which selects the same code paths as
(the datasets twin where the brief ties
them). No endpoint is assumed beyond the protocol.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import itertools
import json
import logging
import os
from collections.abc import AsyncIterator, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, BinaryIO
from uuid import UUID, uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker

from app.api.deps import (
    get_edit_project_service,
    get_edit_session_service,
    get_job_queue,
    get_media_service,
    get_uow,
)
from app.config import Settings
from app.core.exceptions import (
    ConflictError,
    NotFoundError,
    StorageError,
    StorageNotFoundError,
    StorageRangeNotSatisfiableError,
)
from app.edit import proxy as proxy_edit
from app.edit.runner import FilmCraftResult
from app.edit.ticks import rate_fraction, seconds_to_ticks
from app.main import app
from app.media.probe import AudioInfo, MediaError, ProbeResult, VideoInfo
from app.media.storage import UploadItem
from app.models.episode import Episode
from app.models.show import Show
from app.models.source import Source
from app.repositories.episode import SourceRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.edit_exports import EditExportService
from app.services.edit_projects import EditProjectService
from app.services.gc import ExportGcService
from app.services.media import MediaService
from app.services.paths import (
    audio_cache_key,
    audio_cache_sidecar_key,
    export_marker_key,
    export_media_key,
    pensieve_current_key,
    pensieve_file_key,
    proxy_marker_key,
    proxy_media_key,
    qc_current_key,
    qc_file_key,
    qc_manifest_key,
    workspace_prefix_for,
)
from app.services.pensieve import PensieveExportService, export_directory
from app.services.resources import ResourceService
from app.services.shows import ShowService
from app.storage import resolve_s3_config
from app.storage.base import (
    ObjectEntry,
    ObjectHead,
    ObjectStore,
    PutResult,
    StorageCapabilities,
    StreamedObject,
)
from tests.factories import EpisodeFactory, ShowFactory
from tests.filmcraft_fakes import FakeRunner, png_bytes
from tests.media_fixtures import make_font

WORKSPACE = "episodes/ep-one"
PREFIX = workspace_prefix_for(WORKSPACE)


@contextmanager
def _enabled_logger(name: str) -> Iterator[None]:
    """Re-enable one logger for the block (alembic fileConfig disables
    loggers created at collection time; see tests/test_logging.py)."""

    logger = logging.getLogger(name)
    was_disabled = logger.disabled
    logger.disabled = False
    try:
        yield
    finally:
        logger.disabled = was_disabled


class FakeObjectStore:
    """In-memory protocol implementation with configurable capabilities."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.last_modified: dict[str, datetime] = {}
        self._caps = StorageCapabilities(
            conditional_put=True,
            multipart=True,
            server_side_copy=True,
            range_get=True,
            listing=True,
        )

    @property
    def capabilities(self) -> StorageCapabilities:
        return self._caps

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
        from app.core.exceptions import StorageAlreadyExistsError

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


class FakeFfmpegRunner:
    """Writes canned bytes at the argv's last path (the encode target)."""

    def __init__(self, data: bytes = b"fake proxy") -> None:
        self.data = data
        self.calls: list[list[str]] = []

    async def run(
        self,
        args: Sequence[str],
        *,
        timeout_s: float,
        log_path: Path | None = None,
    ) -> FilmCraftResult:
        argv = [str(arg) for arg in args]
        self.calls.append(argv)
        target = Path(argv[-1])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self.data)
        return FilmCraftResult(exit_code=0, stdout="", stderr="", lines=[])


class FakeJobQueue:
    async def enqueue(
        self, *, kind: str, queue: str, job_id: UUID, params: dict[str, Any] | None = None
    ) -> bool:
        return True

    async def status(self, *, job_id: UUID, queue: str) -> str:
        return "queued"

    async def abort(self, *, job_id: UUID, queue: str) -> bool:
        return True


def probe_result(
    *,
    duration_s: float = 3.0,
    fps: float = 30.0,
    width: int = 640,
    height: int = 360,
    pix_fmt: str = "yuv420p",
    size_bytes: int = 1024,
) -> ProbeResult:
    return ProbeResult(
        path=Path("media.bin"),
        format_name="mov,mp4,m4a,3gp,3g2,mj2",
        duration_s=duration_s,
        size_bytes=size_bytes,
        video=VideoInfo(
            index=0, codec="h264", width=width, height=height, fps=fps, pix_fmt=pix_fmt
        ),
        audio=AudioInfo(index=1, codec="aac", sample_rate=48_000, channels=2),
    )


def project_bytes(**overrides: Any) -> bytes:
    width = overrides.get("width", 640)
    height = overrides.get("height", 360)
    fps = overrides.get("fps", 30.0)
    duration_s = overrides.get("duration_s", 3.0)
    rate = rate_fraction(fps)
    boundaries = [0.0, 1.0, duration_s]
    video_items = [
        {"start": seconds_to_ticks(start), "duration": seconds_to_ticks(end - start)}
        for start, end in itertools.pairwise(boundaries)
    ]
    return json.dumps(
        {
            "format": "filmcraft.project",
            "schema_version": 19,
            "project": {
                "items": {
                    "1": {
                        "kind": {
                            "Media": {
                                "media": {"File": {"path": "never/a/host/path.mp4"}}
                            }
                        }
                    },
                    "4": {
                        "kind": {
                            "Sequence": {
                                "settings": {
                                    "width": width,
                                    "height": height,
                                    "frame_rate": {
                                        "num": rate.numerator,
                                        "den": rate.denominator,
                                    },
                                    "sample_rate": 48_000,
                                },
                                "video_tracks": [{"items": video_items}],
                                "audio_tracks": [
                                    {
                                        "items": [
                                            {
                                                "start": 0,
                                                "duration": seconds_to_ticks(duration_s),
                                            }
                                        ]
                                    }
                                ],
                                "caption_tracks": [],
                            }
                        }
                    },
                }
            },
        }
    ).encode("utf-8")


@pytest.fixture
def datasets_dir(tmp_path: Path) -> Path:
    return tmp_path / "datasets"


@pytest.fixture
def exports_dir(tmp_path: Path) -> Path:
    return tmp_path / "exports"


@pytest.fixture
def store() -> FakeObjectStore:
    return FakeObjectStore()


@pytest.fixture
async def episode(uow: UnitOfWork) -> Episode:
    show = await uow.repository(Show).add(ShowFactory.build(name="Test Show"))
    row = await uow.repository(Episode).add(
        EpisodeFactory.build(
            show_id=show.id, workspace=WORKSPACE, title="Episode One"
        )
    )
    await uow.commit()
    uow.session.expunge(show)
    uow.session.expunge(row)
    return row


async def store_revision(
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    fake: FakeObjectStore,
    *,
    content: bytes | None = None,
) -> int:
    service = EditProjectService(
        uow, datasets_dir=datasets_dir, store=fake, exports_store=fake
    )
    head = await service.head(episode.id)
    row = await service.store(
        episode.id,
        content=project_bytes() if content is None else content,
        source="worker",
        base_revision=None,
        schema_version=19,
        expected_head=None if head is None else head.head_revision,
    )
    return row.revision


def export_service(
    uow: UnitOfWork,
    datasets_dir: Path,
    exports_dir: Path,
    fake: FakeObjectStore,
    probe: ProbeStub,
    *,
    runner: FakeRunner | None = None,
    ffmpeg: FakeFfmpegRunner | None = None,
) -> EditExportService:
    return EditExportService(
        uow,
        datasets_dir=datasets_dir,
        exports_dir=exports_dir,
        runner=runner or FakeRunner(),
        ffmpeg_runner=ffmpeg or FakeFfmpegRunner(),  # type: ignore[arg-type]
        probe=probe,
        store=fake,
        exports_store=fake,
        resources_store=fake,
    )


async def add_source(
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    *,
    key: str = "cam-1",
    path: str = "angles/cam-1.mp4",
    content: bytes = b"master-bytes",
    stream_index: int | None = None,
    kind: str = "angle",
    fake: FakeObjectStore | None = None,
) -> Source:
    media = datasets_dir / path
    media.parent.mkdir(parents=True, exist_ok=True)
    media.write_bytes(content)
    if fake is not None:
        fake.objects[f"datasets/{path}"] = content
    source = await uow.repo(SourceRepository).add(
        Source(
            episode_id=episode.id,
            kind=kind,
            key=key,
            path=path,
            sha256="",
            root="",
            stream_index=stream_index,
        )
    )
    await uow.commit()
    return source


@pytest.fixture
def client_factory():
    async def make(uow: UnitOfWork, overrides: dict[Any, Any]) -> AsyncClient:
        async def override_uow() -> AsyncIterator[UnitOfWork]:
            yield uow

        app.dependency_overrides[get_uow] = override_uow
        for dependency, provider in overrides.items():
            app.dependency_overrides[dependency] = provider
        return AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        )

    yield make
    app.dependency_overrides.clear()


# ------------------------------------------------------------------ settings


def test_exports_backend_setting_validation(tmp_path: Path) -> None:
    access = tmp_path / "access.txt"
    secret = tmp_path / "secret.txt"
    access.write_text("ak", encoding="utf-8")
    secret.write_text("sk", encoding="utf-8")

    # Setup mode (Task 4): no endpoint/bucket imports cleanly and reports
    # unconfigured; factories fail closed at use time instead.
    incomplete = Settings(
        _env_file=None,
        config_dir=tmp_path,
        s3_access_key_file=access,
        s3_secret_key_file=secret,
    )
    assert incomplete.s3_bucket == ""
    assert resolve_s3_config(incomplete).configured is False

    parsed = Settings(
        _env_file=None,
        config_dir=tmp_path,
        s3_endpoint_url="https://s3.example.test:9000",
        s3_bucket="bucket",
        s3_access_key_file=access,
        s3_secret_key_file=secret,
    )
    assert resolve_s3_config(parsed).configured is True


# ------------------------------------------------------------------ exports


async def test_export_marker_last_publish_and_resolution(
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    exports_dir: Path,
    store: FakeObjectStore,
) -> None:
    revision = await store_revision(uow, episode, datasets_dir, store)
    probe = ProbeStub(probe_result(size_bytes=len(b"export-bytes")))
    runner = FakeRunner(export_bytes=b"export-bytes")
    service = export_service(uow, datasets_dir, exports_dir, store, probe, runner=runner)

    outcome = await service.export(episode.id, revision, name="movie.mp4")

    marker_key = export_marker_key(episode.id, revision, "movie.mp4")
    marker = json.loads(store.objects[marker_key])
    media_key = export_media_key(episode.id, revision, "movie.mp4", marker["generation"])
    assert store.objects[media_key] == b"export-bytes"
    assert marker["sha256"] == outcome.sha256
    assert marker["size_bytes"] == len(b"export-bytes")

    projects = EditProjectService(
        uow, datasets_dir=datasets_dir, store=store, exports_store=store
    )
    resolved = await projects.resolve_export(episode.id, revision, "movie.mp4")
    assert resolved.key == media_key
    assert resolved.size_bytes == len(b"export-bytes")
    assert resolved.path is None

    # Media without its marker is invisible, whatever bytes sit in the bucket.
    saved = store.objects.pop(marker_key)
    with pytest.raises(NotFoundError):
        await projects.resolve_export(episode.id, revision, "movie.mp4")
    with pytest.raises(NotFoundError):
        await projects.resolve_export(episode.id, revision, "missing.mp4")
    store.objects[marker_key] = saved
    assert (await projects.resolve_export(episode.id, revision, "movie.mp4")).key == (
        media_key
    )


async def test_export_second_publish_conflicts_and_winner_intact(
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    exports_dir: Path,
    store: FakeObjectStore,
) -> None:
    revision = await store_revision(uow, episode, datasets_dir, store)
    probe = ProbeStub(probe_result())
    service = export_service(uow, datasets_dir, exports_dir, store, probe)

    await service.export(episode.id, revision, name="movie.mp4")
    marker_key = export_marker_key(episode.id, revision, "movie.mp4")
    before = dict(store.objects)

    with pytest.raises(ConflictError):
        await service.export(episode.id, revision, name="movie.mp4")

    assert store.objects[marker_key] == before[marker_key]
    assert store.objects == before


async def test_concurrent_export_conditional_put_exactly_one_winner(
    engine: AsyncEngine, datasets_dir: Path, exports_dir: Path
) -> None:
    fake = FakeObjectStore()
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as session:
        show = Show(name=f"Race {uuid4().hex[:8]}")
        session.add(show)
        await session.flush()
        race = Episode(show_id=show.id, title="race", workspace=WORKSPACE)
        session.add(race)
        await session.commit()
        show_id, episode_id = show.id, race.id
    try:
        async with factory() as session, UnitOfWork(session) as uow:
            await store_revision(uow, race, datasets_dir, fake)

        async def publish_once(tag: bytes) -> Any:
            async with factory() as session, UnitOfWork(session) as uow:
                service = EditExportService(
                    uow,
                    datasets_dir=datasets_dir,
                    exports_dir=exports_dir,
                    runner=FakeRunner(export_bytes=tag),  # type: ignore[arg-type]
                    probe=ProbeStub(probe_result()),
                    store=fake,
                    exports_store=fake,
                )
                return await service.export(episode_id, 1, name="race.mp4")

        results = await asyncio.gather(
            publish_once(b"winner-a-bytes"),
            publish_once(b"winner-b-bytes"),
            return_exceptions=True,
        )
        outcomes = [r for r in results if not isinstance(r, BaseException)]
        conflicts = [r for r in results if isinstance(r, ConflictError)]
        assert len(outcomes) == 1
        assert len(conflicts) == 1

        winner = outcomes[0]
        marker = json.loads(
            fake.objects[export_marker_key(episode_id, 1, "race.mp4")]
        )
        media = fake.objects[
            export_media_key(episode_id, 1, "race.mp4", marker["generation"])
        ]
        assert marker["sha256"] == winner.sha256
        assert hashlib.sha256(media).hexdigest() == winner.sha256
        # The loser's generation was cleaned up, never left to be resolved.
        generations = [
            key for key in fake.objects if "/generations/" in key and key.endswith("race.mp4")
        ]
        assert generations == [
            export_media_key(episode_id, 1, "race.mp4", marker["generation"])
        ]
    finally:
        async with factory() as session:
            stored = await session.get(Show, show_id)
            if stored is not None:
                await session.delete(stored)
                await session.commit()


async def test_export_marker_landing_then_error_leaves_nothing_downloadable(
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    exports_dir: Path,
    store: FakeObjectStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    revision = await store_revision(uow, episode, datasets_dir, store)
    service = export_service(
        uow, datasets_dir, exports_dir, store, ProbeStub(probe_result())
    )
    original_put = store.put_conditional

    async def land_then_fail(
        key: str, stream: BinaryIO, *, size_hint: int | None = None
    ) -> PutResult:
        await original_put(key, stream, size_hint=size_hint)  # marker lands...
        raise StorageError("object storage operation failed")  # ...then errors

    monkeypatch.setattr(store, "put_conditional", land_then_fail)

    with pytest.raises(StorageError):
        await service.export(episode.id, revision, name="movie.mp4")

    marker_key = export_marker_key(episode.id, revision, "movie.mp4")
    assert marker_key not in store.objects
    assert not [key for key in store.objects if "/generations/" in key]
    projects = EditProjectService(
        uow, datasets_dir=datasets_dir, store=store, exports_store=store
    )
    with pytest.raises(NotFoundError):
        await projects.resolve_export(episode.id, revision, "movie.mp4")


async def test_export_cancellation_after_marker_leaves_nothing_downloadable(
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    exports_dir: Path,
    store: FakeObjectStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    revision = await store_revision(uow, episode, datasets_dir, store)
    service = export_service(
        uow, datasets_dir, exports_dir, store, ProbeStub(probe_result())
    )
    original_put = store.put_conditional

    async def land_then_cancel(
        key: str, stream: BinaryIO, *, size_hint: int | None = None
    ) -> PutResult:
        await original_put(key, stream, size_hint=size_hint)  # marker lands...
        raise asyncio.CancelledError  # ...then the publish is cancelled

    monkeypatch.setattr(store, "put_conditional", land_then_cancel)

    with pytest.raises(asyncio.CancelledError):
        await service.export(episode.id, revision, name="movie.mp4")

    marker_key = export_marker_key(episode.id, revision, "movie.mp4")
    assert marker_key not in store.objects
    assert not [key for key in store.objects if "/generations/" in key]
    projects = EditProjectService(
        uow, datasets_dir=datasets_dir, store=store, exports_store=store
    )
    with pytest.raises(NotFoundError):
        await projects.resolve_export(episode.id, revision, "movie.mp4")


async def test_export_conditional_conflict_never_deletes_winners_marker(
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    exports_dir: Path,
    store: FakeObjectStore,
    tmp_path: Path,
) -> None:
    revision = await store_revision(uow, episode, datasets_dir, store)
    service = export_service(
        uow, datasets_dir, exports_dir, store, ProbeStub(probe_result())
    )
    await service.export(episode.id, revision, name="movie.mp4")
    marker_key = export_marker_key(episode.id, revision, "movie.mp4")
    winner_marker = store.objects[marker_key]
    winner_generation = json.loads(winner_marker)["generation"]
    winner_media = export_media_key(
        episode.id, revision, "movie.mp4", winner_generation
    )

    loser = tmp_path / "loser.mp4"
    loser.write_bytes(b"loser-bytes")
    with pytest.raises(ConflictError):
        await service._publish_export_to_store(  # noqa: SLF001
            episode.id,
            revision,
            "movie.mp4",
            loser,
            hashlib.sha256(b"loser-bytes").hexdigest(),
            {"version": 1, "name": "movie.mp4"},
        )

    assert store.objects[marker_key] == winner_marker
    assert hashlib.sha256(store.objects[winner_media]).hexdigest() == json.loads(
        winner_marker
    )["sha256"]
    generations = [
        key for key in store.objects if "/generations/" in key and key.endswith("movie.mp4")
    ]
    assert generations == [winner_media]


# ------------------------------------------------------------------ proxies


async def test_proxy_bucket_reuse_gate_and_replace_flip(
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    exports_dir: Path,
    store: FakeObjectStore,
) -> None:
    source = await add_source(uow, episode, datasets_dir, fake=store)
    ffmpeg = FakeFfmpegRunner(data=b"proxy-v1")
    probe = ProbeStub()
    service = export_service(
        uow, datasets_dir, exports_dir, store, probe, ffmpeg=ffmpeg
    )
    source_30 = probe_result(width=1920, height=1080, fps=30.0)
    proxy_30 = probe_result(width=1280, height=720, fps=30.0)
    probe.results[:] = [source_30, proxy_30, source_30, proxy_30]

    first = await service.proxy(episode.id, source_ids=[source.id])
    assert (first.generated, first.reused) == (1, 0)

    marker_key = proxy_marker_key(episode.id, source.id)
    marker_v1 = json.loads(store.objects[marker_key])
    media_key_v1 = proxy_media_key(episode.id, source.id, marker_v1["generation"])
    assert store.objects[media_key_v1] == b"proxy-v1"
    assert len(ffmpeg.calls) == 1

    # The bucket pair passes the same reuse gate: no re-encode.
    second = await service.proxy(episode.id, source_ids=[source.id])
    assert (second.generated, second.reused) == (0, 1)
    assert len(ffmpeg.calls) == 1

    # A stale source (25 fps now) fails the gate against the bucket pair:
    # re-encode and flip the marker to a new generation.
    source_25 = probe_result(width=1920, height=1080, fps=25.0)
    proxy_25 = probe_result(width=1280, height=720, fps=25.0)
    # Consumed in order: source probe, bucket-gate probe of the v1 bytes,
    # then the freshly encoded v2 probe.
    probe.results[:] = [source_25, proxy_30, proxy_25]
    ffmpeg.data = b"proxy-v2"
    third = await service.proxy(episode.id, source_ids=[source.id])
    assert (third.generated, third.reused) == (1, 0)
    assert len(ffmpeg.calls) == 2

    marker_v2 = json.loads(store.objects[marker_key])
    assert marker_v2["generation"] != marker_v1["generation"]
    media_key_v2 = proxy_media_key(episode.id, source.id, marker_v2["generation"])
    assert store.objects[media_key_v2] == b"proxy-v2"
    # The in-flight v1 handle still resolves its own generation bytes.
    assert store.objects[media_key_v1] == b"proxy-v1"
    streamed = await store.get_range(media_key_v1, 0, 3)
    assert streamed.stream.read() == b"prox"


# ------------------------------------------------------------------ QC stills


async def test_render_publishes_qc_generation_on_the_store(
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    exports_dir: Path,
    store: FakeObjectStore,
) -> None:
    revision = await store_revision(uow, episode, datasets_dir, store)
    service = export_service(
        uow, datasets_dir, exports_dir, store, ProbeStub(probe_result())
    )

    outcome = await service.render(
        episode.id, revision, seconds=[0.5], name="qc-check"
    )

    assert outcome.directory == "analysis/edit/qc/000001/qc-check"
    assert outcome.generation is not None
    generation = outcome.generation
    assert (
        store.objects[qc_current_key(PREFIX, revision, "qc-check")].decode()
        == generation
    )
    manifest = json.loads(
        store.objects[qc_manifest_key(PREFIX, revision, "qc-check", generation)]
    )
    assert manifest["generation"] == generation
    for name, entry in manifest["files"].items():
        body = store.objects[qc_file_key(PREFIX, revision, "qc-check", generation, name)]
        assert hashlib.sha256(body).hexdigest() == entry["sha256"]
        assert len(body) == entry["bytes"]
    # Nothing was published into a local tree.
    local = datasets_dir / WORKSPACE / "analysis/edit/qc/000001/qc-check"
    assert not local.exists()


async def test_build_qc_publish_to_store_is_best_effort(
    uow: UnitOfWork,
    tmp_path: Path,
    store: FakeObjectStore,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from app.services.edit_build import EditBuildService

    stills = tmp_path / "stills"
    stills.mkdir()
    (stills / "qc-00-000.000.png").write_bytes(png_bytes())

    service = EditBuildService(uow, datasets_dir=tmp_path / "ds", store=store)
    await service._publish_qc_to_store(stills, PREFIX, 7)  # noqa: SLF001

    current = store.objects[qc_current_key(PREFIX, 7, None)].decode()
    manifest = json.loads(store.objects[qc_manifest_key(PREFIX, 7, None, current)])
    assert set(manifest["files"]) == {"qc-00-000.000.png"}
    assert not stills.exists()

    class BrokenStore(FakeObjectStore):
        async def put_stream(self, key: Any, stream: Any, **kwargs: Any) -> Any:
            raise StorageError("object storage operation failed")

    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "qc-00-000.000.png").write_bytes(png_bytes())
    failing = EditBuildService(uow, datasets_dir=tmp_path / "ds", store=BrokenStore())
    with _enabled_logger("dossier.edit"), caplog.at_level(
        logging.WARNING, logger="dossier.edit"
    ):
        await failing._publish_qc_to_store(broken, PREFIX, 8)  # noqa: SLF001
    # Best effort: logged redacted, local temp still cleaned, nothing raised.
    assert "cannot publish QC stills" in caplog.text
    assert str(broken) not in caplog.text
    assert not broken.exists()


# ------------------------------------------------------------------ Pensieve


async def test_pensieve_generation_invisible_until_marker(
    uow: UnitOfWork, tmp_path: Path, store: FakeObjectStore
) -> None:
    show = await ShowService(uow).create(f"Pensieve {uuid4().hex[:8]}")
    from app.services.people import PersonService

    await PersonService(uow).create(
        show.id, "Dana", role="host", consent={"granted": True}
    )
    exports = tmp_path / "exports"
    service = PensieveExportService(uow, exports_dir=exports, exports_store=store)

    manifest = await service.export(show.id, include_weights=False)

    assert manifest.directory is None
    assert manifest.generation is not None
    generation = manifest.generation
    slug = export_directory(exports, show.name).name
    assert store.objects[pensieve_current_key(slug)].decode() == generation
    payload = json.loads(
        store.objects[pensieve_file_key(slug, generation, "manifest.json")]
    )
    for relative, entry in payload["files"].items():
        body = store.objects[pensieve_file_key(slug, generation, relative)]
        assert hashlib.sha256(body).hexdigest() == entry["sha256"]
    assert not (exports / slug).exists()

    # A torn generation (files without the manifest marker) stays invisible:
    # the pointer still names the complete generation.
    torn = uuid4().hex
    torn_key = pensieve_file_key(slug, torn, "README.md")
    store.objects[torn_key] = b"torn"
    assert pensieve_file_key(slug, torn, "manifest.json") not in store.objects
    assert store.objects[pensieve_current_key(slug)].decode() == generation


# ------------------------------------------------------------------ GC


async def test_gc_exports_s3_skips_with_warning(
    uow: UnitOfWork,
    exports_dir: Path,
    store: FakeObjectStore,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    unit = exports_dir / str(uuid4()) / "1"
    unit.mkdir(parents=True)
    media = unit / "old.mp4"
    media.write_bytes(b"media")
    (unit / "old.mp4.json").write_text("{}", encoding="utf-8")
    temp = exports_dir / ".tmp-stale"
    temp.write_bytes(b"stale")
    for path in (media, temp):
        old = 40 * 24 * 60 * 60
        stamp = os.path.getmtime(path) - old
        os.utime(path, (stamp, stamp))
    # Pre-existing aged export unit in the bucket an unaborted sweep
    # (retention 30d, 40d old) would delete marker-first.
    episode_id = uuid4()
    generation = uuid4().hex
    marker_key = export_marker_key(episode_id, 1, "old.mp4")
    media_key = export_media_key(episode_id, 1, "old.mp4", generation)
    aged = datetime.now(UTC) - timedelta(days=40)
    store.objects[marker_key] = json.dumps({"generation": generation}).encode()
    store.objects[media_key] = b"media"
    store.last_modified[marker_key] = aged
    store.last_modified[media_key] = aged

    def datasets_unavailable(_config: object) -> ObjectStore:
        raise StorageError("object store is unavailable")

    monkeypatch.setattr("app.storage.datasets_store", datasets_unavailable)
    service = ExportGcService(
        uow,
        retention_days=30,
        exports_store=store,
    )
    with _enabled_logger("dossier.gc"), caplog.at_level(
        logging.WARNING, logger="dossier.gc"
    ):
        result = await service.sweep()

    assert result.counts() == {
        "seen": 0,
        "deleted": 0,
        "bytes_freed": 0,
        "dirs_pruned": 0,
    }
    assert any(
        "object store is unavailable" in warning and "nothing was deleted" in warning
        for warning in result.warnings
    )
    assert "object store is unavailable" in caplog.text
    assert media.is_file() and temp.is_file()
    # Bucket survival: the aged unit the sweep would have deleted is intact.
    assert marker_key in store.objects and media_key in store.objects
    assert str(exports_dir) not in result.warnings[0]


# ------------------------------------------------------------------ serving


async def _put(store: FakeObjectStore, key: str, body: bytes) -> None:
    await store.put_stream(key, io.BytesIO(body), size_hint=len(body))


async def test_episode_playback_serves_bucket_flac(
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    store: FakeObjectStore,
    client_factory: Any,
) -> None:
    source = await add_source(
        uow,
        episode,
        datasets_dir,
        key="mic0",
        path="audio/mic0.mp4",
        content=b"master-audio",
        stream_index=1,
        kind="mic",
        fake=store,
    )
    flac = b"flac-bytes-0123456789"
    await _put(store, audio_cache_key(PREFIX, source.id), flac)
    sidecar = json.dumps(
        {"sha256": hashlib.sha256(flac).hexdigest(), "size_bytes": len(flac)}
    ).encode()
    await _put(store, audio_cache_sidecar_key(PREFIX, source.id), sidecar)

    def override_media() -> MediaService:
        return MediaService(uow, datasets_dir=datasets_dir, store=store)

    client = await client_factory(uow, {get_media_service: override_media})
    url = f"/api/episodes/{episode.id}/media/{source.id}"
    try:
        full = await client.get(url)
        assert full.status_code == 200, full.text
        assert full.content == flac
        assert full.headers["content-type"].startswith("audio/")

        partial = await client.get(url, headers={"Range": "bytes=4-7"})
        assert partial.status_code == 206
        assert partial.content == flac[4:8]
        assert partial.headers["content-range"] == f"bytes 4-7/{len(flac)}"

        head = await client.head(url, headers={"Range": "bytes=999-"})
        assert head.status_code == 200
        assert head.content == b""
        assert head.headers["content-length"] == str(len(flac))

        beyond = await client.get(url, headers={"Range": f"bytes={len(flac)}-"})
        assert beyond.status_code == 416
        assert beyond.json()["code"] == "RangeNotSatisfiable"
        assert beyond.headers["content-range"] == f"bytes */{len(flac)}"

        multi = await client.get(url, headers={"Range": "bytes=0-3,8-11"})
        assert multi.status_code == 200
        assert multi.content == flac

        # A stale/absent bucket pair falls back to the bucket master.
        store.objects.pop(audio_cache_sidecar_key(PREFIX, source.id))
        master = await client.get(url)
        assert master.status_code == 200
        assert master.content == b"master-audio"

        unknown = await client.get(f"/api/episodes/{episode.id}/media/{uuid4()}")
        assert unknown.status_code == 404
    finally:
        await client.aclose()


async def test_editor_session_media_and_resources_from_the_store(
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    exports_dir: Path,
    tmp_path: Path,
    store: FakeObjectStore,
    client_factory: Any,
) -> None:
    # An item-free canonical project: session binding then only needs the
    # catalog (masters + resources), as in the local session API tests.
    empty_project = json.dumps(
        {
            "format": "filmcraft.project",
            "schema_version": 19,
            "project": {"items": {}},
        }
    ).encode("utf-8")
    revision = await store_revision(
        uow, episode, datasets_dir, store, content=empty_project
    )
    source = await add_source(uow, episode, datasets_dir, content=b"master-bytes", fake=store)
    source_probe = probe_result(width=1920, height=1080)
    proxy_probe = probe_result(width=1280, height=720)

    generation = uuid4().hex
    await _put(
        store, proxy_media_key(episode.id, source.id, generation), b"proxy-bytes"
    )
    document = proxy_edit.sidecar_document(
        source_id=source.id,
        source=source_probe,
        proxy=proxy_probe,
        max_width=1280,
        created_at="2026-12-10T12:00:00+00:00",
    )
    document["generation"] = generation
    await _put(
        store,
        proxy_marker_key(episode.id, source.id),
        proxy_edit.sidecar_bytes(document),
    )

    font = make_font(tmp_path / "uploads" / "Headline.ttf")
    resources = ResourceService(
        uow, resources_dir=tmp_path / "resources", store=store
    )
    await resources.create(
        episode.show_id,
        kind="font",
        name="Headline",
        upload=UploadItem(
            filename="Headline.ttf", stream=io.BytesIO(font.read_bytes())
        ),
    )
    await uow.commit()

    probe = ProbeStub(proxy_probe)

    def override_sessions() -> Any:
        from app.services.edit_sessions import EditSessionService

        return EditSessionService(
            uow,
            datasets_dir=datasets_dir,
            resources_dir=tmp_path / "resources",
            probe=probe,
            datasets_store=store,
            exports_store=store,
            resources_store=store,
        )

    client = await client_factory(
        uow,
        {
            get_edit_session_service: override_sessions,
            get_job_queue: lambda: FakeJobQueue(),
        },
    )
    session_url = f"/api/episodes/{episode.id}/edit/session"
    try:
        created = await client.post(session_url)
        assert created.status_code == 200, created.text
        payload = created.json()
        token = payload["token"]
        headers = {"X-Dossier-Edit-Token": token}
        assert len(payload["media"]) == 1
        assert len(payload["resources"]) == 1

        media_url = payload["media"][0]["url"]
        full = await client.get(media_url, headers=headers)
        assert full.status_code == 200, full.text
        assert full.content == b"proxy-bytes"
        assert full.headers["cache-control"] == "no-store"

        partial = await client.get(media_url, headers={**headers, "Range": "bytes=0-4"})
        assert partial.status_code == 206
        assert partial.content == b"proxy"
        assert partial.headers["content-range"] == "bytes 0-4/11"

        malformed = await client.get(media_url, headers={**headers, "Range": "bytes=5-3"})
        assert malformed.status_code == 200
        assert malformed.content == b"proxy-bytes"

        beyond = await client.get(media_url, headers={**headers, "Range": "bytes=11-"})
        assert beyond.status_code == 416
        assert beyond.json()["code"] == "RangeNotSatisfiable"

        head = await client.head(media_url, headers=headers)
        assert head.status_code == 200
        assert head.content == b""
        assert head.headers["content-length"] == "11"

        unauthenticated = await client.get(media_url)
        assert unauthenticated.status_code == 401

        unknown = await client.get(
            f"/api/episodes/{episode.id}/edit/media/ds-unknown-1-cam.mp4",
            headers=headers,
        )
        assert unknown.status_code == 404

        resource_url = payload["resources"][0]["url"]
        resource = await client.get(resource_url, headers=headers)
        assert resource.status_code == 200, resource.text
        assert resource.content == font.read_bytes()

        resource_range = await client.get(
            resource_url, headers={**headers, "Range": "bytes=0-9"}
        )
        assert resource_range.status_code == 206
        assert resource_range.content == font.read_bytes()[:10]

        resource_head = await client.head(resource_url, headers=headers)
        assert resource_head.status_code == 200
        assert resource_head.content == b""
        assert resource_head.headers["content-length"] == str(len(font.read_bytes()))

        # With the bucket marker gone the master on disk is served instead.
        store.objects.pop(proxy_marker_key(episode.id, source.id))
        fallback = await client.get(media_url, headers=headers)
        assert fallback.status_code == 200
        assert fallback.content == b"master-bytes"
        assert revision == 1
    finally:
        await client.aclose()


async def test_export_download_serving_contract_from_the_store(
    uow: UnitOfWork,
    episode: Episode,
    datasets_dir: Path,
    exports_dir: Path,
    store: FakeObjectStore,
    client_factory: Any,
) -> None:
    revision = await store_revision(uow, episode, datasets_dir, store)
    probe = ProbeStub(probe_result(size_bytes=100))
    service = export_service(
        uow,
        datasets_dir,
        exports_dir,
        store,
        probe,
        runner=FakeRunner(export_bytes=b"0123456789" * 10),
    )
    await service.export(episode.id, revision, name="movie.mp4")

    def override_projects() -> EditProjectService:
        return EditProjectService(
            uow,
            datasets_dir=datasets_dir,
            exports_dir=exports_dir,
            store=store,
            exports_store=store,
        )

    client = await client_factory(uow, {get_edit_project_service: override_projects})
    url = f"/api/episodes/{episode.id}/edit/exports/{revision}/movie.mp4"
    try:
        full = await client.get(url)
        assert full.status_code == 200, full.text
        assert full.content == b"0123456789" * 10
        assert full.headers["cache-control"] == "no-store"
        assert full.headers["content-disposition"].startswith("attachment")
        assert "movie.mp4" in full.headers["content-disposition"]

        partial = await client.get(url, headers={"Range": "bytes=10-19"})
        assert partial.status_code == 206
        assert partial.content == b"0123456789"

        multi = await client.get(url, headers={"Range": "bytes=0-3,8-11"})
        assert multi.status_code == 200

        beyond = await client.get(url, headers={"Range": "bytes=100-"})
        assert beyond.status_code == 416
        assert beyond.json()["code"] == "RangeNotSatisfiable"
        assert beyond.headers["content-range"] == "bytes */100"

        # The download route has no HEAD handler in either mode (405, as
        # before Phase 3); GET range handling above is the pinned contract.

        # Missing marker and unknown revision are indistinguishable 404s.
        marker_key = export_marker_key(episode.id, revision, "movie.mp4")
        saved = store.objects.pop(marker_key)
        missing_marker = await client.get(url)
        unknown = await client.get(
            f"/api/episodes/{episode.id}/edit/exports/99/movie.mp4"
        )
        assert missing_marker.status_code == 404
        assert unknown.status_code == 404
        assert missing_marker.json()["code"] == unknown.json()["code"]
        store.objects[marker_key] = saved
    finally:
        await client.aclose()
