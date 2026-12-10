"""Phase 2: reference-master bucketing (conversion service + tool).

The bucket is a ``LocalObjectStore`` rooted in a temp directory (the real
protocol adapter, counting PUTs); the media root is a temp directory too.
Converted masters must land at the managed key under the episode
workspace, flip their rows, and become workcache/media eligible, while
unconverted reference rows keep resolving in place on the media root.
"""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from functools import partial
from pathlib import Path
from typing import BinaryIO
from uuid import UUID

import anyio
import pytest

from app.config import Settings, settings
from app.models.episode import Episode
from app.models.source import Source
from app.repositories.episode import SourceRepository
from app.services.ingest import IngestService
from app.services.media import MediaService
from app.services.reference_import import ReferenceImportService
from app.services.shows import ShowService
from app.services.tracks import TrackService, _SourceRef
from app.services.workcache import pin_sources
from app.storage.base import PutResult
from app.storage.cache import WorkingSetCache
from app.storage.local import LocalObjectStore
from tests.factories import EpisodeFactory, ShowFactory
from tests.media_fixtures import make_multitrack_video, require_ffmpeg

WORKSPACE = "shows/refshow/ep-one"
ANGLE_KEY = f"datasets/{WORKSPACE}/angles/cam-1.mp4"
MIC_KEY = f"datasets/{WORKSPACE}/audio/moran.wav"
ANGLE_BYTES = b"angle-bytes"
MIC_BYTES = b"mic-bytes"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class CountingStore(LocalObjectStore):
    """LocalObjectStore counting PUTs (idempotency assertions)."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.put_count = 0

    async def put_stream(
        self, key: str, stream: BinaryIO, *, size_hint: int | None = None
    ) -> PutResult:
        self.put_count += 1
        return await super().put_stream(key, stream, size_hint=size_hint)


@pytest.fixture
def bucket(tmp_path: Path) -> CountingStore:
    return CountingStore(tmp_path / "bucket")


@pytest.fixture
def cache(tmp_path: Path) -> WorkingSetCache:
    return WorkingSetCache(tmp_path / "cache", max_bytes=10 * 1024 * 1024)


async def put_bytes(store: LocalObjectStore, key: str, data: bytes) -> None:
    await store.put_stream(key, io.BytesIO(data), size_hint=len(data))


async def read_bytes(store: LocalObjectStore, key: str) -> bytes:
    streamed = await store.get_stream(key)
    try:
        return await anyio.to_thread.run_sync(partial(streamed.stream.read))
    finally:
        with anyio.CancelScope(shield=True), suppress(Exception):
            await anyio.to_thread.run_sync(streamed.stream.close)


def _media_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    media = tmp_path / "media"
    (media / "E10").mkdir(parents=True)
    monkeypatch.setattr(settings, "media_roots_file", None)
    monkeypatch.setattr(
        settings,
        "media_roots",
        json.dumps(
            [{"name": "podcasts", "kind": "local", "path": str(media)}]
        ),
    )
    return media


async def _reference_episode(
    uow,  # type: ignore[no-untyped-def]
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    angle_sha: str | None = None,
    write_angle: bool = True,
    write_mic: bool = True,
) -> tuple[Episode, dict[str, Source], Path]:
    """One reference episode: a shared angle/stream file plus a mic file."""

    media = _media_root(tmp_path, monkeypatch)
    if write_angle:
        (media / "E10" / "cam1.mp4").write_bytes(ANGLE_BYTES)
    if write_mic:
        (media / "E10" / "moran.wav").write_bytes(MIC_BYTES)
    from app.models.show import Show

    show = await uow.repository(Show).add(ShowFactory.build())
    episode = await uow.repository(Episode).add(
        EpisodeFactory.build(
            show_id=show.id,
            workspace=WORKSPACE,
            storage="reference",
            media_root="podcasts",
            media_path="E10",
            status="ready",
        )
    )
    sources: dict[str, Source] = {}
    for label, row in (
        (
            "angle",
            Source(
                episode_id=episode.id,
                kind="angle",
                key="cam-1",
                path="E10/cam1.mp4",
                root="podcasts",
                sha256=sha(ANGLE_BYTES) if angle_sha is None else angle_sha,
            ),
        ),
        (
            "stream",
            Source(
                episode_id=episode.id,
                kind="mic",
                key="vered",
                path="E10/cam1.mp4",
                root="podcasts",
                stream_index=2,
                sha256="",
            ),
        ),
        (
            "mic",
            Source(
                episode_id=episode.id,
                kind="mic",
                key="moran",
                path="E10/moran.wav",
                root="podcasts",
                sha256="",
            ),
        ),
    ):
        sources[label] = await uow.repo(SourceRepository).add(row)
    await uow.commit()
    return episode, sources, media


async def _rows(uow, episode_id: UUID) -> dict[str, Source]:
    rows = await uow.repo(SourceRepository).list_for_episode(episode_id)
    return {row.key: row for row in rows}


def _service(uow, tmp_path: Path, bucket: CountingStore) -> ReferenceImportService:  # type: ignore[no-untyped-def]
    return ReferenceImportService(
        uow, datasets_dir=tmp_path / "datasets", store=bucket
    )


async def test_happy_path_converts_flips_and_verifies(
    uow, tmp_path: Path, bucket: CountingStore, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    episode, _sources, media = await _reference_episode(uow, tmp_path, monkeypatch)

    result = await _service(uow, tmp_path, bucket).convert_episode(episode.id)

    assert result.files_failed == 0
    assert result.files_scanned == 2
    assert result.files_copied == 2
    assert result.rows_flipped == 3
    assert result.episodes_flipped == 1
    assert result.bytes_copied == len(ANGLE_BYTES) + len(MIC_BYTES)
    assert bucket.put_count == 2
    assert await read_bytes(bucket, ANGLE_KEY) == ANGLE_BYTES
    assert await read_bytes(bucket, MIC_KEY) == MIC_BYTES
    # The media root was only read.
    assert (media / "E10" / "cam1.mp4").read_bytes() == ANGLE_BYTES

    rows = await _rows(uow, episode.id)
    angle = rows["cam-1"]
    assert angle.root == ""
    assert angle.path == f"{WORKSPACE}/angles/cam-1.mp4"
    assert angle.sha256 == sha(ANGLE_BYTES)
    stream = rows["vered"]
    assert stream.root == ""
    assert stream.path == angle.path
    assert stream.sha256 == ""  # stream rows keep the empty digest
    mic = rows["moran"]
    assert mic.root == ""
    assert mic.path == f"{WORKSPACE}/audio/moran.wav"
    assert mic.sha256 == sha(MIC_BYTES)  # computed digest recorded

    converted = await uow.repository(Episode).get(episode.id)
    assert converted is not None
    assert converted.storage == "managed"
    assert converted.media_root == ""
    assert converted.media_path == ""


async def test_existing_verified_object_skips_copy_and_rerun_is_noop(
    uow, tmp_path: Path, bucket: CountingStore, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    episode, _sources, _media = await _reference_episode(
        uow, tmp_path, monkeypatch
    )
    # Simulate a crashed earlier run: objects PUT, rows not yet flipped.
    await put_bytes(bucket, ANGLE_KEY, ANGLE_BYTES)
    await put_bytes(bucket, MIC_KEY, MIC_BYTES)
    bucket.put_count = 0

    result = await _service(uow, tmp_path, bucket).convert_episode(episode.id)

    assert result.files_failed == 0
    assert result.files_copied == 0
    assert result.files_skipped_verified == 2
    assert bucket.put_count == 0
    rows = await _rows(uow, episode.id)
    assert all(row.root == "" for row in rows.values())

    again = await _service(uow, tmp_path, bucket).convert_episode(episode.id)
    assert again.files_scanned == 0
    assert again.files_copied == 0
    assert bucket.put_count == 0


async def test_digest_mismatch_fails_closed_without_flip_or_write(
    uow, tmp_path: Path, bucket: CountingStore, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    episode, _sources, _media = await _reference_episode(
        uow, tmp_path, monkeypatch, angle_sha="0" * 64
    )

    result = await _service(uow, tmp_path, bucket).convert_episode(episode.id)

    assert result.failures == [("E10/cam1.mp4", "sha256 mismatch")]
    assert await bucket.head(ANGLE_KEY) is None
    assert await read_bytes(bucket, MIC_KEY) == MIC_BYTES  # other file converted
    rows = await _rows(uow, episode.id)
    assert rows["cam-1"].root == "podcasts"
    assert rows["cam-1"].path == "E10/cam1.mp4"
    assert rows["cam-1"].sha256 == "0" * 64
    assert rows["vered"].root == "podcasts"
    assert rows["moran"].root == ""
    converted = await uow.repository(Episode).get(episode.id)
    assert converted is not None
    assert converted.storage == "reference"
    assert converted.media_root == "podcasts"


async def test_existing_different_object_fails_closed(
    uow, tmp_path: Path, bucket: CountingStore, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    episode, _sources, _media = await _reference_episode(
        uow, tmp_path, monkeypatch
    )
    impostor = b"X" * len(ANGLE_BYTES)  # same size, different content
    await put_bytes(bucket, ANGLE_KEY, impostor)
    bucket.put_count = 0

    result = await _service(uow, tmp_path, bucket).convert_episode(episode.id)

    assert result.failures == [("E10/cam1.mp4", "existing object differs")]
    assert bucket.put_count == 1  # only the mic file was PUT
    assert await read_bytes(bucket, ANGLE_KEY) == impostor  # untouched
    rows = await _rows(uow, episode.id)
    assert rows["cam-1"].root == "podcasts"
    assert rows["cam-1"].path == "E10/cam1.mp4"


async def test_missing_source_file_leaves_row_untouched(
    uow, tmp_path: Path, bucket: CountingStore, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    episode, _sources, _media = await _reference_episode(
        uow, tmp_path, monkeypatch, write_mic=False
    )

    result = await _service(uow, tmp_path, bucket).convert_episode(episode.id)

    assert result.failures == [("E10/moran.wav", "source file missing")]
    rows = await _rows(uow, episode.id)
    assert rows["moran"].root == "podcasts"
    assert rows["moran"].path == "E10/moran.wav"
    assert rows["cam-1"].root == ""
    converted = await uow.repository(Episode).get(episode.id)
    assert converted is not None
    assert converted.storage == "reference"


async def test_dry_run_writes_nothing_and_flips_nothing(
    uow, tmp_path: Path, bucket: CountingStore, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    episode, _sources, _media = await _reference_episode(
        uow, tmp_path, monkeypatch
    )

    result = await _service(uow, tmp_path, bucket).convert_episode(
        episode.id, dry_run=True
    )

    assert result.files_failed == 0
    assert result.files_planned_copy == 2
    assert result.files_copied == 0
    assert result.rows_flipped == 0
    assert bucket.put_count == 0
    assert await bucket.head(ANGLE_KEY) is None
    rows = await _rows(uow, episode.id)
    assert all(row.root == "podcasts" for row in rows.values())


async def test_converted_source_is_workcache_media_and_tracks_eligible(
    uow,  # type: ignore[no-untyped-def]
    tmp_path: Path,
    bucket: CountingStore,
    cache: WorkingSetCache,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    episode, sources, media = await _reference_episode(
        uow, tmp_path, monkeypatch
    )
    datasets_dir = tmp_path / "datasets"

    # Unconverted: pinning, playback and extraction all use the media root.
    paths, pinned = await pin_sources(
        bucket, cache, datasets_dir, [sources["angle"]]
    )
    assert paths[sources["angle"].id] == media / "E10" / "cam1.mp4"
    assert pinned == []
    media_service = MediaService(uow, datasets_dir=datasets_dir, store=bucket)
    handle = await media_service.resolve(episode.id, sources["angle"].id)
    assert handle.path == media / "E10" / "cam1.mp4"
    assert handle.key is None

    await _service(uow, tmp_path, bucket).convert_episode(episode.id)
    rows = await _rows(uow, episode.id)
    angle = rows["cam-1"]

    # Converted: the same seams now treat it as a managed bucket master.
    paths, pinned = await pin_sources(bucket, cache, datasets_dir, [angle])
    assert pinned == [paths[angle.id]]
    assert paths[angle.id].is_file()
    assert paths[angle.id].read_bytes() == ANGLE_BYTES
    cache.unpin(pinned)

    handle = await media_service.resolve(episode.id, angle.id)
    assert handle.key == ANGLE_KEY
    assert handle.path is None

    tracks = TrackService(
        uow, datasets_dir=datasets_dir, store=bucket, cache=cache
    )
    extracted = await tracks._master_for_extraction(_SourceRef.of(angle))  # noqa: SLF001
    assert extracted.is_file()
    assert extracted.read_bytes() == ANGLE_BYTES


def _valid_settings(tmp_path: Path, **overrides: object) -> Settings:
    secret = tmp_path / "secret.txt"
    secret.write_text("test-secret\n", encoding="utf-8")
    return Settings(
        _env_file=None,
        s3_endpoint_url="https://s3.example.test:9000",
        s3_bucket="bucket",
        s3_access_key_file=secret,
        s3_secret_key_file=secret,
        datasets_dir=tmp_path / "datasets",
        **overrides,  # type: ignore[arg-type]
    )


async def test_tool_check_config_exit_codes(tmp_path: Path) -> None:
    from tools.import_reference_masters import main

    assert main(["--check-config"], config=_valid_settings(tmp_path)) == 0
    assert main(["--check-config"], config=Settings(_env_file=None)) == 2
    assert main([], config=Settings(_env_file=None)) == 2


async def test_tool_convert_dry_run_then_real_run(
    uow, session, tmp_path: Path, bucket: CountingStore,  # type: ignore[no-untyped-def]
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tools.import_reference_masters as tool

    episode, _sources, _media = await _reference_episode(
        uow, tmp_path, monkeypatch
    )

    @asynccontextmanager
    async def shared_session() -> AsyncIterator[object]:
        yield session

    config = tool.import_config_from_settings(_valid_settings(tmp_path))
    planned = await tool._convert(  # noqa: SLF001 - the tool's own async entry
        config,
        episode_id=None,
        dry_run=True,
        store=bucket,
        session_factory=shared_session,  # type: ignore[arg-type]
    )
    assert planned.files_failed == 0
    assert planned.files_planned_copy == 2
    assert bucket.put_count == 0
    rows = await _rows(uow, episode.id)
    assert all(row.root == "podcasts" for row in rows.values())

    result = await tool._convert(  # noqa: SLF001
        config,
        episode_id=None,
        dry_run=False,
        store=bucket,
        session_factory=shared_session,  # type: ignore[arg-type]
    )
    assert result.files_failed == 0
    assert result.files_copied == 2
    assert result.rows_flipped == 3
    rows = await _rows(uow, episode.id)
    assert all(row.root == "" for row in rows.values())
    assert await read_bytes(bucket, ANGLE_KEY) == ANGLE_BYTES


def test_tool_main_plumbing_dry_run_and_failure_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import tools.import_reference_masters as tool

    calls: list[dict[str, object]] = []

    async def fake_convert(config, **kwargs):  # type: ignore[no-untyped-def]
        calls.append({"config": config, **kwargs})
        from app.services.reference_import import ReferenceImportResult

        return ReferenceImportResult(
            files_failed=1,
            failures=[("E10/cam1.mp4", "source file missing")],
        )

    monkeypatch.setattr(tool, "_convert", fake_convert)
    code = tool.main(
        ["--dry-run"], config=_valid_settings(tmp_path), store=object()  # type: ignore[arg-type]
    )
    assert code == 1  # one failed file
    assert calls[0]["dry_run"] is True
    out_err = capsys.readouterr()
    assert "dry_run=true" in out_err.out
    assert "source file missing" in out_err.err


async def test_create_reference_with_store_imports_and_registers_managed(
    uow, tmp_path: Path, bucket: CountingStore, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    require_ffmpeg()
    media = _media_root(tmp_path, monkeypatch)
    master = make_multitrack_video(media / "E10" / "all.mp4")
    datasets = tmp_path / "datasets"
    show = await ShowService(uow).create("Reference Show")
    service = IngestService(
        uow,
        datasets_dir=datasets,
        upload_dir=tmp_path / "uploads",
        store=bucket,
    )

    episode = await service.create_reference(
        show.id, "S7E10", root_name="podcasts", source_path="E10"
    )

    assert episode.status == "ready"
    assert episode.storage == "managed"
    assert episode.media_root == ""
    assert all(source.root == "" for source in episode.sources)
    prefix = f"datasets/{episode.workspace}/"
    keys = [
        entry.key
        async for entry in bucket.list_objects(prefix)
        if not entry.is_prefix
    ]
    masters = [key for key in keys if key.endswith(".mp4")]
    assert len(masters) == 1
    assert await read_bytes(bucket, masters[0]) == master.read_bytes()
    assert f"{prefix}episode.toml" in keys
    assert (datasets / episode.workspace / "episode.toml").is_file()
    # The media root was only read.
    assert master.is_file()
