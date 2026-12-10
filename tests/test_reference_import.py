"""Phase 2: reference-master bucketing (conversion service + tool).

The bucket is the shared in-memory fake (counting PUTs); the media root
is a temp directory. Converted masters must land at the managed key under
the episode workspace, flip their rows, and become workcache/media
eligible, while unconverted reference rows fail visibly (no SMB reads).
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
from app.storage.base import ObjectStore, PutResult
from app.storage.cache import WorkingSetCache
from tests.factories import EpisodeFactory, ShowFactory
from tests.fakes import CountingStore as _SharedCountingStore
from tests.media_fixtures import make_multitrack_video, require_ffmpeg

WORKSPACE = "shows/refshow/ep-one"
ANGLE_KEY = f"datasets/{WORKSPACE}/angles/cam-1.mp4"
MIC_KEY = f"datasets/{WORKSPACE}/audio/moran.wav"
ANGLE_BYTES = b"angle-bytes"
MIC_BYTES = b"mic-bytes"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class CountingStore(_SharedCountingStore):
    """Fake bucket counting PUTs (idempotency assertions)."""


class _CorruptFirstPutStore(CountingStore):
    """First PUT of the angle key stores impostor bytes and reports them.

    Simulates a PUT whose stored bytes do not verify against the local
    digest: the service must fail the file, leave the object in the
    bucket, and only adopt it on a later run once a re-hash of the stored
    bytes matches the source file.
    """

    def __init__(self) -> None:
        super().__init__()
        self._corrupted = False

    async def put_stream(
        self, key: str, stream: BinaryIO, *, size_hint: int | None = None
    ) -> PutResult:
        data = stream.read()
        if isinstance(data, str):
            data = data.encode()
        if key == ANGLE_KEY and not self._corrupted:
            self._corrupted = True
            impostor = b"X" * len(data)
            self.put(key, impostor)
            self.put_count += 1
            return PutResult(
                key=key, sha256=sha(impostor), size_bytes=len(impostor)
            )
        return await super().put_stream(key, io.BytesIO(data), size_hint=size_hint)


@pytest.fixture
def bucket(tmp_path: Path) -> CountingStore:
    return CountingStore()


@pytest.fixture
def cache(tmp_path: Path) -> WorkingSetCache:
    return WorkingSetCache(tmp_path / "cache", max_bytes=10 * 1024 * 1024)


async def put_bytes(store: ObjectStore, key: str, data: bytes) -> None:
    await store.put_stream(key, io.BytesIO(data), size_hint=len(data))


async def read_bytes(store: ObjectStore, key: str) -> bytes:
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


async def test_dry_run_same_size_impostor_is_not_a_planned_skip(
    uow, tmp_path: Path, bucket: CountingStore, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    episode, _sources, _media = await _reference_episode(uow, tmp_path, monkeypatch)
    impostor = b"X" * len(ANGLE_BYTES)  # same size, different content
    await put_bytes(bucket, ANGLE_KEY, impostor)
    bucket.put_count = 0

    result = await _service(uow, tmp_path, bucket).convert_episode(
        episode.id, dry_run=True
    )

    assert result.failures == [("E10/cam1.mp4", "existing object differs")]
    assert result.files_planned_skip == 0  # size alone never verifies
    assert result.files_planned_copy == 1  # the mic file only
    assert bucket.put_count == 0
    assert await read_bytes(bucket, ANGLE_KEY) == impostor  # untouched
    rows = await _rows(uow, episode.id)
    assert all(row.root == "podcasts" for row in rows.values())


async def test_dry_run_verified_object_plans_skip_after_rehash(
    uow, tmp_path: Path, bucket: CountingStore, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    episode, _sources, _media = await _reference_episode(uow, tmp_path, monkeypatch)
    await put_bytes(bucket, ANGLE_KEY, ANGLE_BYTES)
    await put_bytes(bucket, MIC_KEY, MIC_BYTES)
    bucket.put_count = 0

    result = await _service(uow, tmp_path, bucket).convert_episode(
        episode.id, dry_run=True
    )

    assert result.files_failed == 0
    assert result.files_planned_skip == 2
    assert result.files_planned_copy == 0
    assert bucket.put_count == 0
    rows = await _rows(uow, episode.id)
    assert all(row.root == "podcasts" for row in rows.values())


async def test_put_verify_mismatch_leaves_object_then_rerun_adopts_after_rehash(
    uow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    bucket = _CorruptFirstPutStore()
    episode, _sources, _media = await _reference_episode(uow, tmp_path, monkeypatch)
    service = _service(uow, tmp_path, bucket)  # type: ignore[arg-type]
    impostor = b"X" * len(ANGLE_BYTES)

    first = await service.convert_episode(episode.id)

    assert first.failures == [("E10/cam1.mp4", "sha256 mismatch")]
    assert await read_bytes(bucket, ANGLE_KEY) == impostor  # left in the bucket
    rows = await _rows(uow, episode.id)
    assert rows["cam-1"].root == "podcasts"  # no flip on a verify mismatch
    assert rows["moran"].root == ""

    # Honest re-run while the stored bytes are still wrong: re-hash
    # refuses adoption (no PUT, no flip).
    puts_before = bucket.put_count
    second = await service.convert_episode(episode.id)
    assert second.failures == [("E10/cam1.mp4", "existing object differs")]
    assert bucket.put_count == puts_before
    rows = await _rows(uow, episode.id)
    assert rows["cam-1"].root == "podcasts"

    # Once the stored bytes are the source bytes, a re-run adopts the
    # object by verified skip (still no PUT) and flips.
    bucket.put(ANGLE_KEY, ANGLE_BYTES)
    third = await service.convert_episode(episode.id)
    assert third.failures == []
    assert third.files_skipped_verified == 1
    assert third.files_copied == 0
    assert bucket.put_count == puts_before
    rows = await _rows(uow, episode.id)
    assert rows["cam-1"].root == ""


async def test_flip_commit_failure_is_per_file_and_counters_stay_honest(
    uow, tmp_path: Path, bucket: CountingStore, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    episode, _sources, _media = await _reference_episode(uow, tmp_path, monkeypatch)
    original_commit = uow.commit
    attempts = {"count": 0}

    async def flaky_commit() -> None:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RuntimeError("db exploded with SECRET-SENTINEL-VALUE inside")
        await original_commit()

    monkeypatch.setattr(uow, "commit", flaky_commit)

    result = await _service(uow, tmp_path, bucket).convert_episode(episode.id)

    # The run did not abort: the angle file failed per-file with a fixed
    # reason, the mic file converted, and counters reflect only the mic.
    assert result.failures == [("E10/cam1.mp4", "row flip failed")]
    assert "SECRET-SENTINEL-VALUE" not in str(result.failures)
    assert result.files_copied == 2
    assert result.rows_flipped == 1  # mic row only; angle group has two rows
    assert result.episodes_flipped == 0
    assert await bucket.head(ANGLE_KEY) is not None  # copied object left behind
    rows = await _rows(uow, episode.id)
    assert rows["cam-1"].root == "podcasts"
    assert rows["vered"].root == "podcasts"
    assert rows["moran"].root == ""
    converted = await uow.repository(Episode).get(episode.id)
    assert converted is not None
    assert converted.storage == "reference"


async def test_changed_during_flip_records_failure_and_continues(
    uow, tmp_path: Path, bucket: CountingStore, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    episode, _sources, _media = await _reference_episode(uow, tmp_path, monkeypatch)
    service = _service(uow, tmp_path, bucket)
    original_flip = service._flip_group  # noqa: SLF001 - seam under test
    calls = {"count": 0}

    async def flip_after_moving_source(episode_id, group, new_path, computed_sha, result):  # type: ignore[no-untyped-def]
        calls["count"] += 1
        if calls["count"] == 1:
            rows = await uow.repo(SourceRepository).list_for_episode(episode_id)
            angle = next(row for row in rows if row.key == "cam-1")
            angle.path = "E10/moved.mp4"
            await uow.commit()
        return await original_flip(episode_id, group, new_path, computed_sha, result)

    monkeypatch.setattr(service, "_flip_group", flip_after_moving_source)

    result = await service.convert_episode(episode.id)

    assert result.failures == [("E10/cam1.mp4", "source changed during import")]
    assert result.files_copied == 2
    assert result.rows_flipped == 1  # mic row only
    assert result.episodes_flipped == 0
    rows = await _rows(uow, episode.id)
    assert rows["cam-1"].root == "podcasts"
    assert rows["cam-1"].path == "E10/moved.mp4"  # the concurrent change stands
    assert rows["moran"].root == ""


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

    # Unconverted: pinning and playback fail visibly (bucket is authoritative).
    from app.core.exceptions import NotFoundError, StorageNotFoundError

    with pytest.raises(StorageNotFoundError):
        await pin_sources(bucket, cache, [sources["angle"]])
    media_service = MediaService(uow, datasets_dir=datasets_dir, store=bucket)
    with pytest.raises(NotFoundError):
        await media_service.resolve(episode.id, sources["angle"].id)

    await _service(uow, tmp_path, bucket).convert_episode(episode.id)
    rows = await _rows(uow, episode.id)
    angle = rows["cam-1"]

    # Converted: the same seams now treat it as a managed bucket master.
    paths, pinned = await pin_sources(bucket, cache, [angle])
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


async def test_tool_threads_resolved_addressing_style_to_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tools.import_reference_masters as tool

    config = tool.import_config_from_settings(
        _valid_settings(tmp_path, s3_addressing_style="virtual")
    )
    assert config.addressing_style == "virtual"

    captured: dict[str, object] = {}

    def fake_factory(**kwargs: object) -> object:
        captured.update(kwargs)
        return object()

    def exploding_session_factory() -> None:
        raise RuntimeError("session factory reached after store construction")

    monkeypatch.setattr(tool, "create_s3_object_store", fake_factory)
    with pytest.raises(RuntimeError, match="session factory reached"):
        await tool._convert(  # noqa: SLF001 - the tool's own async entry
            config,
            episode_id=None,
            dry_run=True,
            store=None,
            session_factory=exploding_session_factory,  # type: ignore[arg-type]
        )
    assert captured["addressing_style"] == "virtual"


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
