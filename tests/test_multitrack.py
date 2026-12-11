"""Multi-track recordings: the program mix is not a microphone."""

from __future__ import annotations

import io
import shutil
from pathlib import Path

import pytest

import app.media.bundle as bundle_module
from app.media.audio import decode_audio, extract_audio_stream, extract_audio_streams
from app.media.bundle import (
    KIND_ANGLE,
    KIND_MIC,
    ROLE_PROGRAM,
    discover,
)
from app.media.probe import ProbeResult, VideoInfo, probe
from app.media.storage import UploadItem
from app.repositories.episode import EpisodeRepository
from app.services.ingest import IngestService
from app.services.shows import ShowService
from tests.fakes import FakeObjectStore
from tests.media_fixtures import (
    make_mixed_multitrack_video,
    make_multitrack_video,
    make_video,
)


def _service(uow, tmp_path: Path) -> IngestService:  # type: ignore[no-untyped-def]
    service = IngestService(
        uow,
        datasets_dir=tmp_path / "datasets",
        upload_dir=tmp_path / "uploads",
        store=FakeObjectStore(),
    )
    service.fake_store = service._store  # type: ignore[attr-defined]
    return service


def _upload_items(source: Path) -> list[UploadItem]:
    return [
        UploadItem(
            filename=f"bundle/{path.relative_to(source).as_posix()}",
            stream=io.BytesIO(path.read_bytes()),
        )
        for path in sorted(source.rglob("*"))
        if path.is_file()
    ]


def _video_result(
    path: Path,
    *,
    index: int,
    disposition: frozenset[str] = frozenset(),
) -> ProbeResult:
    return ProbeResult(
        path=path,
        format_name="mp4",
        duration_s=1.0,
        size_bytes=path.stat().st_size,
        video=VideoInfo(
            index=index,
            codec="h264",
            width=160,
            height=120,
            fps=10.0,
            disposition=disposition,
        ),
        audio=None,
    )


def test_discover_named_tracks_skips_the_default_mix(tmp_path: Path) -> None:
    folder = tmp_path / "E10"
    make_multitrack_video(folder / "all.mp4", speakers=("Illor", "Vered", "Shani"))

    bundle = discover(folder)

    angles = [source for source in bundle.sources if source.kind == KIND_ANGLE]
    mics = [source for source in bundle.sources if source.kind == KIND_MIC]
    assert len(angles) == 1
    assert angles[0].role == ROLE_PROGRAM
    # The first audio stream is the default program mix, not a speaker.
    assert [source.key for source in mics] == ["vered", "shani"]
    assert [source.stream_index for source in mics] == [2, 3]
    assert {source.path for source in mics} == {angles[0].path}


def test_discover_mixed_program_and_mics(tmp_path: Path) -> None:
    folder = tmp_path / "E10"
    make_mixed_multitrack_video(folder / "all.mp4", speakers=("Illor", "Vered"))

    bundle = discover(folder)

    angles = bundle.angles
    mics = bundle.mics
    assert len(angles) == 1
    assert angles[0].role == ROLE_PROGRAM
    assert [source.key for source in mics] == ["illor", "vered"]
    assert [source.stream_index for source in mics] == [2, 3]
    # The stereo program mix (stream 1) is never a microphone.
    assert 1 not in {source.stream_index for source in mics}
    assert {source.path for source in mics} == {angles[0].path}


def test_generic_track_title_falls_back_to_the_stream_index(tmp_path: Path) -> None:
    folder = tmp_path / "E10"
    make_multitrack_video(
        folder / "all.mp4", speakers=("Mix", "track 2", "Shani")
    )

    bundle = discover(folder)

    assert [source.key for source in bundle.mics] == ["audio2", "shani"]


def test_program_angle_prefers_default_disposition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "bundle"
    (root / "angles").mkdir(parents=True)
    first = root / "angles" / "a.mp4"
    second = root / "angles" / "b.mp4"
    first.write_bytes(b"a")
    second.write_bytes(b"b")
    results = {
        "a.mp4": _video_result(first, index=0),
        "b.mp4": _video_result(
            second, index=5, disposition=frozenset({"default"})
        ),
    }
    monkeypatch.setattr(bundle_module, "probe", lambda path: results[path.name])

    bundle = discover(root)

    assert bundle.program is not None
    assert bundle.program.path == second.resolve()


def test_program_angle_falls_back_to_lowest_video_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "bundle"
    (root / "angles").mkdir(parents=True)
    first = root / "angles" / "a.mp4"
    second = root / "angles" / "b.mp4"
    first.write_bytes(b"a")
    second.write_bytes(b"b")
    results = {
        "a.mp4": _video_result(first, index=3),
        "b.mp4": _video_result(second, index=1),
    }
    monkeypatch.setattr(bundle_module, "probe", lambda path: results[path.name])

    bundle = discover(root)

    assert bundle.program is not None
    assert bundle.program.path == second.resolve()


def test_duplicate_angle_files_collapse_with_a_warning(tmp_path: Path) -> None:
    folder = tmp_path / "bundle"
    (folder / "angles").mkdir(parents=True)
    make_video(folder / "angles" / "cam0.mp4")
    shutil.copyfile(folder / "angles" / "cam0.mp4", folder / "angles" / "cam1.mp4")

    bundle = discover(folder)

    assert len(bundle.angles) == 1
    warnings = " ".join(bundle.warnings)
    assert "duplicate content ignored" in warnings
    assert "cam0.mp4" in warnings
    assert "cam1.mp4" in warnings


def test_extract_stream_to_local_cache(tmp_path: Path) -> None:
    video = make_multitrack_video(
        tmp_path / "all.mp4", speakers=("Illor", "Vered"), duration=1.0
    )
    cache = tmp_path / "analysis" / "audio" / "speaker.flac"
    other = tmp_path / "analysis" / "audio" / "other.flac"

    extract_audio_stream(video, cache, stream_index=1)
    extract_audio_streams(video, {2: other})

    assert cache.is_file()
    assert other.is_file()
    assert probe(cache).audio is not None
    samples = decode_audio(cache)
    assert samples.size > 0
    assert decode_audio(video, stream_index=2).size > 0


async def test_ingest_persists_stream_indexes(uow, tmp_path) -> None:  # type: ignore[no-untyped-def]
    datasets = tmp_path / "datasets"
    source = datasets / "incoming" / "E10"
    make_multitrack_video(source / "all.mp4", speakers=("Illor", "Vered", "Moran"))
    show = await ShowService(uow).create("Multitrack Show")

    episode = await _service(uow, tmp_path).create_from_upload(
        show.id, "S7E10", _upload_items(source)
    )

    assert episode.status == "ready"
    assert episode.storage == "managed"
    mics = [item for item in episode.sources if item.kind == KIND_MIC]
    assert [item.key for item in mics] == ["vered", "moran"]
    assert [item.stream_index for item in mics] == [2, 3]
    assert all(item.sha256 == "" for item in mics)
    assert len({item.path for item in mics}) == 1
    angle = next(item for item in episode.sources if item.kind == KIND_ANGLE)
    assert angle.sha256 == episode.source_hash

    manifest = datasets / episode.workspace / "episode.toml"
    text = manifest.read_text(encoding="utf-8")
    assert "stream = 2" in text
    assert "stream = 3" in text


async def test_reference_ingest_keeps_media_outside_dataset(
    uow, tmp_path, monkeypatch
) -> None:  # type: ignore[no-untyped-def]
    media = tmp_path / "media"
    make_multitrack_video(media / "E10" / "all.mp4", speakers=("Illor", "Vered"))
    make_multitrack_video(
        media / "E10" / "girls.mp4", speakers=("Dana", "Amit")
    )
    datasets = tmp_path / "datasets"
    show = await ShowService(uow).create("Reference Show")
    from app.config import settings

    monkeypatch.setattr(settings, "media_roots_file", None)
    monkeypatch.setattr(
        settings,
        "media_roots",
        f'[{{"name":"podcasts","kind":"smb","path":"{media.as_posix()}"}}]',
    )

    service = _service(uow, tmp_path)
    episode = await service.create_reference(
        show.id,
        "S7E10",
        root_name="podcasts",
        source_path="E10",
    )
    fake_store = service.fake_store  # type: ignore[attr-defined]

    assert episode.status == "ready"
    # Masters are imported into the bucket at creation and register managed.
    assert episode.storage == "managed"
    assert episode.workspace
    assert (datasets / episode.workspace).is_dir()
    angles = [item for item in episode.sources if item.kind == KIND_ANGLE]
    mics = [item for item in episode.sources if item.kind == KIND_MIC]
    assert len(angles) == 2
    assert [item.stream_index for item in mics] == [2]
    assert all(item.root == "" for item in episode.sources)
    assert all(f"datasets/{item.path}" in fake_store.objects for item in episode.sources)
    assert all(not (datasets / item.path).exists() for item in episode.sources)
    assert await uow.repo(EpisodeRepository).count_for_show(show.id) == 1

    refresh_service = _service(uow, tmp_path)
    refresh_service.fake_store = fake_store  # type: ignore[attr-defined]
    refresh_service._store = fake_store  # noqa: SLF001
    from app.services.episodes import EpisodeService

    await EpisodeService(uow).update(episode.id, status="failed")
    refreshed = await refresh_service.ingest(episode.id)
    assert refreshed.status == "ready"
    assert refreshed.workspace == episode.workspace
    workspaces = [path for path in (datasets / "shows").glob("*/*") if path.is_dir()]
    assert len(workspaces) == 1
    assert len([item for item in refreshed.sources if item.kind == KIND_ANGLE]) == 2
    assert len([item for item in refreshed.sources if item.kind == KIND_MIC]) == 1
