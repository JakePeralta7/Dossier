"""Multi-track recordings: named audio streams become speaker sources."""

from __future__ import annotations

from pathlib import Path

from app.media.audio import decode_audio, extract_audio_stream, extract_audio_streams
from app.media.bundle import KIND_ANGLE, KIND_MIC, discover
from app.media.probe import probe
from app.repositories.episode import EpisodeRepository
from app.services.ingest import IngestService
from app.services.shows import ShowService
from tests.media_fixtures import make_multitrack_video


def _service(uow, tmp_path: Path) -> IngestService:  # type: ignore[no-untyped-def]
    return IngestService(
        uow,
        datasets_dir=tmp_path / "datasets",
        upload_dir=tmp_path / "uploads",
    )


def test_discover_named_tracks(tmp_path: Path) -> None:
    folder = tmp_path / "E10"
    make_multitrack_video(folder / "all.mp4", speakers=("Illor", "Vered", "Shani"))

    bundle = discover(folder)

    angles = [source for source in bundle.sources if source.kind == KIND_ANGLE]
    mics = [source for source in bundle.sources if source.kind == KIND_MIC]
    assert len(angles) == 1
    assert [source.key for source in mics] == ["illor", "vered", "shani"]
    assert [source.stream_index for source in mics] == [1, 2, 3]
    assert {source.path for source in mics} == {angles[0].path}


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

    episode = await _service(uow, tmp_path).create(
        show.id, "S7E10", source_path=source
    )

    assert episode.status == "ready"
    assert episode.storage == "managed"
    mics = [item for item in episode.sources if item.kind == KIND_MIC]
    assert [item.key for item in mics] == ["illor", "vered", "moran"]
    assert [item.stream_index for item in mics] == [1, 2, 3]
    assert all(item.sha256 == "" for item in mics)
    assert len({item.path for item in mics}) == 1
    angle = next(item for item in episode.sources if item.kind == KIND_ANGLE)
    assert angle.sha256 == episode.source_hash

    manifest = datasets / episode.workspace / "episode.toml"
    text = manifest.read_text(encoding="utf-8")
    assert "stream = 1" in text
    assert "stream = 3" in text


async def test_reference_ingest_keeps_media_outside_dataset(
    uow, tmp_path, monkeypatch
) -> None:  # type: ignore[no-untyped-def]
    media = tmp_path / "media"
    make_multitrack_video(media / "E10" / "all.mp4", speakers=("Illor", "Vered"))
    make_multitrack_video(
        media / "E10" / "girls.mp4", speakers=("Illor", "Vered")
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

    episode = await _service(uow, tmp_path).create_reference(
        show.id,
        "S7E10",
        root_name="podcasts",
        source_path="E10",
    )

    assert episode.status == "ready"
    assert episode.storage == "reference"
    assert episode.workspace
    assert (datasets / episode.workspace).is_dir()
    angles = [item for item in episode.sources if item.kind == KIND_ANGLE]
    mics = [item for item in episode.sources if item.kind == KIND_MIC]
    assert len(angles) == 2
    assert [item.stream_index for item in mics] == [1, 2]
    assert all(item.root == "podcasts" for item in episode.sources)
    assert all(not (datasets / item.path).exists() for item in episode.sources)
    assert await uow.repo(EpisodeRepository).count_for_show(show.id) == 1

    refreshed = await _service(uow, tmp_path).ingest(episode.id)
    assert refreshed.status == "ready"
    assert refreshed.workspace == episode.workspace
    workspaces = [path for path in (datasets / "shows").glob("*/*") if path.is_dir()]
    assert len(workspaces) == 1
    assert len([item for item in refreshed.sources if item.kind == KIND_ANGLE]) == 2
    assert len([item for item in refreshed.sources if item.kind == KIND_MIC]) == 2
