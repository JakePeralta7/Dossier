"""Ingest: hashing, storage layout, dedupe, failure and re-ingest."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from app.core.exceptions import InvalidMediaError, InvalidOperationError
from app.media.storage import UploadItem
from app.repositories.episode import EpisodeRepository, SourceRepository
from app.services.episodes import EpisodeService
from app.services.ingest import IngestService
from app.services.shows import ShowService
from tests.media_fixtures import make_bundle, make_video


def _service(uow, tmp_path: Path) -> IngestService:  # type: ignore[no-untyped-def]
    return IngestService(
        uow,
        datasets_dir=tmp_path / "datasets",
        upload_dir=tmp_path / "uploads",
    )


async def test_ingest_bundle_creates_ready_episode(uow, tmp_path) -> None:  # type: ignore[no-untyped-def]
    datasets = tmp_path / "datasets"
    source = make_bundle(datasets / "incoming" / "bundle", spec=True)
    show = await ShowService(uow).create("Ingest Show")

    episode = await _service(uow, tmp_path).create(
        show.id, "Episode 12", source_path=source
    )

    assert episode.status == "ready"
    assert episode.duration_s == pytest.approx(1.0, abs=0.3)
    assert episode.source_hash is not None
    assert len(episode.source_hash) == 64

    assert sorted(item.kind for item in episode.sources) == [
        "angle",
        "angle",
        "mic",
        "mic",
    ]
    for item in episode.sources:
        assert not Path(item.path).is_absolute()
        assert item.path.startswith("shows/ingest-show/episode-12/")
        assert (datasets / item.path).is_file()
        assert len(item.sha256) == 64

    program = next(
        item for item in episode.sources if item.kind == "angle" and item.key == "cam0"
    )
    assert program.sha256 == episode.source_hash

    manifest = datasets / "shows" / "ingest-show" / "episode-12" / "episode.toml"
    assert manifest.is_file()
    text = manifest.read_text(encoding="utf-8")
    assert 'kind = "multicam"' in text
    assert 'title = "Episode 12"' in text
    assert "[[angles]]" in text
    assert "[[audio]]" in text


async def test_duplicate_program_hash_is_a_noop(uow, tmp_path) -> None:  # type: ignore[no-untyped-def]
    datasets = tmp_path / "datasets"
    source = make_bundle(datasets / "incoming" / "bundle", spec=True)
    show = await ShowService(uow).create("Dedupe Show")
    service = _service(uow, tmp_path)

    first = await service.create(show.id, "Episode 12", source_path=source)
    second = await service.create(show.id, "A different title", source_path=source)

    assert second.id == first.id
    assert await uow.repo(EpisodeRepository).count_for_show(show.id) == 1
    assert len(await uow.repo(SourceRepository).list_for_episode(first.id)) == 4


async def test_failure_marks_failed_and_can_be_reingested(
    uow,  # type: ignore[no-untyped-def]
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.services.ingest as ingest_module

    datasets = tmp_path / "datasets"
    source = make_bundle(datasets / "incoming" / "bundle", spec=True)
    show = await ShowService(uow).create("Failure Show")
    service = _service(uow, tmp_path)

    def boom(*_args: object, **_kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(ingest_module, "_materialize", boom)
    with pytest.raises(InvalidMediaError):
        await service.create(show.id, "Episode 12", source_path=source)

    episodes = await uow.repo(EpisodeRepository).list_for_show(show.id)
    assert len(episodes) == 1
    failed = episodes[0]
    assert failed.status == "failed"
    assert await uow.repo(SourceRepository).list_for_episode(failed.id) == []

    monkeypatch.undo()
    retried = await service.ingest(failed.id, source_path=source)

    assert retried.id == failed.id
    assert retried.status == "ready"
    assert len(retried.sources) == 4


async def test_source_path_outside_datasets_is_rejected(uow, tmp_path) -> None:  # type: ignore[no-untyped-def]
    source = make_bundle(tmp_path / "outside" / "bundle", spec=True)
    show = await ShowService(uow).create("Outside Show")

    with pytest.raises(InvalidOperationError):
        await _service(uow, tmp_path).create(show.id, "", source_path=source)

    assert await uow.repo(EpisodeRepository).count_for_show(show.id) == 0


async def test_upload_stages_and_moves_files(uow, tmp_path) -> None:  # type: ignore[no-untyped-def]
    datasets = tmp_path / "datasets"
    source = make_bundle(tmp_path / "source", spec=True)
    show = await ShowService(uow).create("Upload Show")
    items = [
        UploadItem(
            filename=f"MyEpisode/{path.relative_to(source).as_posix()}",
            stream=io.BytesIO(path.read_bytes()),
        )
        for path in sorted(source.rglob("*"))
        if path.is_file()
    ]

    episode = await _service(uow, tmp_path).create_from_upload(
        show.id, "Uploaded", items
    )

    assert episode.status == "ready"
    assert len(episode.sources) == 4
    for item in episode.sources:
        assert (datasets / item.path).is_file()
    assert list((tmp_path / "uploads").iterdir()) == []


async def test_upload_path_escape_is_rejected(uow, tmp_path) -> None:  # type: ignore[no-untyped-def]
    show = await ShowService(uow).create("Escape Upload Show")

    with pytest.raises(InvalidOperationError):
        await _service(uow, tmp_path).create_from_upload(
            show.id,
            "",
            [UploadItem(filename="../evil.mp4", stream=io.BytesIO(b"not media"))],
        )

    assert await uow.repo(EpisodeRepository).count_for_show(show.id) == 0


async def test_single_file_creates_angle_and_mixed(uow, tmp_path) -> None:  # type: ignore[no-untyped-def]
    datasets = tmp_path / "datasets"
    clip = make_video(datasets / "incoming" / "clip.mp4", audio=True)
    show = await ShowService(uow).create("Single File Show")

    episode = await _service(uow, tmp_path).create(show.id, "", source_path=clip)

    assert episode.title == "clip"
    assert sorted(item.kind for item in episode.sources) == ["angle", "mixed"]
    assert len({item.path for item in episode.sources}) == 1
    assert (datasets / episode.sources[0].path).is_file()


async def test_reingest_in_place_uses_stored_manifest(uow, tmp_path) -> None:  # type: ignore[no-untyped-def]
    datasets = tmp_path / "datasets"
    source = make_bundle(datasets / "incoming" / "bundle", spec=True)
    show = await ShowService(uow).create("In Place Show")
    service = _service(uow, tmp_path)

    episode = await service.create(show.id, "Episode 12", source_path=source)
    before = {item.id: item.path for item in episode.sources}
    await EpisodeService(uow).update(episode.id, status="failed")

    retried = await service.ingest(episode.id)

    assert retried.status == "ready"
    after = {item.path for item in retried.sources}
    assert after == set(before.values())
    assert len(retried.sources) == 4
