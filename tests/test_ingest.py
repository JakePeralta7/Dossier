"""Ingest: hashing, storage layout, dedupe, failure and re-ingest."""

from __future__ import annotations

import io
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from app.core.exceptions import InvalidMediaError, InvalidOperationError
from app.media.storage import UploadItem, safe_relative_path, stage_uploads
from app.models.episode import Episode
from app.models.show import Show
from app.repositories.episode import EpisodeRepository, SourceRepository
from app.services.episodes import EpisodeService
from app.services.ingest import IngestService
from app.services.seasons import SeasonService
from app.services.shows import ShowService
from tests.fakes import FakeObjectStore
from tests.media_fixtures import make_bundle, make_video


async def _season_id(uow, show_id: UUID) -> UUID:  # type: ignore[no-untyped-def]
    season, _count = await SeasonService(uow).create(
        show_id, f"Season {uuid4().hex[:8]}"
    )
    return season.id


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
    """Upload items for a bundle directory (or a single media file)."""

    if source.is_file():
        return [UploadItem(filename=source.name, stream=io.BytesIO(source.read_bytes()))]
    return [
        UploadItem(
            filename=f"bundle/{path.relative_to(source).as_posix()}",
            stream=io.BytesIO(path.read_bytes()),
        )
        for path in sorted(source.rglob("*"))
        if path.is_file()
    ]


async def test_ingest_bundle_creates_ready_episode(uow, tmp_path) -> None:  # type: ignore[no-untyped-def]
    datasets = tmp_path / "datasets"
    source = make_bundle(datasets / "incoming" / "bundle", spec=True)
    show = await ShowService(uow).create("Ingest Show")

    service = _service(uow, tmp_path)
    episode = await service.create_from_upload(
        show.id, "Episode 12", _upload_items(source), season_id=await _season_id(uow, show.id)
    )
    fake_store = service.fake_store  # type: ignore[attr-defined]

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
        assert item.path.startswith("shows/ingest-show/episode-12-")
        assert f"datasets/{item.path}" in fake_store.objects
        assert len(item.sha256) == 64

    program = next(
        item for item in episode.sources if item.kind == "angle" and item.key == "cam0"
    )
    assert program.sha256 == episode.source_hash

    manifest = datasets / episode.workspace / "episode.toml"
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

    first = await service.create_from_upload(
        show.id, "Episode 12", _upload_items(source), season_id=await _season_id(uow, show.id)
    )
    second = await service.create_from_upload(
        show.id,
        "A different title",
        _upload_items(source),
        season_id=await _season_id(uow, show.id),
    )

    assert second.id == first.id
    assert await uow.repo(EpisodeRepository).count_for_show(show.id) == 1
    assert len(await uow.repo(SourceRepository).list_for_episode(first.id)) == 4


async def test_failure_marks_failed_and_can_be_reingested(
    uow,  # type: ignore[no-untyped-def]
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    datasets = tmp_path / "datasets"
    source = make_bundle(datasets / "incoming" / "bundle", spec=True)
    show = await ShowService(uow).create("Failure Show")
    service = _service(uow, tmp_path)

    async def boom(*_args: object, **_kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(service.fake_store, "put_stream", boom)  # type: ignore[attr-defined]
    with pytest.raises(InvalidMediaError):
        await service.create_from_upload(
            show.id,
            "Episode 12",
            _upload_items(source),
            season_id=await _season_id(uow, show.id),
        )

    episodes = await uow.repo(EpisodeRepository).list_for_show(show.id)
    assert len(episodes) == 1
    failed = episodes[0]
    assert failed.status == "failed"
    assert await uow.repo(SourceRepository).list_for_episode(failed.id) == []

    monkeypatch.undo()
    # The failed episode has no stored sources, so recovery is a fresh
    # upload (the bare server-path re-ingest mode was removed).
    recovered = await service.create_from_upload(
        show.id,
        "Episode 12",
        _upload_items(source),
        season_id=await _season_id(uow, show.id),
    )

    assert recovered.status == "ready"
    assert len(recovered.sources) == 4


async def test_ingest_integrity_error_keeps_the_outer_unit_usable(
    uow,  # type: ignore[no-untyped-def]
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    datasets = tmp_path / "datasets"
    source = make_bundle(datasets / "incoming" / "bundle", spec=True)
    show = await ShowService(uow).create("Race Show")
    service = _service(uow, tmp_path)
    bundle = await service._discover(source)
    source_hash = await service._program_hash(bundle)
    original = IngestService._persist

    async def racing_persist(self, *args: object, **kwargs: object) -> None:
        # Another ingest commits the same program hash after the pre-check.
        await self._uow.repository(Episode).add(
            Episode(
                show_id=show.id,
                title="Winner",
                status="ready",
                source_hash=source_hash,
            )
        )
        await original(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(IngestService, "_persist", racing_persist)

    async with uow.transaction():
        await ShowService(uow).create("Marker Show")
        episode = await service.create_from_upload(
            show.id,
            "Racer",
            _upload_items(source),
            season_id=await _season_id(uow, show.id),
        )

        # The IntegrityError path returned the winner instead of killing the
        # outer transaction.
        assert episode.title == "Winner"
        assert await uow.repository(Show).find_by(name="Marker Show") is not None

    assert await uow.repo(EpisodeRepository).count_for_show(show.id) == 2


async def test_upload_stages_and_moves_files(uow, tmp_path) -> None:  # type: ignore[no-untyped-def]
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

    service = _service(uow, tmp_path)
    episode = await service.create_from_upload(
        show.id, "Uploaded", items, season_id=await _season_id(uow, show.id)
    )
    fake_store = service.fake_store  # type: ignore[attr-defined]

    assert episode.status == "ready"
    assert len(episode.sources) == 4
    for item in episode.sources:
        assert f"datasets/{item.path}" in fake_store.objects
    assert list((tmp_path / "uploads").iterdir()) == []


async def test_upload_path_escape_is_rejected(uow, tmp_path) -> None:  # type: ignore[no-untyped-def]
    show = await ShowService(uow).create("Escape Upload Show")

    with pytest.raises(InvalidOperationError):
        await _service(uow, tmp_path).create_from_upload(
            show.id,
            "",
            [UploadItem(filename="../evil.mp4", stream=io.BytesIO(b"not media"))],
            season_id=await _season_id(uow, show.id),
        )

    assert await uow.repo(EpisodeRepository).count_for_show(show.id) == 0


async def test_single_file_creates_angle_and_mixed(uow, tmp_path) -> None:  # type: ignore[no-untyped-def]
    datasets = tmp_path / "datasets"
    clip = make_video(datasets / "incoming" / "clip.mp4", audio=True)
    show = await ShowService(uow).create("Single File Show")

    service = _service(uow, tmp_path)
    episode = await service.create_from_upload(
        show.id, "clip", _upload_items(clip), season_id=await _season_id(uow, show.id)
    )
    fake_store = service.fake_store  # type: ignore[attr-defined]

    assert episode.title == "clip"
    assert sorted(item.kind for item in episode.sources) == ["angle", "mixed"]
    assert len({item.path for item in episode.sources}) == 1
    assert f"datasets/{episode.sources[0].path}" in fake_store.objects


async def test_reingest_in_place_uses_stored_manifest(uow, tmp_path) -> None:  # type: ignore[no-untyped-def]
    datasets = tmp_path / "datasets"
    source = make_bundle(datasets / "incoming" / "bundle", spec=True)
    show = await ShowService(uow).create("In Place Show")
    service = _service(uow, tmp_path)

    episode = await service.create_from_upload(
        show.id, "Episode 12", _upload_items(source), season_id=await _season_id(uow, show.id)
    )
    before = {item.id: item.path for item in episode.sources}
    await EpisodeService(uow).update(episode.id, status="failed")

    retried = await service.ingest(episode.id)

    assert retried.status == "ready"
    after = {item.path for item in retried.sources}
    assert after == set(before.values())
    assert len(retried.sources) == 4


async def test_reingest_missing_bucket_object_is_invalid_operation(uow, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """Missing-object on the in-place path maps at the ingest boundary."""

    datasets = tmp_path / "datasets"
    source = make_bundle(datasets / "incoming" / "bundle", spec=True)
    show = await ShowService(uow).create("Missing Object Show")
    service = _service(uow, tmp_path)

    episode = await service.create_from_upload(
        show.id, "Episode 12", _upload_items(source), season_id=await _season_id(uow, show.id)
    )
    await EpisodeService(uow).update(episode.id, status="failed")
    fake_store = service.fake_store  # type: ignore[attr-defined]
    fake_store.objects.clear()  # masters + episode.toml gone from the bucket

    with pytest.raises(InvalidOperationError) as caught:
        await service.ingest(episode.id)

    assert type(caught.value) is InvalidOperationError
    assert "missing from object storage" in str(caught.value)


def test_safe_relative_path_rejects_windows_unsafe_names() -> None:
    for name in (
        "",
        "../evil.mp4",
        "C:\\evil.mp4",
        "a:b.mp4",
        "CON.mp4",
        "aux.wav",
        "LPT9",
        "a/COM1/track.wav",
        "name.",
        "name ",
        "a<b>.mp4",
        "a|b.mp4",
        "a\u0001b.mp4",
        "a\u007fb.mp4",
        "a" * 256 + ".mp4",
    ):
        with pytest.raises(ValueError):
            safe_relative_path(name)


def test_safe_relative_path_accepts_nested_names() -> None:
    assert safe_relative_path("MyEpisode\\angles\\cam0.mp4") == Path(
        "MyEpisode/angles/cam0.mp4"
    )


def test_stage_uploads_compares_names_casefolded(tmp_path: Path) -> None:
    items = [
        UploadItem("A.mp4", io.BytesIO(b"one")),
        UploadItem("a.mp4", io.BytesIO(b"two")),
    ]

    with pytest.raises(ValueError, match="duplicate"):
        stage_uploads(items, tmp_path / "uploads", max_files=10, max_bytes=100)

    assert list((tmp_path / "uploads").iterdir()) == []


def test_stage_uploads_enforces_file_count_before_staging(tmp_path: Path) -> None:
    items = [
        UploadItem("a.mp4", io.BytesIO(b"a")),
        UploadItem("b.mp4", io.BytesIO(b"b")),
    ]

    with pytest.raises(ValueError, match="file upload quota"):
        stage_uploads(items, tmp_path / "uploads", max_files=1, max_bytes=100)

    assert not (tmp_path / "uploads").exists()


def test_stage_uploads_enforces_byte_quota_and_cleans_up(tmp_path: Path) -> None:
    items = [UploadItem("big.bin", io.BytesIO(b"x" * 11))]

    with pytest.raises(ValueError, match="byte quota"):
        stage_uploads(items, tmp_path / "uploads", max_files=5, max_bytes=10)

    assert list((tmp_path / "uploads").iterdir()) == []


def test_stage_uploads_never_overwrites_an_existing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    (prepared / "existing.mp4").write_bytes(b"keep me")
    monkeypatch.setattr(
        "app.media.storage.tempfile.mkdtemp", lambda **_kwargs: str(prepared)
    )

    with pytest.raises(ValueError, match="duplicate"):
        stage_uploads(
            [UploadItem("existing.mp4", io.BytesIO(b"replacement"))],
            tmp_path / "uploads",
            max_files=5,
            max_bytes=100,
        )

    assert not prepared.exists()


async def test_upload_quotas_come_from_settings(
    uow, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    from app.config import settings

    monkeypatch.setattr(settings, "upload_max_files", 1)
    show = await ShowService(uow).create("Quota Upload Show")
    items = [
        UploadItem("a.mp4", io.BytesIO(b"a")),
        UploadItem("b.mp4", io.BytesIO(b"b")),
    ]

    with pytest.raises(InvalidOperationError, match="upload quota"):
        await _service(uow, tmp_path).create_from_upload(
            show.id, "", items, season_id=await _season_id(uow, show.id)
        )
