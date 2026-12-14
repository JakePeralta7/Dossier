"""Ingest: hashing, storage layout, dedupe, failure and re-ingest."""

from __future__ import annotations

import asyncio
import hashlib
import io
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.core.exceptions import (
    InvalidMediaError,
    InvalidOperationError,
    StorageError,
)
from app.media.bundle import discover
from app.media.storage import (
    UploadItem,
    safe_relative_path,
    sha256_file,
    stage_uploads,
    stage_uploads_with_digests,
)
from app.models.episode import Episode
from app.models.label import Label
from app.models.show import Show
from app.repositories.episode import EpisodeRepository, SourceRepository
from app.repositories.label import LabelRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.episodes import EpisodeService
from app.services.ingest import IngestService
from app.services.jobs import JobService
from app.services.seasons import SeasonService
from app.services.shows import ShowService
from tests.fakes import CountingStore, FakeObjectStore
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
    episode, _dup = await service.create_from_upload(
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
    # Staging is cleaned up: the uploads dir holds nothing after ingest.
    assert list((tmp_path / "uploads").iterdir()) == []


async def test_duplicate_program_hash_is_a_noop(uow, tmp_path) -> None:  # type: ignore[no-untyped-def]
    datasets = tmp_path / "datasets"
    source = make_bundle(datasets / "incoming" / "bundle", spec=True)
    show = await ShowService(uow).create("Dedupe Show")
    service = _service(uow, tmp_path)

    first, first_dup = await service.create_from_upload(
        show.id, "Episode 12", _upload_items(source), season_id=await _season_id(uow, show.id)
    )
    second, second_dup = await service.create_from_upload(
        show.id,
        "A different title",
        _upload_items(source),
        season_id=await _season_id(uow, show.id),
    )

    assert not first_dup
    assert second_dup
    assert second.id == first.id
    assert await uow.repo(EpisodeRepository).count_for_show(show.id) == 1
    assert len(await uow.repo(SourceRepository).list_for_episode(first.id)) == 4


class _BarrierStore(FakeObjectStore):
    """Syncs the two racing ingests at their first PUT (past dedupe)."""

    def __init__(self, state: dict[str, Any]) -> None:
        super().__init__()
        self._state = state

    async def put_stream(self, key: str, stream: Any, *, size_hint: int | None = None) -> Any:
        state = self._state
        if not state["synced"]:
            state["arrivals"] += 1
            if state["arrivals"] >= 2:
                state["synced"] = True
                state["event"].set()
            await asyncio.wait_for(state["event"].wait(), timeout=60)
        return await super().put_stream(key, stream, size_hint=size_hint)


async def test_concurrent_duplicate_upload_exactly_one_wins(engine: Any, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    factory = async_sessionmaker(engine, expire_on_commit=False)
    state: dict[str, Any] = {"arrivals": 0, "synced": False, "event": asyncio.Event()}
    datasets = tmp_path / "datasets"
    sources = [
        make_bundle(datasets / f"incoming{i}" / "bundle", spec=True) for i in range(2)
    ]
    async with factory() as session:
        show = Show(name=f"Race Show {uuid4().hex[:8]}")
        session.add(show)
        await session.flush()
        show_id = show.id
        season, _count = await SeasonService(UnitOfWork(session)).create(
            show_id, "Season 1"
        )
        season_id = season.id
        await session.commit()

    async def _ingest(index: int) -> tuple[Any, bool]:
        async with factory() as session:
            service = IngestService(
                UnitOfWork(session),
                datasets_dir=tmp_path / f"datasets{index}",
                upload_dir=tmp_path / f"uploads{index}",
                store=_BarrierStore(state),
            )
            return await service.create_from_upload(
                show_id, "Episode 12", _upload_items(sources[index]), season_id=season_id
            )

    try:
        results = await asyncio.gather(_ingest(0), _ingest(1))
        assert sorted(dup for _ep, dup in results) == [False, True]
        assert results[0][0].id == results[1][0].id
        async with factory() as session:
            count = await UnitOfWork(session).repo(EpisodeRepository).count_for_show(show_id)
        assert count >= 1  # winner ready; loser pending row is marked failed
    finally:
        async with factory() as session:
            stored = await session.get(Show, show_id)
            if stored is not None:
                await session.delete(stored)
                await session.commit()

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
    recovered, _dup = await service.create_from_upload(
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
    # The program hash via the public discover/hash seams (a concurrent
    # ingest of the same file would compute exactly this).
    bundle = discover(source)
    assert bundle.hash_source is not None
    source_hash = sha256_file(bundle.hash_source.path)
    original_put = service.fake_store.put_stream  # type: ignore[attr-defined]
    inserted: list[bool] = []

    async def racing_put(key, stream, *, size_hint=None):  # type: ignore[no-untyped-def]
        # Another ingest commits the same program hash after the pre-check:
        # it lands during the first object PUT, before the persist flush.
        if not inserted:
            inserted.append(True)
            await uow.repository(Episode).add(
                Episode(
                    show_id=show.id,
                    title="Winner",
                    status="ready",
                    source_hash=source_hash,
                )
            )
        return await original_put(key, stream, size_hint=size_hint)

    monkeypatch.setattr(service.fake_store, "put_stream", racing_put)  # type: ignore[attr-defined]

    async with uow.transaction():
        await ShowService(uow).create("Marker Show")
        episode, _dup = await service.create_from_upload(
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
    episode, _dup = await service.create_from_upload(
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

    episode, _dup = await service.create_from_upload(
        show.id, "Episode 12", _upload_items(source), season_id=await _season_id(uow, show.id)
    )
    before = {item.id: item.path for item in episode.sources}
    await EpisodeService(uow).update(episode.id, status="failed")

    retried = await service.ingest(episode.id)

    assert retried.status == "ready"
    after = {item.path for item in retried.sources}
    assert after == set(before.values())
    assert len(retried.sources) == 4


async def test_rebuild_sources_reingests_a_ready_episode(uow, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """A ready episode can re-derive its sources when nothing depends on them."""

    datasets = tmp_path / "datasets"
    source = make_bundle(datasets / "incoming" / "bundle", spec=True)
    show = await ShowService(uow).create("Rebuild Show")
    service = _service(uow, tmp_path)

    episode, _dup = await service.create_from_upload(
        show.id, "Episode 13", _upload_items(source), season_id=await _season_id(uow, show.id)
    )
    assert episode.status == "ready"

    rebuilt = await service.ingest(episode.id, rebuild=True)

    assert rebuilt.status == "ready"
    assert len(rebuilt.sources) == 4


async def test_rebuild_sources_refuses_while_a_job_is_active(uow, tmp_path) -> None:  # type: ignore[no-untyped-def]
    datasets = tmp_path / "datasets"
    source = make_bundle(datasets / "incoming" / "bundle", spec=True)
    show = await ShowService(uow).create("Busy Show")
    service = _service(uow, tmp_path)
    episode, _dup = await service.create_from_upload(
        show.id, "Episode 14", _upload_items(source), season_id=await _season_id(uow, show.id)
    )

    jobs = JobService(uow)
    async with uow.transaction():
        await jobs.create("detect_faces", episode_id=episode.id)

    with pytest.raises(InvalidOperationError, match="queued or running jobs"):
        await service.ingest(episode.id, rebuild=True)


async def test_rebuild_sources_preserves_angles_and_operator_labels(uow, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """Angles keep their ids (face tracks/matches/labels survive) and stream rows are re-derived."""

    datasets = tmp_path / "datasets"
    source = make_bundle(datasets / "incoming" / "bundle", spec=True)
    show = await ShowService(uow).create("Labelled Show")
    service = _service(uow, tmp_path)
    episode, _dup = await service.create_from_upload(
        show.id, "Episode 15", _upload_items(source), season_id=await _season_id(uow, show.id)
    )
    angles_before = {
        row.id for row in episode.sources if row.kind == "angle"
    }

    async with uow.transaction():
        await uow.repo(LabelRepository).add(
            Label(
                episode_id=episode.id,
                kind="turn",
                start_s=0.0,
                end_s=1.0,
                value={"cluster": "mic:illor"},
            )
        )

    rebuilt = await service.ingest(episode.id, rebuild=True)

    assert rebuilt.status == "ready"
    angles_after = {row.id for row in rebuilt.sources if row.kind == "angle"}
    assert angles_after == angles_before
    labels = await uow.repo(LabelRepository).list_for_episode(episode.id)
    assert len(labels) == 1


async def test_rebuild_manifest_put_failure_leaves_episode_unchanged(uow, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """A failed ``episode.toml`` PUT on rebuild changes nothing DB-visible.

    The manifest is written before the DB transaction (as on the create
    path), so when that PUT fails the pre-existing sources, episode status
    and manifest bytes must all be exactly as they were.
    """

    datasets = tmp_path / "datasets"
    source = make_bundle(datasets / "incoming" / "bundle", spec=True)
    show = await ShowService(uow).create("Manifest Failure Show")
    store = CountingStore()
    service = IngestService(
        uow,
        datasets_dir=datasets,
        upload_dir=tmp_path / "uploads",
        store=store,
    )

    episode, _dup = await service.create_from_upload(
        show.id, "Episode 16", _upload_items(source), season_id=await _season_id(uow, show.id)
    )
    assert episode.status == "ready"
    sources_before = {
        (row.id, row.kind, row.key, row.path, row.stream_index, row.sha256)
        for row in episode.sources
    }
    toml_key = f"datasets/{episode.workspace}/episode.toml"
    manifest_before = store.objects[toml_key]
    local_mirror_before = (datasets / episode.workspace / "episode.toml").read_bytes()

    # The rebuild's only PUT is the episode.toml PUT; fail it.
    store.put_count = 0
    store.fail_put_at = 1
    with pytest.raises(StorageError):
        await service.ingest(episode.id, rebuild=True)
    assert store.put_count == 1

    after = await uow.repo(EpisodeRepository).with_sources(episode.id)
    assert after is not None
    assert after.status == "ready"
    assert {
        (row.id, row.kind, row.key, row.path, row.stream_index, row.sha256)
        for row in after.sources
    } == sources_before
    assert after.source_hash == episode.source_hash
    assert after.duration_s == episode.duration_s
    assert after.workspace == episode.workspace
    assert store.objects[toml_key] == manifest_before
    assert (datasets / episode.workspace / "episode.toml").read_bytes() == local_mirror_before


async def test_rebuild_mirror_write_failure_marks_failed(
    uow,  # type: ignore[no-untyped-def]
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A local-mirror failure after a successful bucket PUT marks failed.

    The bucket ``episode.toml`` has already been PUT when the mirror write
    fails, so silently restoring the prior ``ready`` status would hide the
    divergence between the bucket manifest and the unchanged DB rows. The
    episode must instead end ``failed`` (loudly), with the old source rows
    untouched because the DB transaction was never opened.
    """

    datasets = tmp_path / "datasets"
    source = make_bundle(datasets / "incoming" / "bundle", spec=True)
    show = await ShowService(uow).create("Mirror Failure Show")
    store = CountingStore()
    service = IngestService(
        uow,
        datasets_dir=datasets,
        upload_dir=tmp_path / "uploads",
        store=store,
    )

    episode, _dup = await service.create_from_upload(
        show.id, "Episode 17", _upload_items(source), season_id=await _season_id(uow, show.id)
    )
    assert episode.status == "ready"
    sources_before = {
        (row.id, row.kind, row.key, row.path, row.stream_index, row.sha256)
        for row in episode.sources
    }
    toml_key = f"datasets/{episode.workspace}/episode.toml"
    local_mirror_before = (datasets / episode.workspace / "episode.toml").read_bytes()

    def boom(_path: Path, _content: bytes) -> None:
        raise OSError("mirror write failed")

    monkeypatch.setattr("app.services.ingest._write_bytes_file", boom)
    # The rebuild's only PUT is the episode.toml PUT; let it succeed, then
    # fail the local-mirror write that follows it.
    store.put_count = 0
    store.fail_put_at = None
    with pytest.raises(InvalidMediaError, match="mirror write failed"):
        await service.ingest(episode.id, rebuild=True)
    assert store.put_count == 1

    after = await uow.repo(EpisodeRepository).with_sources(episode.id)
    assert after is not None
    assert after.status == "failed"
    assert {
        (row.id, row.kind, row.key, row.path, row.stream_index, row.sha256)
        for row in after.sources
    } == sources_before
    assert after.source_hash == episode.source_hash
    assert after.duration_s == episode.duration_s
    assert after.workspace == episode.workspace
    assert toml_key in store.objects
    assert (datasets / episode.workspace / "episode.toml").read_bytes() == local_mirror_before


async def test_reingest_missing_bucket_object_is_invalid_operation(uow, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """Missing-object on the in-place path maps at the ingest boundary."""

    datasets = tmp_path / "datasets"
    source = make_bundle(datasets / "incoming" / "bundle", spec=True)
    show = await ShowService(uow).create("Missing Object Show")
    service = _service(uow, tmp_path)

    episode, _dup = await service.create_from_upload(
        show.id, "Episode 12", _upload_items(source), season_id=await _season_id(uow, show.id)
    )
    await EpisodeService(uow).update(episode.id, status="failed")
    fake_store = service.fake_store  # type: ignore[attr-defined]
    fake_store.objects.clear()  # masters + episode.toml gone from the bucket

    with pytest.raises(InvalidOperationError) as caught:
        await service.ingest(episode.id)

    assert type(caught.value) is InvalidOperationError


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("", None),
        ("../evil.mp4", None),
        ("C:\\evil.mp4", None),
        ("a:b.mp4", None),
        ("CON.mp4", None),
        ("aux.wav", None),
        ("LPT9", None),
        ("a/COM1/track.wav", None),
        ("name.", None),
        ("name ", None),
        ("a<b>.mp4", None),
        ("a|b.mp4", None),
        ("a\u0001b.mp4", None),
        ("a\u007fb.mp4", None),
        ("a" * 256 + ".mp4", None),
        ("MyEpisode\\angles\\cam0.mp4", Path("MyEpisode/angles/cam0.mp4")),
        ("angles/cam0.mp4", Path("angles/cam0.mp4")),
    ],
)
def test_safe_relative_path_accept_reject_table(
    name: str, expected: Path | None
) -> None:
    if expected is None:
        with pytest.raises(ValueError):
            safe_relative_path(name)
    else:
        assert safe_relative_path(name) == expected


@pytest.mark.parametrize(
    ("items", "max_files", "max_bytes", "uploads_must_not_exist"),
    [
        pytest.param(
            [
                UploadItem("A.mp4", io.BytesIO(b"one")),
                UploadItem("a.mp4", io.BytesIO(b"two")),
            ],
            10,
            100,
            False,
            id="duplicate-names-casefolded",
        ),
        pytest.param(
            [
                UploadItem("a.mp4", io.BytesIO(b"a")),
                UploadItem("b.mp4", io.BytesIO(b"b")),
            ],
            1,
            100,
            True,
            id="file-count-quota-before-staging",
        ),
        pytest.param(
            [UploadItem("big.bin", io.BytesIO(b"x" * 11))],
            5,
            10,
            False,
            id="byte-quota",
        ),
        # A file cannot also be a directory: the second write must fail
        # (ValueError on POSIX, an OSError from the filesystem on Windows)
        # and the whole staging tree is cleaned up, never overwritten.
        pytest.param(
            [
                UploadItem("a/b.mp4", io.BytesIO(b"one")),
                UploadItem("a", io.BytesIO(b"two")),
            ],
            5,
            100,
            False,
            id="never-overwrites-existing-path",
        ),
    ],
)
def test_stage_uploads_rejection_table(
    items: list[UploadItem],
    max_files: int,
    max_bytes: int,
    uploads_must_not_exist: bool,
    tmp_path: Path,
) -> None:
    uploads = tmp_path / "uploads"

    with pytest.raises((ValueError, OSError)):
        stage_uploads(items, uploads, max_files=max_files, max_bytes=max_bytes)

    if uploads_must_not_exist:
        assert not uploads.exists()
    else:
        assert list(uploads.iterdir()) == []


def test_stage_uploads_with_digests_hashes_during_copy(tmp_path: Path) -> None:
    """Digests come from the staging copy pass itself, one per staged file."""

    items = [
        UploadItem("bundle/angles/a.bin", io.BytesIO(b"alpha")),
        UploadItem("bundle/audio/b.bin", io.BytesIO(b"beta" * 100)),
    ]

    temp_root, bundle_root, digests = stage_uploads_with_digests(
        items, tmp_path / "uploads", max_files=10, max_bytes=10_000
    )

    assert digests == {
        "bundle/angles/a.bin": hashlib.sha256(b"alpha").hexdigest(),
        "bundle/audio/b.bin": hashlib.sha256(b"beta" * 100).hexdigest(),
    }
    assert (bundle_root / "angles" / "a.bin").read_bytes() == b"alpha"
    assert (temp_root / "bundle" / "audio" / "b.bin").is_file()


async def test_upload_quotas_come_from_settings(
    uow, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    """The service passes the settings quotas into staging and maps the
    staging ValueError onto InvalidOperationError (the table above only
    proves an explicit max_files argument is enforced)."""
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
