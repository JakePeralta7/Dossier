"""Show resources: validated storage, catalog lifecycle and settings.

Blobs live in the injected fake bucket; ``resources_dir`` is scratch only.
"""

from __future__ import annotations

import hashlib
import io
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from sqlalchemy.exc import IntegrityError

from app.config import Settings
from app.core.exceptions import (
    ConflictError,
    InvalidOperationError,
    NotFoundError,
    PayloadTooLargeError,
    UnsupportedMediaTypeError,
)
from app.core.ids import new_uuid7
from app.media.storage import UploadItem
from app.models.show import Show
from app.models.show_resource import ShowResource
from app.repositories.resource import ResourceRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.resources import ResourceService
from tests.factories import ShowFactory
from tests.fakes import FakeObjectStore
from tests.media_fixtures import make_audio, make_font, make_image, make_video
from tests.settings_support import apply_settings


@contextmanager
def upload(data: bytes | Path, filename: str) -> Iterator[UploadItem]:
    if isinstance(data, bytes):
        with io.BytesIO(data) as stream:
            yield UploadItem(filename=filename, stream=stream)
    else:
        with Path(data).open("rb") as stream:
            yield UploadItem(filename=filename, stream=stream)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_font_collection(path: Path) -> Path:
    """A two-face TrueType collection (first face is the one we read)."""

    from fontTools.ttLib import TTCollection, TTFont

    first = make_font(path.parent / "face0.ttf", family="First Face")
    second = make_font(path.parent / "face1.ttf", family="Second Face")
    collection = TTCollection()
    try:
        for source in (first, second):
            collection.fonts.append(TTFont(source))
        collection.save(path)
    finally:
        for font in collection.fonts:
            font.close()
    return path


def blob_files(store: FakeObjectStore) -> list[str]:
    return sorted(key for key in store.objects if ".staging" not in key)


def staging_entries(root: Path) -> list[Path]:
    staging = root / ".staging"
    return list(staging.iterdir()) if staging.exists() else []


@pytest.fixture
def resources_dir(tmp_path: Path) -> Path:
    return tmp_path / "resources"


@pytest.fixture
def fake_store() -> FakeObjectStore:
    return FakeObjectStore()


@pytest.fixture
def service(uow: UnitOfWork, resources_dir: Path, fake_store: FakeObjectStore) -> ResourceService:
    return ResourceService(uow, resources_dir=resources_dir, store=fake_store)


@pytest.fixture
async def show(uow: UnitOfWork) -> Show:
    row = await uow.repository(Show).add(ShowFactory.build())
    await uow.commit()
    # Detach so a service's rollback_if_idle (which expires session objects)
    # cannot make reading ``show.id`` later in the test trigger lazy IO.
    uow.session.expunge(row)
    return row


@pytest.fixture
def font_path(tmp_path: Path) -> Path:
    return make_font(tmp_path / "uploads" / "Headline.ttf")


# --- model, migration facts and cascade -------------------------------------


async def test_deleting_a_show_cascades_resources(
    service: ResourceService,
    show: Show,
    uow: UnitOfWork,
    session,  # type: ignore[no-untyped-def]
    font_path: Path,
) -> None:
    with upload(font_path, "cascade.ttf") as item:
        await service.create(show.id, kind="font", name="Cascade", upload=item)

    attached = await uow.repository(Show).require(show.id)
    await session.delete(attached)
    await session.flush()

    assert await uow.repo(ResourceRepository).count_for_show(show.id) == 0


# --- validated uploads per kind ---------------------------------------------


async def test_font_upload_stores_validated_metadata(
    service: ResourceService, show: Show, fake_store: FakeObjectStore, font_path: Path
) -> None:
    with upload(font_path, "Headline Bold.ttf") as item:
        row = await service.create(
            show.id,
            kind="font",
            name="Headline",
            upload=item,
            details={"attribution": "Acme Studio", "license": "OFL"},
        )

    assert row.mime == "font/ttf"
    assert row.details["family"] == "Dossier Test"
    assert row.details["subfamily"] == "Regular"
    assert row.details["version"] == "Version 1.0"
    assert row.details["attribution"] == "Acme Studio"
    assert row.details["license"] == "OFL"
    assert row.sha256 == sha256(font_path)
    assert row.size_bytes == font_path.stat().st_size
    assert row.filename == "Headline Bold.ttf"
    assert row.storage_path == f"{show.id}/font/{row.sha256}/Headline-Bold.ttf"
    assert row.storage_path in fake_store.objects


async def test_sfx_upload_probes_duration_and_sample_rate(
    service: ResourceService, show: Show, tmp_path: Path
) -> None:
    wav = make_audio(tmp_path / "uploads" / "boop.wav")

    with upload(wav, "boop.wav") as item:
        row = await service.create(show.id, kind="sfx", name="Boop", upload=item)

    assert row.mime == "audio/wav"
    assert row.details["duration_s"] == pytest.approx(1.0, abs=0.1)
    assert row.details["sample_rate"] == 44100
    assert row.details["channels"] == 1


async def test_brand_image_upload_probes_dimensions(
    service: ResourceService, show: Show, tmp_path: Path
) -> None:
    png = make_image(tmp_path / "uploads" / "logo.png")

    with upload(png, "logo.png") as item:
        row = await service.create(show.id, kind="brand", name="Logo", upload=item)

    assert row.mime == "image/png"
    assert row.details["width"] == 160
    assert row.details["height"] == 120


async def test_end_card_video_upload_probes_stream(
    service: ResourceService, show: Show, tmp_path: Path
) -> None:
    mp4 = make_video(tmp_path / "uploads" / "end.mp4")

    with upload(mp4, "end.mp4") as item:
        row = await service.create(show.id, kind="end_card", name="Outro", upload=item)

    assert row.mime == "video/mp4"
    assert row.details["width"] == 160
    assert row.details["height"] == 120
    assert row.details["duration_s"] > 0


# --- hostile names -----------------------------------------------------------


@pytest.mark.parametrize(
    "hostile",
    [
        "../../etc/passwd.ttf",
        r"C:\Windows\evil.ttf",
        "/tmp/evil.ttf",
        r"..\..\evil.ttf",
        "CON.ttf",
        "evil\x01.ttf",
    ],
)
async def test_hostile_filenames_stay_inside_resources(
    service: ResourceService,
    show: Show,
    fake_store: FakeObjectStore,
    font_path: Path,
    hostile: str,
) -> None:
    with upload(font_path, hostile) as item:
        row = await service.create(show.id, kind="font", name=f"Hostile {hostile!r}", upload=item)

    # The hostile name never escapes the content-addressed bucket key.
    assert ".." not in Path(row.storage_path).parts
    assert row.storage_path in fake_store.objects
    assert "/" not in row.filename and "\\" not in row.filename
    assert row.filename not in {"", ".", ".."}
    assert len(Path(row.storage_path).parts) == 4


async def test_unicode_filename_stays_readable_and_contained(
    service: ResourceService, show: Show, fake_store: FakeObjectStore, font_path: Path
) -> None:
    with upload(font_path, "שלום עולם.ttf") as item:
        row = await service.create(show.id, kind="font", name="עברית", upload=item)

    assert row.filename == "שלום עולם.ttf"
    assert row.storage_path.endswith("שלום-עולם.ttf")
    assert row.storage_path in fake_store.objects


@pytest.mark.parametrize(
    "stored",
    [
        "../../outside/evil.ttf",
        r"C:\Windows\evil.ttf",
        "/etc/passwd",
    ],
)
async def test_resolve_file_rejects_an_escaping_storage_path(
    service: ResourceService,
    show: Show,
    uow: UnitOfWork,
    font_path: Path,
    stored: str,
) -> None:
    with upload(font_path, "a.ttf") as item:
        row = await service.create(show.id, kind="font", name="Mine", upload=item)
    row.storage_path = stored
    await uow.commit()

    with pytest.raises(InvalidOperationError):
        await service.resolve_file(show.id, row.id)


async def test_ttc_upload_reads_the_first_face(
    service: ResourceService, show: Show, tmp_path: Path
) -> None:
    ttc = make_font_collection(tmp_path / "uploads" / "faces.ttc")

    with upload(ttc, "faces.ttc") as item:
        row = await service.create(show.id, kind="font", name="Faces", upload=item)

    assert row.mime == "font/collection"
    assert row.details["family"] == "First Face"


# --- rejected content --------------------------------------------------------


async def test_svg_is_rejected(
    service: ResourceService,
    show: Show,
    uow: UnitOfWork,
    resources_dir: Path,
    tmp_path: Path,
) -> None:
    png = make_image(tmp_path / "uploads" / "logo.png")

    with upload(png, "logo.svg") as item, pytest.raises(UnsupportedMediaTypeError):
        await service.create(show.id, kind="brand", name="Logo", upload=item)

    assert await uow.repo(ResourceRepository).count_for_show(show.id) == 0
    assert staging_entries(resources_dir) == []


async def test_wrong_extension_for_kind_is_415(
    service: ResourceService,
    show: Show,
    uow: UnitOfWork,
    resources_dir: Path,
    font_path: Path,
) -> None:
    with upload(font_path, "notes.txt") as item, pytest.raises(UnsupportedMediaTypeError):
        await service.create(show.id, kind="font", name="Notes", upload=item)

    assert await uow.repo(ResourceRepository).count_for_show(show.id) == 0
    assert staging_entries(resources_dir) == []


@pytest.mark.parametrize(
    ("kind", "filename"),
    [
        ("sfx", "boop.mp3"),
        ("end_card", "end.mp4"),
        ("brand", "logo.png"),
    ],
)
async def test_probe_mismatch_is_415(
    service: ResourceService,
    show: Show,
    uow: UnitOfWork,
    resources_dir: Path,
    tmp_path: Path,
    kind: str,
    filename: str,
) -> None:
    if kind == "sfx":
        path = make_image(tmp_path / "uploads" / "really.png")
    elif kind == "end_card":
        path = make_audio(tmp_path / "uploads" / "really.wav")
    else:
        path = _write(tmp_path / "uploads" / "really.png", b"not a png")

    with upload(path, filename) as item, pytest.raises(UnsupportedMediaTypeError):
        await service.create(show.id, kind=kind, name="Mismatch", upload=item)

    assert await uow.repo(ResourceRepository).count_for_show(show.id) == 0
    assert staging_entries(resources_dir) == []


def _write(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


async def test_invalid_font_is_415_and_leaves_nothing(
    service: ResourceService,
    show: Show,
    uow: UnitOfWork,
    resources_dir: Path,
) -> None:
    with (
        upload(b"this is not a font", "broken.ttf") as item,
        pytest.raises(UnsupportedMediaTypeError),
    ):
        await service.create(show.id, kind="font", name="Broken", upload=item)

    assert await uow.repo(ResourceRepository).count_for_show(show.id) == 0
    assert staging_entries(resources_dir) == []


async def test_oversized_upload_is_413_and_leaves_nothing(
    service: ResourceService,
    show: Show,
    uow: UnitOfWork,
    resources_dir: Path,
    fake_store: FakeObjectStore,
    font_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    apply_settings(monkeypatch, resources_max_bytes=font_path.stat().st_size - 1)

    with upload(font_path, "big.ttf") as item, pytest.raises(PayloadTooLargeError):
        await service.create(show.id, kind="font", name="Big", upload=item)

    assert await uow.repo(ResourceRepository).count_for_show(show.id) == 0
    assert staging_entries(resources_dir) == []
    assert blob_files(fake_store) == []


async def test_per_show_quota_is_409(
    service: ResourceService,
    show: Show,
    font_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    apply_settings(monkeypatch, resources_max_per_show=1)

    with upload(font_path, "one.ttf") as item:
        await service.create(show.id, kind="font", name="One", upload=item)
    with upload(font_path, "two.ttf") as item, pytest.raises(ConflictError):
        await service.create(show.id, kind="font", name="Two", upload=item)


# --- dedupe and lifecycle ----------------------------------------------------


async def test_partial_unique_active_name_rejects_a_duplicate(
    service: ResourceService, show: Show, uow: UnitOfWork, font_path: Path
) -> None:
    with upload(font_path, "a.ttf") as item:
        first = await service.create(show.id, kind="font", name="Theme", upload=item)
    show_id = show.id
    first_id = first.id

    duplicate = ShowResource(
        show_id=show_id,
        kind="font",
        name="Theme",
        filename="dup.ttf",
        mime="font/ttf",
        size_bytes=1,
        sha256="0" * 64,
        storage_path=f"{show_id}/font/{'0' * 64}/dup.ttf",
    )
    with pytest.raises(IntegrityError):
        async with uow.transaction():
            await uow.repo(ResourceRepository).add(duplicate)

    # The index is partial: an archived revision frees the name.
    await service.archive(show_id, first_id)
    with upload(font_path, "b.ttf") as item:
        second = await service.create(show_id, kind="font", name="Theme", upload=item)
    assert second.id != first_id


async def test_identical_bytes_share_one_blob(
    service: ResourceService, show: Show, fake_store: FakeObjectStore, font_path: Path
) -> None:
    with upload(font_path, "Headline.ttf") as item:
        first = await service.create(show.id, kind="font", name="One", upload=item)
    first_sha = first.sha256
    first_path = first.storage_path
    with upload(font_path, "Copy Of Headline.ttf") as item:
        second = await service.create(show.id, kind="font", name="Two", upload=item)

    assert first_sha == second.sha256
    assert first_path == second.storage_path
    assert len(blob_files(fake_store)) == 1


async def test_replace_archives_old_and_both_still_resolve(
    service: ResourceService,
    show: Show,
    uow: UnitOfWork,
    fake_store: FakeObjectStore,
    tmp_path: Path,
) -> None:
    old_font = make_font(tmp_path / "uploads" / "old.ttf", family="Old Family")
    new_font = make_font(tmp_path / "uploads" / "new.ttf", family="New Family")

    with upload(old_font, "Theme.ttf") as item:
        old = await service.create(
            show.id,
            kind="font",
            name="Theme",
            upload=item,
            details={"attribution": "Keep me"},
        )
    old_id = old.id
    with upload(new_font, "Theme.ttf") as item:
        new = await service.replace(show.id, old_id, item)

    assert new.id != old_id
    assert new.name == "Theme"
    assert new.archived_at is None
    assert new.details["family"] == "New Family"
    assert new.details["attribution"] == "Keep me"

    archived = await uow.repo(ResourceRepository).require_in_show(show.id, old_id)
    assert archived.archived_at is not None

    old_file = await service.resolve_file(show.id, old_id)
    new_file = await service.resolve_file(show.id, new.id)
    assert old_file.archived is True
    assert new_file.archived is False
    assert old_file.key in fake_store.objects
    assert new_file.key in fake_store.objects
    assert old_file.sha256 != new_file.sha256


async def test_update_rename_collision_is_409(
    service: ResourceService, show: Show, font_path: Path
) -> None:
    with upload(font_path, "a.ttf") as item:
        await service.create(show.id, kind="font", name="One", upload=item)
    with upload(font_path, "b.ttf") as item:
        two = await service.create(show.id, kind="font", name="Two", upload=item)

    # CITEXT: the collision is case-insensitive.
    with pytest.raises(ConflictError):
        await service.update(show.id, two.id, name="one")

    renamed = await service.update(show.id, two.id, name="Three")
    assert renamed.name == "Three"


async def test_archive_restore_and_restore_collision(
    service: ResourceService, show: Show, font_path: Path
) -> None:
    with upload(font_path, "a.ttf") as item:
        first = await service.create(show.id, kind="font", name="Theme", upload=item)
    first_id = first.id

    archived = await service.archive(show.id, first_id)
    assert archived.archived_at is not None
    # Archiving twice is a no-op, not an error.
    await service.archive(show.id, first_id)

    with upload(font_path, "b.ttf") as item:
        second = await service.create(show.id, kind="font", name="Theme", upload=item)
    second_id = second.id

    with pytest.raises(ConflictError):
        await service.restore(show.id, first_id)

    await service.archive(show.id, second_id)
    restored = await service.restore(show.id, first_id)
    assert restored.archived_at is None


async def test_list_filters_archived_and_kind(
    service: ResourceService, show: Show, font_path: Path, tmp_path: Path
) -> None:
    with upload(font_path, "a.ttf") as item:
        font = await service.create(show.id, kind="font", name="F1", upload=item)
    font_id = font.id
    png = make_image(tmp_path / "uploads" / "logo.png")
    with upload(png, "logo.png") as item:
        await service.create(show.id, kind="brand", name="B1", upload=item)
    await service.archive(show.id, font_id)

    active = await service.list(show.id)
    assert active.total == 1
    assert [row.kind for row in active.items] == ["brand"]

    everything = await service.list(show.id, include_archived=True)
    assert everything.total == 2

    fonts = await service.list(show.id, kind="font", include_archived=True)
    assert fonts.total == 1
    assert fonts.items[0].id == font_id

    with pytest.raises(InvalidOperationError):
        await service.list(show.id, kind="nope")
    with pytest.raises(NotFoundError):
        await service.list(new_uuid7())


async def test_cross_show_ids_are_404(
    service: ResourceService, show: Show, uow: UnitOfWork, font_path: Path
) -> None:
    other = await uow.repository(Show).add(ShowFactory.build(name=f"Other {new_uuid7().hex}"))
    other_id = other.id
    await uow.commit()
    with upload(font_path, "a.ttf") as item:
        row = await service.create(show.id, kind="font", name="Mine", upload=item)

    with pytest.raises(NotFoundError):
        await service.resolve_file(other_id, row.id)
    with pytest.raises(NotFoundError):
        await service.update(other_id, row.id, name="Stolen")
    with pytest.raises(NotFoundError):
        await service.archive(other_id, row.id)
    with pytest.raises(NotFoundError):
        await service.restore(other_id, row.id)
    with upload(font_path, "b.ttf") as item, pytest.raises(NotFoundError):
        await service.replace(other_id, row.id, item)


async def test_duplicate_name_on_create_is_409(
    service: ResourceService, show: Show, font_path: Path
) -> None:
    with upload(font_path, "a.ttf") as item:
        await service.create(show.id, kind="font", name="Theme", upload=item)
    with upload(font_path, "b.ttf") as item, pytest.raises(ConflictError):
        await service.create(show.id, kind="font", name="theme", upload=item)


# --- details -----------------------------------------------------------------


@pytest.mark.parametrize(
    "details",
    [
        ["not", "an", "object"],
        {"path": r"C:\secret\font.ttf"},
        {"tags": [{"voiceprint": "abc"}]},
        {"family": "Spoofed"},
        {"note": "/data/resources/secret.ttf"},
        {"score": float("nan")},
        {"blob": object()},
    ],
)
async def test_invalid_details_are_rejected(
    service: ResourceService,
    show: Show,
    font_path: Path,
    details: object,
) -> None:
    with upload(font_path, "a.ttf") as item, pytest.raises(InvalidOperationError):
        await service.create(
            show.id,
            kind="font",
            name="Theme",
            upload=item,
            details=details,  # type: ignore[arg-type]
        )


# --- failure atomicity -------------------------------------------------------


async def test_failed_insert_leaves_no_row_and_keeps_the_orphan_blob(
    service: ResourceService,
    show: Show,
    uow: UnitOfWork,
    resources_dir: Path,
    fake_store: FakeObjectStore,
    font_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def boom(self, entity):  # type: ignore[no-untyped-def]
        raise RuntimeError("insert failed")

    monkeypatch.setattr(ResourceRepository, "add", boom)

    with upload(font_path, "a.ttf") as item, pytest.raises(RuntimeError):
        await service.create(show.id, kind="font", name="Theme", upload=item)

    assert await uow.repo(ResourceRepository).count_for_show(show.id) == 0
    # The promoted blob is deliberately left for the future gc_resources
    # sweep: a concurrent request may have deduped onto it before this insert
    # failed, so deleting it here could destroy a live row's file.
    assert blob_files(fake_store)
    assert staging_entries(resources_dir) == []


async def test_failed_insert_keeps_a_blob_another_row_references(
    service: ResourceService,
    show: Show,
    fake_store: FakeObjectStore,
    font_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with upload(font_path, "a.ttf") as item:
        first = await service.create(show.id, kind="font", name="One", upload=item)
    first_id = first.id
    show_id = show.id

    async def boom(self, entity):  # type: ignore[no-untyped-def]
        raise RuntimeError("insert failed")

    monkeypatch.setattr(ResourceRepository, "add", boom)
    with upload(font_path, "b.ttf") as item, pytest.raises(RuntimeError):
        await service.create(show.id, kind="font", name="Two", upload=item)

    # The deduped blob is untouched: another row still resolves it.
    resolved = await service.resolve_file(show_id, first_id)
    assert resolved.key in fake_store.objects


async def test_staging_runs_without_a_pinned_database_transaction(
    service: ResourceService,
    show: Show,
    uow: UnitOfWork,
    font_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services import resources as resources_module

    seen: list[bool] = []
    original = resources_module.stage_resource

    async def recording(*args, **kwargs):  # type: ignore[no-untyped-def]
        seen.append(uow.session.in_transaction())
        return await original(*args, **kwargs)

    monkeypatch.setattr(resources_module, "stage_resource", recording)
    with upload(font_path, "a.ttf") as item:
        await service.create(show.id, kind="font", name="Theme", upload=item)

    # The pre-check read transaction was released before the file work, so no
    # pooled connection is held while a large upload is staged.
    assert seen == [False]


async def test_thumbnail_runs_without_a_pinned_database_transaction(
    service: ResourceService,
    show: Show,
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services import resources as resources_module

    png = make_image(tmp_path / "uploads" / "logo.png")
    with upload(png, "logo.png") as item:
        row = await service.create(show.id, kind="brand", name="Logo", upload=item)
    show_id, resource_id, expected_sha = show.id, row.id, row.sha256

    seen: list[bool] = []
    original = resources_module.write_store_resource_thumbnail

    async def recording(*args, **kwargs):  # type: ignore[no-untyped-def]
        seen.append(uow.session.in_transaction())
        return await original(*args, **kwargs)

    monkeypatch.setattr(resources_module, "write_store_resource_thumbnail", recording)
    thumb = await service.thumbnail(show_id, resource_id)

    # resolve_file's read transaction is released before decoding runs, so the
    # connection is not pinned for the duration of the preview.
    assert seen == [False]
    assert thumb.path is None
    assert thumb.key is not None and thumb.key.endswith(".jpg")
    assert thumb.sha256 == expected_sha


# --- settings ----------------------------------------------------------------


def test_resource_settings_env_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DOSSIER_RESOURCES_DIR", "D:/resources")
    monkeypatch.setenv("DOSSIER_RESOURCES_MAX_BYTES", "1024")
    monkeypatch.setenv("DOSSIER_RESOURCES_MAX_PER_SHOW", "5")
    monkeypatch.setenv("DOSSIER_RESOURCES_GC_GRACE_DAYS", "0")
    overridden = Settings(_env_file=None)
    # Every resource setting is persisted/UI-owned now; environment variables
    # are legacy import inputs only and never live configuration.
    assert overridden.resources_dir == Path("/data/resources")
    assert overridden.resources_max_bytes == 536_870_912
    assert overridden.resources_max_per_show == 200
    assert overridden.resources_gc_grace_days == 7
    explicit = Settings(
        _env_file=None,
        resources_dir="D:/resources",
        resources_max_bytes=1024,
        resources_max_per_show=5,
        resources_gc_grace_days=0,
    )
    assert explicit.resources_dir == Path("D:/resources")
    assert explicit.resources_max_bytes == 1024
    assert explicit.resources_max_per_show == 5
    assert explicit.resources_gc_grace_days == 0
