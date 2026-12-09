"""Show resources: validated storage, catalog lifecycle and settings."""

from __future__ import annotations

import hashlib
import io
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from sqlalchemy.exc import IntegrityError

from app.config import Settings, settings
from app.core.exceptions import (
    ConflictError,
    InvalidOperationError,
    NotFoundError,
    PayloadTooLargeError,
    UnsupportedMediaTypeError,
)
from app.core.ids import new_uuid7
from app.media.resources import resolve_resource_path
from app.media.storage import UploadItem
from app.models.show import Show
from app.models.show_resource import ShowResource
from app.repositories.resource import ResourceRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.resources import ResourceService
from tests.factories import ShowFactory
from tests.media_fixtures import make_audio, make_image, make_video


def make_font(
    path: Path, *, family: str = "Dossier Test", style: str = "Regular"
) -> Path:
    """A tiny real TrueType font with a family/style/version name table."""

    builder = FontBuilder(1000, isTTF=True)
    builder.setupGlyphOrder([".notdef", "A"])
    builder.setupCharacterMap({65: "A"})
    glyphs = {}
    for name in (".notdef", "A"):
        pen = TTGlyphPen(None)
        if name == "A":
            pen.moveTo((0, 0))
            pen.lineTo((0, 700))
            pen.lineTo((500, 700))
            pen.lineTo((500, 0))
            pen.closePath()
        glyphs[name] = pen.glyph()
    builder.setupGlyf(glyphs)
    builder.setupHorizontalMetrics({".notdef": (500, 0), "A": (500, 0)})
    builder.setupHorizontalHeader(ascent=800, descent=-200)
    builder.setupNameTable({"familyName": family, "styleName": style})
    builder.font["name"].setName("Version 1.0", 5, 3, 1, 0x409)
    builder.setupOS2()
    builder.setupPost()
    path.parent.mkdir(parents=True, exist_ok=True)
    builder.save(path)
    return path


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


def blob_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and ".staging" not in path.relative_to(root).parts
    )


def staging_entries(root: Path) -> list[Path]:
    staging = root / ".staging"
    return list(staging.iterdir()) if staging.exists() else []


@pytest.fixture
def resources_dir(tmp_path: Path) -> Path:
    return tmp_path / "resources"


@pytest.fixture
def service(uow: UnitOfWork, resources_dir: Path) -> ResourceService:
    return ResourceService(uow, resources_dir=resources_dir)


@pytest.fixture
async def show(uow: UnitOfWork) -> Show:
    return await uow.repository(Show).add(ShowFactory.build())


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

    await session.delete(show)
    await session.flush()

    assert await uow.repo(ResourceRepository).count_for_show(show.id) == 0


# --- validated uploads per kind ---------------------------------------------


async def test_font_upload_stores_validated_metadata(
    service: ResourceService, show: Show, resources_dir: Path, font_path: Path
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
    assert resolve_resource_path(resources_dir, row.storage_path).is_file()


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
    resources_dir: Path,
    font_path: Path,
    hostile: str,
) -> None:
    with upload(font_path, hostile) as item:
        row = await service.create(
            show.id, kind="font", name=f"Hostile {hostile!r}", upload=item
        )

    stored = resolve_resource_path(resources_dir, row.storage_path)
    assert stored.is_relative_to(resources_dir.resolve())
    assert stored.is_file()
    assert "/" not in row.filename and "\\" not in row.filename
    assert row.filename not in {"", ".", ".."}
    assert len(Path(row.storage_path).parts) == 4


async def test_unicode_filename_stays_readable_and_contained(
    service: ResourceService, show: Show, resources_dir: Path, font_path: Path
) -> None:
    with upload(font_path, "שלום עולם.ttf") as item:
        row = await service.create(show.id, kind="font", name="עברית", upload=item)

    assert row.filename == "שלום עולם.ttf"
    assert row.storage_path.endswith("שלום-עולם.ttf")
    assert resolve_resource_path(resources_dir, row.storage_path).is_file()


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
    font_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "resources_max_bytes", font_path.stat().st_size - 1)

    with upload(font_path, "big.ttf") as item, pytest.raises(PayloadTooLargeError):
        await service.create(show.id, kind="font", name="Big", upload=item)

    assert await uow.repo(ResourceRepository).count_for_show(show.id) == 0
    assert staging_entries(resources_dir) == []
    assert blob_files(resources_dir) == []


async def test_per_show_quota_is_409(
    service: ResourceService,
    show: Show,
    font_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "resources_max_per_show", 1)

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
    service: ResourceService, show: Show, resources_dir: Path, font_path: Path
) -> None:
    with upload(font_path, "Headline.ttf") as item:
        first = await service.create(show.id, kind="font", name="One", upload=item)
    with upload(font_path, "Copy Of Headline.ttf") as item:
        second = await service.create(show.id, kind="font", name="Two", upload=item)

    assert first.sha256 == second.sha256
    assert first.storage_path == second.storage_path
    assert len(blob_files(resources_dir)) == 1


async def test_replace_archives_old_and_both_still_resolve(
    service: ResourceService,
    show: Show,
    uow: UnitOfWork,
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
    with upload(new_font, "Theme.ttf") as item:
        new = await service.replace(show.id, old.id, item)

    assert new.id != old.id
    assert new.name == old.name
    assert new.archived_at is None
    assert new.details["family"] == "New Family"
    assert new.details["attribution"] == "Keep me"

    archived = await uow.repo(ResourceRepository).require_in_show(show.id, old.id)
    assert archived.archived_at is not None

    old_file = await service.resolve_file(show.id, old.id)
    new_file = await service.resolve_file(show.id, new.id)
    assert old_file.archived is True
    assert new_file.archived is False
    assert old_file.path.is_file()
    assert new_file.path.is_file()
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

    archived = await service.archive(show.id, first.id)
    assert archived.archived_at is not None
    # Archiving twice is a no-op, not an error.
    await service.archive(show.id, first.id)

    with upload(font_path, "b.ttf") as item:
        second = await service.create(show.id, kind="font", name="Theme", upload=item)

    with pytest.raises(ConflictError):
        await service.restore(show.id, first.id)

    await service.archive(show.id, second.id)
    restored = await service.restore(show.id, first.id)
    assert restored.archived_at is None


async def test_list_filters_archived_and_kind(
    service: ResourceService, show: Show, font_path: Path, tmp_path: Path
) -> None:
    with upload(font_path, "a.ttf") as item:
        font = await service.create(show.id, kind="font", name="F1", upload=item)
    png = make_image(tmp_path / "uploads" / "logo.png")
    with upload(png, "logo.png") as item:
        await service.create(show.id, kind="brand", name="B1", upload=item)
    await service.archive(show.id, font.id)

    active = await service.list(show.id)
    assert active.total == 1
    assert [row.kind for row in active.items] == ["brand"]

    everything = await service.list(show.id, include_archived=True)
    assert everything.total == 2

    fonts = await service.list(show.id, kind="font", include_archived=True)
    assert fonts.total == 1
    assert fonts.items[0].id == font.id

    with pytest.raises(InvalidOperationError):
        await service.list(show.id, kind="nope")
    with pytest.raises(NotFoundError):
        await service.list(new_uuid7())


async def test_cross_show_ids_are_404(
    service: ResourceService, show: Show, uow: UnitOfWork, font_path: Path
) -> None:
    other = await uow.repository(Show).add(
        ShowFactory.build(name=f"Other {new_uuid7().hex}")
    )
    with upload(font_path, "a.ttf") as item:
        row = await service.create(show.id, kind="font", name="Mine", upload=item)

    with pytest.raises(NotFoundError):
        await service.resolve_file(other.id, row.id)
    with pytest.raises(NotFoundError):
        await service.update(other.id, row.id, name="Stolen")
    with pytest.raises(NotFoundError):
        await service.archive(other.id, row.id)
    with pytest.raises(NotFoundError):
        await service.restore(other.id, row.id)
    with upload(font_path, "b.ttf") as item, pytest.raises(NotFoundError):
        await service.replace(other.id, row.id, item)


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


async def test_failed_insert_removes_the_unreferenced_blob(
    service: ResourceService,
    show: Show,
    uow: UnitOfWork,
    resources_dir: Path,
    font_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def boom(self, entity):  # type: ignore[no-untyped-def]
        raise RuntimeError("insert failed")

    monkeypatch.setattr(ResourceRepository, "add", boom)

    with upload(font_path, "a.ttf") as item, pytest.raises(RuntimeError):
        await service.create(show.id, kind="font", name="Theme", upload=item)

    assert await uow.repo(ResourceRepository).count_for_show(show.id) == 0
    assert blob_files(resources_dir) == []
    assert staging_entries(resources_dir) == []


async def test_failed_insert_keeps_a_blob_another_row_references(
    service: ResourceService,
    show: Show,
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

    resolved = await service.resolve_file(show_id, first_id)
    assert resolved.path.is_file()


# --- settings ----------------------------------------------------------------


def test_resource_settings_defaults_and_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    defaults = Settings(_env_file=None)
    assert defaults.resources_dir == Path("/data/resources")
    assert defaults.resources_max_bytes == 536_870_912
    assert defaults.resources_max_per_show == 200
    assert defaults.resources_gc_grace_days == 7

    # resources_dir is its own data root: models_dir never rebases it.
    assert (
        Settings(_env_file=None, models_dir=Path("/tmp/models")).resources_dir
        == Path("/data/resources")
    )

    monkeypatch.setenv("DOSSIER_RESOURCES_DIR", "D:/resources")
    monkeypatch.setenv("DOSSIER_RESOURCES_MAX_BYTES", "1024")
    monkeypatch.setenv("DOSSIER_RESOURCES_MAX_PER_SHOW", "5")
    monkeypatch.setenv("DOSSIER_RESOURCES_GC_GRACE_DAYS", "0")
    overridden = Settings(_env_file=None)
    assert overridden.resources_dir == Path("D:/resources")
    assert overridden.resources_max_bytes == 1024
    assert overridden.resources_max_per_show == 5
    assert overridden.resources_gc_grace_days == 0
