"""Export GC: retention units, temp cleanup, safety and idempotency.

Real exports and workspace files under ``tmp_path``; the sweep is the
production service pointed at those roots.
"""

from __future__ import annotations

import dataclasses
import os
import time
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.models.episode import Episode
from app.models.show import Show
from app.repositories.unit_of_work import UnitOfWork
from app.services.gc import ExportGcResult, ExportGcService
from app.services.paths import edit_dir
from tests.factories import EpisodeFactory, ShowFactory

DAY = 24 * 60 * 60
OLD = 40 * DAY  # past the 30-day retention


def age(path: Path, seconds: float = OLD) -> None:
    stamp = time.time() - seconds
    os.utime(path, (stamp, stamp))


def make_export(
    root: Path,
    *,
    age_seconds: float | None = None,
    name: str = "episode-one-3.mp4",
    sidecar: bool = True,
    episode_id: object | None = None,
    revision: int = 3,
) -> tuple[Path, Path | None]:
    directory = root / str(episode_id or uuid4()) / str(revision)
    directory.mkdir(parents=True, exist_ok=True)
    media = directory / name
    media.write_bytes(b"media-bytes")
    side = directory / f"{name}.json"
    if sidecar:
        side.write_text("{}", encoding="utf-8")
    if age_seconds is not None:
        age(media, age_seconds)
        if sidecar:
            age(side, age_seconds)
    return media, side if sidecar else None


@pytest.fixture
def exports_dir(tmp_path: Path) -> Path:
    return tmp_path / "exports"


@pytest.fixture
def datasets_dir(tmp_path: Path) -> Path:
    return tmp_path / "datasets"


@pytest.fixture
def workspace(datasets_dir: Path) -> Path:
    root = datasets_dir / "shows/test-show/episode-one"
    edit_dir(root).mkdir(parents=True)
    return root


@pytest.fixture
async def show(uow: UnitOfWork) -> Show:
    row = await uow.repository(Show).add(ShowFactory.build())
    await uow.commit()
    uow.session.expunge(row)
    return row


@pytest.fixture
async def episode(
    uow: UnitOfWork, show: Show, workspace: Path, datasets_dir: Path
) -> Episode:
    row = await uow.repository(Episode).add(
        EpisodeFactory.build(
            show_id=show.id,
            workspace=workspace.relative_to(datasets_dir).as_posix(),
        )
    )
    await uow.commit()
    uow.session.expunge(row)
    return row


@pytest.fixture
def service(
    uow: UnitOfWork, exports_dir: Path, datasets_dir: Path
) -> ExportGcService:
    return ExportGcService(
        uow,
        exports_dir=exports_dir,
        datasets_dir=datasets_dir,
        retention_days=30,
    )


# --- retention --------------------------------------------------------------


async def test_old_export_unit_is_deleted_with_its_sidecar(
    service: ExportGcService, exports_dir: Path
) -> None:
    media, sidecar = make_export(exports_dir, age_seconds=OLD)
    assert sidecar is not None
    size = media.stat().st_size + sidecar.stat().st_size

    result = await service.sweep()

    assert not media.exists()
    assert not sidecar.exists()
    assert result.seen == 1
    assert result.deleted == 2
    assert result.bytes_freed == size


async def test_fresh_export_is_kept(
    service: ExportGcService, exports_dir: Path
) -> None:
    media, sidecar = make_export(exports_dir)

    result = await service.sweep()

    assert media.is_file()
    assert sidecar is not None and sidecar.is_file()
    assert result.seen == 1
    assert result.deleted == 0


async def test_zero_retention_keeps_every_export(
    uow: UnitOfWork, exports_dir: Path, datasets_dir: Path
) -> None:
    media, sidecar = make_export(exports_dir, age_seconds=OLD)
    service = ExportGcService(
        uow,
        exports_dir=exports_dir,
        datasets_dir=datasets_dir,
        retention_days=0,
    )

    result = await service.sweep()

    assert media.is_file()
    assert sidecar is not None and sidecar.is_file()
    assert result.seen == 1
    assert result.deleted == 0


async def test_media_without_its_sidecar_is_kept(
    service: ExportGcService, exports_dir: Path
) -> None:
    media, _ = make_export(exports_dir, age_seconds=OLD, sidecar=False)

    result = await service.sweep()

    assert media.is_file()
    assert result.seen == 0
    assert result.deleted == 0


# --- what is never touched --------------------------------------------------


async def test_revision_proxy_and_canonical_files_are_untouched(
    service: ExportGcService, episode: Episode, workspace: Path
) -> None:
    edit = edit_dir(workspace)
    revision = edit / "revisions" / "000001.fcproj"
    revision.parent.mkdir(parents=True, exist_ok=True)
    revision.write_text("{}", encoding="utf-8")
    proxy = edit / "proxies" / f"{uuid4()}.mp4"
    proxy.parent.mkdir(parents=True, exist_ok=True)
    proxy.write_bytes(b"proxy")
    proxy_sidecar = proxy.with_suffix(".json")
    proxy_sidecar.write_text("{}", encoding="utf-8")
    # A media+sidecar pair outside exports_dir is not a retention unit.
    deliverable = edit / "revisions" / "old-deliverable.mp4"
    deliverable.write_bytes(b"deliverable")
    deliverable_sidecar = deliverable.with_name(f"{deliverable.name}.json")
    deliverable_sidecar.write_text("{}", encoding="utf-8")
    for path in (revision, proxy, proxy_sidecar, deliverable, deliverable_sidecar):
        age(path)

    result = await service.sweep()

    assert revision.is_file()
    assert proxy.is_file()
    assert proxy_sidecar.is_file()
    assert deliverable.is_file()
    assert deliverable_sidecar.is_file()
    assert result.deleted == 0


async def test_stale_temporaries_are_swept_and_fresh_kept(
    service: ExportGcService, exports_dir: Path, workspace: Path, episode: Episode
) -> None:
    edit = edit_dir(workspace)
    revisions = edit / "revisions"
    proxies = edit / "proxies"
    staging = edit / ".staging"
    for directory in (revisions, proxies, staging / "leftover"):
        directory.mkdir(parents=True, exist_ok=True)

    stale_revision = revisions / f".000001.fcproj.tmp-{'a' * 32}"
    fresh_revision = revisions / f".000002.fcproj.tmp-{'b' * 32}"
    # The app's own proxy temporary is visible: <source_id>.tmp-<hex>.mp4.
    stale_proxy = proxies / f"{uuid4()}.tmp-{'c' * 32}.mp4"
    fresh_proxy = proxies / f"{uuid4()}.tmp-{'d' * 32}.mp4"
    stale_staging = staging / "leftover" / "project.fcproj"
    stale_export = exports_dir / f".tmp-{'e' * 32}"
    fresh_export = exports_dir / f".tmp-{'f' * 32}"
    for path in (stale_revision, fresh_revision, stale_proxy, fresh_proxy,
                 stale_staging, stale_export, fresh_export):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"temp")
    for path in (stale_revision, stale_proxy, stale_staging, stale_export):
        age(path, 2 * DAY)
    age(staging / "leftover", 2 * DAY)

    result = await service.sweep()

    assert not stale_revision.exists()
    assert not stale_proxy.exists()
    assert not stale_staging.exists()
    assert not stale_export.exists()
    assert fresh_revision.is_file()
    assert fresh_proxy.is_file()
    assert fresh_export.is_file()
    assert result.deleted == 4


async def test_visible_marker_under_exports_is_kept(
    service: ExportGcService, exports_dir: Path
) -> None:
    """Exports are user-named: a visible ``.tmp-<hex>`` name is not swept."""

    directory = exports_dir / str(uuid4()) / "3"
    directory.mkdir(parents=True)
    visible = directory / f"episode-one.tmp-{'a' * 32}.mp4"
    visible.write_bytes(b"not a temp")
    age(visible, 2 * DAY)
    hidden = directory / f".tmp-{'b' * 32}"
    hidden.write_bytes(b"temp")
    age(hidden, 2 * DAY)

    result = await service.sweep()

    assert visible.is_file()
    assert not hidden.exists()
    assert result.deleted == 1


async def test_unresolved_workspace_is_reported_but_exports_still_swept(
    uow: UnitOfWork,
    exports_dir: Path,
    datasets_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    show = await uow.repository(Show).add(ShowFactory.build())
    await uow.repository(Episode).add(
        EpisodeFactory.build(show_id=show.id, workspace="")
    )
    await uow.commit()
    media, sidecar = make_export(exports_dir, age_seconds=OLD)
    service = ExportGcService(
        uow,
        exports_dir=exports_dir,
        datasets_dir=datasets_dir,
        retention_days=30,
    )

    warnings: list[str] = []
    monkeypatch.setattr(
        "app.services.gc.logger.warning",
        lambda message, *args: warnings.append(message % args),
    )

    result = await service.sweep()

    assert not media.exists()
    assert sidecar is not None and not sidecar.exists()
    assert result.deleted == 2
    assert any("workspace" in message for message in warnings)


def test_remove_unit_restores_the_media_when_the_sidecar_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.services.gc import _remove_unit

    media = tmp_path / "clip.mp4"
    media.write_bytes(b"media-bytes")
    sidecar = tmp_path / "clip.mp4.json"
    sidecar.write_text("{}", encoding="utf-8")
    original = Path.rename

    def failing(self: Path, target: Path) -> Path:
        if self == sidecar and ".tmp-" in target.name:
            raise OSError("the sidecar is locked")
        return original(self, target)

    monkeypatch.setattr(Path, "rename", failing)

    assert _remove_unit(media, sidecar) is None
    assert media.read_bytes() == b"media-bytes"
    assert sidecar.is_file()
    assert not [path for path in tmp_path.iterdir() if ".tmp-" in path.name]


# --- directories, idempotency and shape -------------------------------------


async def test_empty_directories_are_pruned_after_deletion(
    service: ExportGcService, exports_dir: Path
) -> None:
    media, _ = make_export(exports_dir, age_seconds=OLD)
    revision_dir = media.parent
    episode_dir = revision_dir.parent

    result = await service.sweep()

    assert not revision_dir.exists()
    assert not episode_dir.exists()
    assert exports_dir.is_dir()  # the root itself is kept
    assert result.dirs_pruned >= 2


async def test_second_run_deletes_nothing(
    service: ExportGcService, exports_dir: Path
) -> None:
    make_export(exports_dir, age_seconds=OLD)

    first = await service.sweep()
    second = await service.sweep()

    assert first.deleted == 2
    assert second.deleted == 0
    assert second.bytes_freed == 0


def test_result_fields_are_counts_only() -> None:
    # ``warnings`` (Phase 3) carries only path-free skip notices; the
    # counts() job payload stays the four counters.
    names = [field.name for field in dataclasses.fields(ExportGcResult)]

    assert names == ["seen", "deleted", "bytes_freed", "dirs_pruned", "warnings"]
    assert ExportGcResult(seen=2, deleted=2).counts() == {
        "seen": 2,
        "deleted": 2,
        "bytes_freed": 0,
        "dirs_pruned": 0,
    }


def test_exports_retention_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    assert Settings(_env_file=None).exports_retention_days == 30
    with pytest.raises(ValidationError):
        Settings(_env_file=None, exports_retention_days=-1)

    monkeypatch.setenv("DOSSIER_EXPORTS_RETENTION_DAYS", "0")
    assert Settings(_env_file=None).exports_retention_days == 0
