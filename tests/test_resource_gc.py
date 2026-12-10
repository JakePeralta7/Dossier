"""Resource GC: reference set, grace window, safety and idempotency.

Every test uses real Postgres rows and real files under ``tmp_path``; the
sweep is the production service, pointed at those roots.
"""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.media.bundle import SPEC_NAME
from app.models.episode import Episode
from app.models.show import Show
from app.models.show_resource import ShowResource
from app.models.source import Source
from app.repositories.unit_of_work import UnitOfWork
from app.services.gc import STAGING_DIR, ResourceGcResult, ResourceGcService
from app.services.paths import edit_dir, manifest_file
from tests.factories import EpisodeFactory, ShowFactory, SourceFactory

DAY = 24 * 60 * 60
OLD = 30 * DAY  # well past the 7-day grace window


def age(path: Path, seconds: float = OLD) -> None:
    stamp = time.time() - seconds
    os.utime(path, (stamp, stamp))


def write_blob(
    root: Path, show_id: object, sha: str, *, name: str = "asset.ttf"
) -> Path:
    path = root / str(show_id) / "font" / sha / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"blob" * 4)
    return path


async def add_row(
    uow: UnitOfWork,
    show: Show,
    *,
    sha: str,
    storage_path: str,
    archived: bool = False,
    name: str | None = None,
) -> ShowResource:
    row = ShowResource(
        show_id=show.id,
        kind="font",
        name=name or f"Resource {sha[:8]}",
        filename="asset.ttf",
        mime="font/ttf",
        size_bytes=16,
        sha256=sha,
        storage_path=storage_path,
        details={},
        archived_at=datetime.now(UTC) if archived else None,
    )
    row = await uow.repository(ShowResource).add(row)
    await uow.commit()
    return row


@pytest.fixture
def resources_dir(tmp_path: Path) -> Path:
    return tmp_path / "resources"


@pytest.fixture
def datasets_dir(tmp_path: Path) -> Path:
    return tmp_path / "datasets"


@pytest.fixture
async def show(uow: UnitOfWork) -> Show:
    row = await uow.repository(Show).add(ShowFactory.build())
    await uow.commit()
    uow.session.expunge(row)
    return row


@pytest.fixture
async def episode(
    uow: UnitOfWork, show: Show, datasets_dir: Path
) -> Episode:
    workspace = "shows/test-show/episode-one"
    manifest_file(datasets_dir / workspace, 1).parent.mkdir(parents=True)
    row = await uow.repository(Episode).add(
        EpisodeFactory.build(show_id=show.id, workspace=workspace)
    )
    await uow.commit()
    uow.session.expunge(row)
    return row


@pytest.fixture
def service(
    uow: UnitOfWork, resources_dir: Path, datasets_dir: Path
) -> ResourceGcService:
    return ResourceGcService(
        uow,
        resources_dir=resources_dir,
        datasets_dir=datasets_dir,
        grace_days=7,
    )


# --- reference set ----------------------------------------------------------


async def test_active_and_archived_rows_keep_their_blobs(
    service: ResourceGcService,
    uow: UnitOfWork,
    show: Show,
    resources_dir: Path,
) -> None:
    active_sha = "a" * 64
    archived_sha = "b" * 64
    active = write_blob(resources_dir, show.id, active_sha)
    archived = write_blob(resources_dir, show.id, archived_sha)
    await add_row(
        uow,
        show,
        sha=active_sha,
        storage_path=f"{show.id}/font/{active_sha}/asset.ttf",
    )
    await add_row(
        uow,
        show,
        sha=archived_sha,
        storage_path=f"{show.id}/font/{archived_sha}/asset.ttf",
        archived=True,
        name="Archived",
    )
    age(active)
    age(archived)

    result = await service.sweep()

    assert active.is_file()
    assert archived.is_file()
    assert result.referenced == 2
    assert result.deleted == 0


async def test_manifest_only_reference_keeps_every_show_copy(
    service: ResourceGcService,
    uow: UnitOfWork,
    show: Show,
    episode: Episode,
    resources_dir: Path,
    datasets_dir: Path,
) -> None:
    """A manifest has no show, so its sha keeps the blob under every show."""

    sha = "c" * 64
    own = write_blob(resources_dir, show.id, sha)
    other = write_blob(resources_dir, uuid4(), sha, name="same-bytes.ttf")
    manifest = manifest_file(datasets_dir / episode.workspace, 1)
    manifest.write_text(
        json.dumps(
            {
                "episode_id": str(episode.id),
                "resources": [
                    {"id": str(uuid4()), "kind": "font", "name": "Headline",
                     "sha256": sha}
                ],
            }
        ),
        encoding="utf-8",
    )
    age(own)
    age(other)

    result = await service.sweep()

    assert own.is_file()
    assert other.is_file()
    assert result.referenced == 2
    assert result.deleted == 0


async def test_storage_path_reference_keeps_the_blob(
    service: ResourceGcService,
    uow: UnitOfWork,
    show: Show,
    resources_dir: Path,
) -> None:
    """The exact stored path counts even when the row's sha differs from it."""

    directory_sha = "6" * 64
    row_sha = "7" * 64
    path = write_blob(resources_dir, show.id, directory_sha)
    await add_row(
        uow,
        show,
        sha=row_sha,
        storage_path=f"{show.id}/font/{directory_sha}/asset.ttf",
    )
    age(path)

    result = await service.sweep()

    assert path.is_file()
    assert result.referenced == 1
    assert result.deleted == 0


async def test_legacy_workspace_manifest_is_found_from_sources(
    service: ResourceGcService,
    uow: UnitOfWork,
    show: Show,
    resources_dir: Path,
    datasets_dir: Path,
) -> None:
    """A row without ``workspace`` resolves its bundle like the rest of the app."""

    workspace = datasets_dir / "shows/legacy-show/legacy-episode"
    (workspace / "angles").mkdir(parents=True)
    (workspace / SPEC_NAME).write_text("", encoding="utf-8")
    episode = await uow.repository(Episode).add(
        EpisodeFactory.build(show_id=show.id, workspace="")
    )
    await uow.repository(Source).add(
        SourceFactory.build(
            episode_id=episode.id,
            path="shows/legacy-show/legacy-episode/angles/a.mp4",
            root="",
        )
    )
    await uow.commit()

    sha = "8" * 64
    path = write_blob(resources_dir, show.id, sha)
    manifest = manifest_file(workspace, 1)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        json.dumps({"resources": [{"sha256": sha}]}), encoding="utf-8"
    )
    age(path)

    result = await service.sweep()

    assert path.is_file()
    assert result.deleted == 0
    assert not result.warnings


async def test_missing_workspace_aborts_deletion(
    service: ResourceGcService,
    uow: UnitOfWork,
    show: Show,
    resources_dir: Path,
) -> None:
    await uow.repository(Episode).add(
        EpisodeFactory.build(show_id=show.id, workspace="shows/gone/episode")
    )
    await uow.commit()
    path = write_blob(resources_dir, uuid4(), "9" * 64)
    age(path)

    result = await service.sweep()

    assert path.is_file()
    assert result.deleted == 0
    assert result.warnings


async def test_symlinked_manifests_directory_aborts_deletion(
    service: ResourceGcService,
    uow: UnitOfWork,
    show: Show,
    episode: Episode,
    resources_dir: Path,
    datasets_dir: Path,
    tmp_path: Path,
) -> None:
    manifests = edit_dir(datasets_dir / episode.workspace) / "manifests"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    if manifests.exists():
        manifests.rmdir()
    make_directory_link(elsewhere, manifests)
    path = write_blob(resources_dir, show.id, "a" * 64)
    age(path)

    result = await service.sweep()

    assert path.is_file()
    assert result.deleted == 0
    assert any("manifest" in warning for warning in result.warnings)


async def test_stale_temp_inside_a_referenced_sha_dir_is_swept(
    service: ResourceGcService,
    uow: UnitOfWork,
    show: Show,
    resources_dir: Path,
) -> None:
    sha = "b" * 64
    blob = write_blob(resources_dir, show.id, sha)
    temporary = blob.parent / f".partial.tmp-{'c' * 32}"
    temporary.write_bytes(b"junk")
    await add_row(
        uow, show, sha=sha, storage_path=f"{show.id}/font/{sha}/asset.ttf"
    )
    age(temporary)

    result = await service.sweep()

    assert blob.is_file()
    assert not temporary.exists()
    assert result.deleted == 1


async def test_visible_blob_name_with_a_temp_marker_is_not_a_temp(
    service: ResourceGcService,
    show: Show,
    episode: Episode,
    resources_dir: Path,
    datasets_dir: Path,
) -> None:
    """Only hidden names are temporaries; a user blob may contain ``.tmp-<hex>``."""

    sha = "d" * 64
    path = write_blob(
        resources_dir, show.id, sha, name=f"clip.tmp-{'e' * 32}.ttf"
    )
    manifest = manifest_file(datasets_dir / episode.workspace, 1)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        json.dumps({"resources": [{"sha256": sha}]}), encoding="utf-8"
    )
    age(path)

    result = await service.sweep()

    assert path.is_file()
    assert result.deleted == 0


async def test_unreferenced_old_blob_deleted_and_recent_kept(
    service: ResourceGcService, resources_dir: Path
) -> None:
    old = write_blob(resources_dir, uuid4(), "d" * 64)
    recent = write_blob(resources_dir, uuid4(), "e" * 64)
    age(old)
    size = old.stat().st_size

    result = await service.sweep()

    assert not old.exists()
    assert recent.is_file()
    assert result.deleted == 1
    assert result.bytes_freed == size


# --- safety -----------------------------------------------------------------


def make_directory_link(target: Path, link: Path) -> None:
    """Create a directory symlink, or a Windows junction, or skip."""

    try:
        link.symlink_to(target, target_is_directory=True)
        return
    except OSError:
        pass
    if os.name == "nt":
        completed = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(target)],
            capture_output=True,
        )
        if completed.returncode == 0:
            return
    pytest.skip("directory links are not available")


async def test_links_are_never_followed_or_deleted(
    service: ResourceGcService, resources_dir: Path, tmp_path: Path
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    precious = outside / "precious.bin"
    precious.write_bytes(b"keep me")
    age(precious)
    resources_dir.mkdir(parents=True)
    link = resources_dir / "outside-link"
    make_directory_link(outside, link)

    result = await service.sweep()

    assert precious.is_file()
    assert link.exists()
    assert result.deleted == 0


async def test_escaping_storage_path_is_never_followed(
    service: ResourceGcService,
    uow: UnitOfWork,
    show: Show,
    resources_dir: Path,
    tmp_path: Path,
) -> None:
    resources_dir.mkdir(parents=True)
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"keep me")
    await add_row(
        uow, show, sha="0" * 64, storage_path="../../outside.bin", name="Escapes"
    )

    result = await service.sweep()

    assert outside.is_file()
    assert any("escapes" in warning for warning in result.warnings)
    assert str(tmp_path) not in repr(result)


async def test_empty_directories_are_pruned(
    service: ResourceGcService, show: Show, resources_dir: Path
) -> None:
    empty = resources_dir / str(show.id) / "font" / ("1" * 64)
    empty.mkdir(parents=True)

    result = await service.sweep()

    assert not empty.exists()
    assert not empty.parent.exists()
    assert result.dirs_pruned >= 2


async def test_unreadable_manifest_never_deletes(
    service: ResourceGcService,
    episode: Episode,
    resources_dir: Path,
    datasets_dir: Path,
) -> None:
    old = write_blob(resources_dir, uuid4(), "2" * 64)
    age(old)
    manifest_file(datasets_dir / episode.workspace, 1).write_text(
        "{not json", encoding="utf-8"
    )

    result = await service.sweep()

    assert old.is_file()
    assert result.deleted == 0
    assert result.warnings
    assert str(datasets_dir) not in repr(result)


@pytest.mark.parametrize(
    "malformed",
    [
        {"name": "no sha256 field"},
        {"sha256": 42},
        {"sha256": ""},
        "not-a-record",
    ],
)
async def test_malformed_manifest_record_blocks_all_deletions(
    service: ResourceGcService,
    episode: Episode,
    resources_dir: Path,
    datasets_dir: Path,
    malformed: object,
) -> None:
    """One bad record makes the manifest's references unknown: delete nothing."""

    old = write_blob(resources_dir, uuid4(), "f" * 64)
    age(old)
    manifest_file(datasets_dir / episode.workspace, 1).write_text(
        json.dumps(
            {
                "resources": [
                    {"id": str(uuid4()), "kind": "font", "name": "Fine", "sha256": "e" * 64},
                    malformed,
                ]
            }
        ),
        encoding="utf-8",
    )

    result = await service.sweep()

    assert old.is_file()
    assert result.deleted == 0
    assert any("manifest" in warning for warning in result.warnings)
    assert str(datasets_dir) not in repr(result)


async def test_preview_removed_only_when_its_sha_is_unreferenced(
    service: ResourceGcService,
    uow: UnitOfWork,
    show: Show,
    resources_dir: Path,
) -> None:
    kept_sha = "3" * 64
    gone_sha = "4" * 64
    thumbs = resources_dir / ".thumbs"
    thumbs.mkdir(parents=True)
    kept = thumbs / f"{kept_sha}.jpg"
    gone = thumbs / f"{gone_sha}.jpg"
    kept.write_bytes(b"img")
    gone.write_bytes(b"img")
    await add_row(
        uow,
        show,
        sha=kept_sha,
        storage_path=f"{show.id}/font/{kept_sha}/asset.ttf",
    )
    age(kept)
    age(gone)

    result = await service.sweep()

    assert kept.is_file()
    assert not gone.exists()
    assert result.deleted == 1


async def test_stale_staging_is_swept_and_fresh_kept(
    service: ResourceGcService, resources_dir: Path
) -> None:
    staging = resources_dir / STAGING_DIR
    old_dir = staging / "old-upload"
    old_dir.mkdir(parents=True)
    (old_dir / "upload.ttf").write_bytes(b"x" * 8)
    fresh_dir = staging / "fresh-upload"
    fresh_dir.mkdir()
    (fresh_dir / "upload.ttf").write_bytes(b"y")
    age(old_dir / "upload.ttf")
    age(old_dir)

    result = await service.sweep()

    assert not old_dir.exists()
    assert fresh_dir.is_dir()
    assert result.deleted == 1
    assert result.bytes_freed == 8


# --- idempotency and result shape -------------------------------------------


async def test_second_run_deletes_nothing(
    service: ResourceGcService, resources_dir: Path
) -> None:
    old = write_blob(resources_dir, uuid4(), "5" * 64)
    age(old)

    first = await service.sweep()
    second = await service.sweep()

    assert first.deleted == 1
    assert second.deleted == 0
    assert second.bytes_freed == 0


def test_resources_grace_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    assert Settings(_env_file=None).resources_gc_grace_days == 7
    with pytest.raises(ValidationError):
        Settings(_env_file=None, resources_gc_grace_days=-1)

    monkeypatch.setenv("DOSSIER_RESOURCES_GC_GRACE_DAYS", "0")
    assert Settings(_env_file=None).resources_gc_grace_days == 0


def test_result_fields_are_counts_only() -> None:
    names = [field.name for field in dataclasses.fields(ResourceGcResult)]

    assert names == [
        "seen",
        "referenced",
        "deleted",
        "bytes_freed",
        "dirs_pruned",
        "warnings",
    ]
    assert ResourceGcResult(deleted=2).counts() == {
        "seen": 0,
        "referenced": 0,
        "deleted": 2,
        "bytes_freed": 0,
        "dirs_pruned": 0,
    }
