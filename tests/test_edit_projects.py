"""Edit project revisions: immutable bytes, head CAS, reads and pagination.

Revision bytes live in the injected fake bucket under ``datasets/<workspace>/``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.config import settings
from app.core.exceptions import (
    ConflictError,
    InvalidOperationError,
    NotFoundError,
    PayloadTooLargeError,
)
from app.core.ids import new_uuid7
from app.models.edit_project import EditProject, EditProjectRevision
from app.models.episode import Episode
from app.models.show import Show
from app.repositories.edit_project import (
    EditProjectRepository,
    EditProjectRevisionRepository,
)
from app.repositories.unit_of_work import UnitOfWork
from app.services.edit_projects import EditProjectService, ProjectSource
from app.services.paths import (
    edit_dir,
    job_dir,
    manifest_file,
    proxy_file,
    qc_dir,
    revision_file,
)
from tests.factories import EpisodeFactory, ShowFactory
from tests.fakes import FakeObjectStore

WORKSPACE = "episodes/ep-one"


def project_bytes(**overrides: object) -> bytes:
    payload: dict[str, object] = {
        "format": "filmcraft",
        "schema_version": 19,
        "items": {},
    }
    payload.update(overrides)
    return json.dumps(payload).encode("utf-8")


def workspace(datasets_dir: Path) -> Path:
    return datasets_dir / WORKSPACE


def object_bytes(store: FakeObjectStore, relative: str) -> bytes:
    return store.objects[f"datasets/{WORKSPACE}/{relative}"]


def object_key(relative: str) -> str:
    return f"datasets/{WORKSPACE}/{relative}"


async def store(
    service: EditProjectService,
    episode_id: UUID,
    *,
    content: bytes | None = None,
    source: ProjectSource = "worker",
    base_revision: int | None = None,
    schema_version: int = 19,
    expected_head: int | None = None,
    manifest: Mapping[str, Any] | None = None,
) -> EditProjectRevision:
    return await service.store(
        episode_id,
        content=project_bytes() if content is None else content,
        source=source,
        base_revision=base_revision,
        schema_version=schema_version,
        expected_head=expected_head,
        manifest=manifest,
    )


# --------------------------------------------------------------- fixtures


@pytest.fixture
def datasets_dir(tmp_path: Path) -> Path:
    return tmp_path / "datasets"


@pytest.fixture
def fake_store() -> FakeObjectStore:
    return FakeObjectStore()


@pytest.fixture
def service(
    uow: UnitOfWork, datasets_dir: Path, fake_store: FakeObjectStore
) -> EditProjectService:
    return EditProjectService(uow, datasets_dir=datasets_dir, store=fake_store)


@pytest.fixture
async def episode(uow: UnitOfWork) -> Episode:
    show = await uow.repository(Show).add(ShowFactory.build())
    row = await uow.repository(Episode).add(
        EpisodeFactory.build(show_id=show.id, workspace=WORKSPACE)
    )
    await uow.commit()
    # Detach: a service rollback expires attached instances.
    uow.session.expunge(show)
    uow.session.expunge(row)
    return row


@pytest.fixture
async def committed_episode(engine: AsyncEngine) -> AsyncIterator[UUID]:
    """An episode committed on its own connection so two tasks can see it."""

    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as session:
        show = Show(name=f"Concurrent {uuid4().hex[:8]}")
        session.add(show)
        await session.flush()
        episode = Episode(show_id=show.id, title="race", workspace=WORKSPACE)
        session.add(episode)
        await session.commit()
        show_id = show.id
        episode_id = episode.id
    try:
        yield episode_id
    finally:
        async with factory() as session:
            stored = await session.get(Show, show_id)
            if stored is not None:
                await session.delete(stored)
                await session.commit()


# --------------------------------------------------------------- layout


def test_edit_layout_helpers(tmp_path: Path) -> None:
    root = tmp_path
    assert edit_dir(root) == root / "analysis" / "edit"
    assert revision_file(root, 7) == root / "analysis/edit/revisions/000007.fcproj"
    assert manifest_file(root, 7) == root / "analysis/edit/manifests/000007.json"
    assert job_dir(root, "job-1") == root / "analysis/edit/jobs/job-1"
    assert qc_dir(root, 7) == root / "analysis/edit/qc/000007"
    assert (
        proxy_file(root, "src-1", ".mp4")
        == root / "analysis/edit/proxies/src-1.mp4"
    )
    assert proxy_file(root, "src-1", "json") == root / "analysis/edit/proxies/src-1.json"


def test_proxy_file_rejects_a_traversal_suffix(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        proxy_file(tmp_path, "src-1", "/../evil.mp4")


# --------------------------------------------------------------- store


async def test_first_store_creates_the_project_and_revision_one(
    service: EditProjectService, episode: Episode, fake_store: FakeObjectStore
) -> None:
    content = project_bytes(marker="first")
    manifest = {
        "episode_id": str(episode.id),
        "command_hash": "abc123",
        "filmcraft_version": "0.21.1",
    }

    row = await store(
        service, episode.id, content=content, manifest=manifest
    )

    assert row.revision == 1
    assert row.source == "worker"
    assert row.base_revision is None
    assert row.schema_version == 19
    assert row.sha256 == hashlib.sha256(content).hexdigest()
    assert row.size_bytes == len(content)
    assert row.path == "analysis/edit/revisions/000001.fcproj"
    assert row.created_at is not None

    assert object_bytes(fake_store, "analysis/edit/revisions/000001.fcproj") == content
    stored_manifest = json.loads(
        object_bytes(fake_store, "analysis/edit/manifests/000001.json")
    )
    assert stored_manifest == manifest


async def test_second_store_creates_revision_two(
    service: EditProjectService, episode: Episode, fake_store: FakeObjectStore
) -> None:
    first = await store(service, episode.id)
    second_content = project_bytes(marker="web save")
    second = await store(
        service,
        episode.id,
        content=second_content,
        source="web",
        base_revision=1,
        expected_head=1,
    )

    assert second.revision == 2
    assert second.source == "web"
    assert second.base_revision == 1
    assert second.path == "analysis/edit/revisions/000002.fcproj"
    assert second.sha256 == hashlib.sha256(second_content).hexdigest()
    assert object_bytes(fake_store, "analysis/edit/revisions/000002.fcproj") == (
        second_content
    )
    assert first.id != second.id


async def test_head_reports_the_current_revision(
    service: EditProjectService, episode: Episode
) -> None:
    assert await service.head(episode.id) is None

    first = await store(service, episode.id)
    head = await service.head(episode.id)
    assert head is not None
    assert head.head_revision == 1
    assert head.revision is not None
    assert head.revision.id == first.id

    second = await store(service, episode.id, expected_head=1)
    head = await service.head(episode.id)
    assert head is not None
    assert head.head_revision == 2
    assert head.revision is not None
    assert head.revision.id == second.id


async def test_stale_expected_head_conflicts_without_writing(
    service: EditProjectService, episode: Episode, fake_store: FakeObjectStore
) -> None:
    await store(service, episode.id)
    await store(service, episode.id, source="web", base_revision=1, expected_head=1)

    with pytest.raises(ConflictError):
        await store(
            service, episode.id, source="web", base_revision=1, expected_head=1
        )
    # A save that omits its base after a build is stale too.
    with pytest.raises(ConflictError):
        await store(service, episode.id, source="web")

    assert object_key("analysis/edit/revisions/000003.fcproj") not in fake_store.objects
    page = await service.revisions(episode.id)
    assert [row.revision for row in page.items] == [2, 1]
    head = await service.head(episode.id)
    assert head is not None and head.head_revision == 2


async def test_concurrent_stores_take_exactly_one_revision(
    engine: AsyncEngine, committed_episode: UUID, datasets_dir: Path, fake_store: FakeObjectStore
) -> None:
    factory = async_sessionmaker(engine, expire_on_commit=False)

    async def store_once() -> tuple[EditProjectRevision, bytes]:
        content = project_bytes(marker=uuid4().hex)
        async with factory() as session, UnitOfWork(session) as uow:
            row = await EditProjectService(
                uow, datasets_dir=datasets_dir, store=fake_store
            ).store(
                committed_episode,
                content=content,
                source="worker",
                base_revision=None,
                schema_version=19,
                expected_head=None,
            )
        return row, content

    results = await asyncio.gather(
        store_once(), store_once(), return_exceptions=True
    )
    winners = [result for result in results if isinstance(result, tuple)]
    conflicts = [result for result in results if isinstance(result, ConflictError)]
    assert len(winners) == 1
    assert len(conflicts) == 1

    row, content = winners[0]
    async with factory() as session, UnitOfWork(session) as uow:
        projects = uow.repo(EditProjectRepository)
        project = await projects.require_by_episode(committed_episode)
        assert project.head_revision == 1
        assert await projects.count_revisions(project.id) == 1
        stored = await projects.revision(project.id, 1)
        assert stored is not None
        assert stored.sha256 == hashlib.sha256(content).hexdigest()

    # The published bytes are the winner's, never the loser's overwrite.
    assert object_bytes(fake_store, "analysis/edit/revisions/000001.fcproj") == content
    assert row.revision == 1


async def test_concurrent_second_saves_cannot_share_revision_two(
    engine: AsyncEngine, committed_episode: UUID, datasets_dir: Path, fake_store: FakeObjectStore
) -> None:
    """The stale-head case: both saves start from an existing revision 1."""

    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as session, UnitOfWork(session) as uow:
        first = await EditProjectService(uow, datasets_dir=datasets_dir, store=fake_store).store(
            committed_episode,
            content=project_bytes(marker="base"),
            source="worker",
            base_revision=None,
            schema_version=19,
            expected_head=None,
        )
    assert first.revision == 1

    async def store_once() -> tuple[EditProjectRevision, bytes]:
        content = project_bytes(marker=uuid4().hex)
        async with factory() as session, UnitOfWork(session) as uow:
            row = await EditProjectService(
                uow, datasets_dir=datasets_dir, store=fake_store
            ).store(
                committed_episode,
                content=content,
                source="web",
                base_revision=1,
                schema_version=19,
                expected_head=1,
            )
        return row, content

    results = await asyncio.gather(
        store_once(), store_once(), return_exceptions=True
    )
    winners = [result for result in results if isinstance(result, tuple)]
    conflicts = [result for result in results if isinstance(result, ConflictError)]
    assert len(winners) == 1
    assert len(conflicts) == 1

    row, content = winners[0]
    assert row.revision == 2
    stored = object_bytes(fake_store, "analysis/edit/revisions/000002.fcproj")
    # The loser must never publish over the winner: bytes and row agree.
    assert stored == content
    assert row.sha256 == hashlib.sha256(stored).hexdigest()

    async with factory() as session, UnitOfWork(session) as uow:
        projects = uow.repo(EditProjectRepository)
        project = await projects.require_by_episode(committed_episode)
        assert project.head_revision == 2
        assert await projects.count_revisions(project.id) == 2
        revision = await projects.revision(project.id, 2)
        assert revision is not None
        assert revision.sha256 == row.sha256


async def test_oversized_project_is_rejected(
    service: EditProjectService, episode: Episode, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "edit_max_project_bytes", 32)

    with pytest.raises(PayloadTooLargeError):
        await store(service, episode.id)
    assert await service.head(episode.id) is None


@pytest.mark.parametrize(
    "content",
    [
        b"not json",
        b"[]",
        json.dumps({"schema_version": 19}).encode(),
        json.dumps({"format": "", "schema_version": 19}).encode(),
        json.dumps({"format": "filmcraft"}).encode(),
        json.dumps({"format": "filmcraft", "schema_version": 18}).encode(),
    ],
)
async def test_invalid_project_content_is_rejected(
    service: EditProjectService, episode: Episode, content: bytes
) -> None:
    with pytest.raises(InvalidOperationError):
        await store(service, episode.id, content=content)
    assert await service.head(episode.id) is None


async def test_schema_version_argument_must_match_the_project(
    service: EditProjectService, episode: Episode
) -> None:
    with pytest.raises(InvalidOperationError):
        await store(service, episode.id, schema_version=18)
    assert await service.head(episode.id) is None


async def test_a_worker_build_has_no_base_revision(
    service: EditProjectService, episode: Episode
) -> None:
    with pytest.raises(InvalidOperationError):
        await store(service, episode.id, source="worker", base_revision=1)


async def test_unknown_episode_is_not_found(service: EditProjectService) -> None:
    with pytest.raises(NotFoundError):
        await store(service, new_uuid7())


async def test_episode_without_a_workspace_is_rejected(
    service: EditProjectService, uow: UnitOfWork
) -> None:
    show = await uow.repository(Show).add(ShowFactory.build())
    row = await uow.repository(Episode).add(
        EpisodeFactory.build(show_id=show.id, workspace="")
    )
    await uow.commit()

    with pytest.raises(InvalidOperationError):
        await store(service, row.id)


# --------------------------------------------------------------- reads


async def test_read_returns_the_exact_bytes(
    service: EditProjectService, episode: Episode
) -> None:
    first = project_bytes(marker="one")
    second = project_bytes(marker="two")
    await store(service, episode.id, content=first)
    await store(service, episode.id, content=second, expected_head=1)

    assert await service.read(episode.id, 1) == first
    assert await service.read(episode.id, 2) == second


@pytest.mark.parametrize("stored_path", ["../outside.fcproj", "{absolute}"])
async def test_read_rejects_a_tampered_path(
    service: EditProjectService,
    episode: Episode,
    uow: UnitOfWork,
    tmp_path: Path,
    stored_path: str,
) -> None:
    row = await store(service, episode.id)
    if stored_path == "{absolute}":
        stored_path = str(tmp_path / "outside.fcproj")
    stored = await uow.repository(EditProjectRevision).require(row.id)
    stored.path = stored_path
    await uow.session.flush()

    with pytest.raises(NotFoundError):
        await service.read(episode.id, row.revision)


async def test_read_rejects_bytes_that_do_not_match_the_recorded_hash(
    service: EditProjectService, episode: Episode, fake_store: FakeObjectStore
) -> None:
    row = await store(service, episode.id)
    fake_store.objects[object_key("analysis/edit/revisions/000001.fcproj")] = (
        project_bytes(marker="corrupted")
    )

    with pytest.raises(InvalidOperationError):
        await service.read(episode.id, row.revision)


async def test_read_of_an_unknown_revision_is_not_found(
    service: EditProjectService, episode: Episode
) -> None:
    await store(service, episode.id)
    with pytest.raises(NotFoundError):
        await service.read(episode.id, 2)


async def test_read_without_a_project_is_not_found(
    service: EditProjectService, episode: Episode
) -> None:
    with pytest.raises(NotFoundError):
        await service.revision(episode.id, 1)
    with pytest.raises(NotFoundError):
        await service.read(episode.id, 1)


async def test_unknown_episode_is_not_found_for_reads(
    service: EditProjectService,
) -> None:
    missing = new_uuid7()
    with pytest.raises(NotFoundError):
        await service.head(missing)
    with pytest.raises(NotFoundError):
        await service.revisions(missing)
    with pytest.raises(NotFoundError):
        await service.revision(missing, 1)
    with pytest.raises(NotFoundError):
        await service.read(missing, 1)


# --------------------------------------------------------------- listing


async def test_revisions_are_newest_first_and_paginated(
    service: EditProjectService, episode: Episode
) -> None:
    for index in range(3):
        await store(
            service,
            episode.id,
            expected_head=None if index == 0 else index,
        )

    first = await service.revisions(episode.id, limit=2, offset=0)
    assert [row.revision for row in first.items] == [3, 2]
    assert first.total == 3

    second = await service.revisions(episode.id, limit=2, offset=2)
    assert [row.revision for row in second.items] == [1]
    assert second.total == 3


async def test_revisions_without_a_project_is_empty(
    service: EditProjectService, episode: Episode
) -> None:
    page = await service.revisions(episode.id)
    assert page.items == []
    assert page.total == 0


# --------------------------------------------------------------- invariants


async def test_deleting_an_episode_cascades_the_project_and_revisions(
    service: EditProjectService,
    episode: Episode,
    uow: UnitOfWork,
    session: AsyncSession,
) -> None:
    await store(service, episode.id)

    attached = await uow.repository(Episode).require(episode.id)
    await session.delete(attached)
    await session.flush()

    assert await uow.repository(EditProject).count() == 0
    assert await uow.repository(EditProjectRevision).count() == 0


async def test_store_only_writes_under_the_edit_directory(
    service: EditProjectService, episode: Episode, fake_store: FakeObjectStore
) -> None:
    await store(service, episode.id, manifest={"command_hash": "abc"})
    await store(
        service,
        episode.id,
        source="web",
        base_revision=1,
        expected_head=1,
        manifest={"command_hash": "def"},
    )

    written = sorted(fake_store.objects)
    assert written
    assert all(
        key.startswith(f"datasets/{WORKSPACE}/analysis/edit/") for key in written
    )
    assert object_key("analysis/edit/manifests/000001.json") in fake_store.objects
    assert object_key("analysis/edit/manifests/000002.json") in fake_store.objects


async def test_a_failed_db_write_leaves_an_orphan_file_only(
    service: EditProjectService,
    episode: Episode,
    uow: UnitOfWork,
    fake_store: FakeObjectStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await store(service, episode.id)
    revisions = uow.repo(EditProjectRevisionRepository)

    async def boom(entity: EditProjectRevision) -> EditProjectRevision:
        raise RuntimeError("simulated database failure")

    monkeypatch.setattr(revisions, "add", boom)
    with pytest.raises(RuntimeError, match="simulated database failure"):
        await store(
            service, episode.id, source="web", base_revision=1, expected_head=1
        )

    # The bytes were published before the insert failed: they are kept for a
    # future GC and no row or head update survived the rollback.
    assert object_key("analysis/edit/revisions/000002.fcproj") in fake_store.objects
    page = await service.revisions(episode.id)
    assert [row.revision for row in page.items] == [1]
    head = await service.head(episode.id)
    assert head is not None and head.head_revision == 1
