"""Season, show-resource and edit-revision DTO mappers and their API schemas.

The pure cases run without Postgres (``--noconftest``); the ``list_for_show``
case needs the migrated test database.
"""

from __future__ import annotations

import ast
from datetime import UTC, datetime
from pathlib import Path

from app.api.schemas.edits import EditRevisionOut
from app.api.schemas.resources import ResourceOut
from app.api.schemas.seasons import SeasonOut
from app.core.ids import new_uuid7
from app.models.edit_project import EditProjectRevision
from app.models.season import Season
from app.models.show import Show
from app.models.show_resource import ShowResource
from app.repositories.unit_of_work import UnitOfWork
from app.services.edit_revision_dtos import EditRevisionDTO, edit_revision_dto
from app.services.resource_dtos import ResourceDTO, resource_dto
from app.services.season_dtos import SeasonDTO, season_dto
from app.services.seasons import SeasonService
from tests.factories import ShowFactory

SCHEMAS = Path(__file__).resolve().parents[1] / "app" / "api" / "schemas"


def test_season_dto_maps_every_field() -> None:
    now = datetime.now(UTC)
    season_id, show_id = new_uuid7(), new_uuid7()
    row = Season(id=season_id, show_id=show_id, name="Season 1", created_at=now, updated_at=now)

    dto = season_dto(row, 3)

    assert (dto.id, dto.show_id, dto.name, dto.episode_count) == (season_id, show_id, "Season 1", 3)
    assert (dto.created_at, dto.updated_at) == (now, now)
    assert dto == SeasonDTO(
        id=season_id,
        show_id=show_id,
        name="Season 1",
        episode_count=3,
        created_at=now,
        updated_at=now,
    )
    assert SeasonOut.from_dto(dto).model_dump() == {
        "id": season_id,
        "show_id": show_id,
        "name": "Season 1",
        "episode_count": 3,
        "created_at": now,
        "updated_at": now,
    }


def test_resource_dto_maps_details_to_metadata() -> None:
    now = datetime.now(UTC)
    row = ShowResource(
        id=new_uuid7(),
        show_id=new_uuid7(),
        kind="font",
        name="Headline",
        filename="Headline.ttf",
        mime="font/ttf",
        size_bytes=1234,
        sha256="a" * 64,
        storage_path="show/font/hash/Headline.ttf",
        details={"family": "Dossier Test"},
        archived_at=None,
        created_at=now,
        updated_at=now,
    )

    dto = resource_dto(row)

    assert dto.metadata == row.details == {"family": "Dossier Test"}
    assert (dto.id, dto.show_id, dto.kind, dto.name) == (row.id, row.show_id, "font", "Headline")
    assert (dto.filename, dto.mime, dto.size_bytes, dto.sha256) == (
        "Headline.ttf",
        "font/ttf",
        1234,
        "a" * 64,
    )
    assert (dto.archived_at, dto.created_at, dto.updated_at) == (None, now, now)
    assert dto == ResourceDTO(
        id=row.id,
        show_id=row.show_id,
        kind="font",
        name="Headline",
        filename="Headline.ttf",
        mime="font/ttf",
        size_bytes=1234,
        sha256="a" * 64,
        metadata={"family": "Dossier Test"},
        archived_at=None,
        created_at=now,
        updated_at=now,
    )
    assert ResourceOut.from_dto(dto).model_dump() == {
        "id": row.id,
        "show_id": row.show_id,
        "kind": "font",
        "name": "Headline",
        "filename": "Headline.ttf",
        "mime": "font/ttf",
        "size_bytes": 1234,
        "sha256": "a" * 64,
        "metadata": {"family": "Dossier Test"},
        "archived_at": None,
        "created_at": now,
        "updated_at": now,
    }


def test_edit_revision_dto_maps_every_field() -> None:
    now = datetime.now(UTC)
    row = EditProjectRevision(
        id=new_uuid7(),
        project_id=new_uuid7(),
        revision=2,
        source="web",
        base_revision=1,
        schema_version=19,
        sha256="b" * 64,
        size_bytes=999,
        path="analysis/edit/revisions/000002.fcproj",
        created_at=now,
    )

    dto = edit_revision_dto(row)

    assert (dto.id, dto.revision, dto.source, dto.base_revision) == (row.id, 2, "web", 1)
    assert (dto.schema_version, dto.sha256, dto.size_bytes, dto.created_at) == (
        19,
        "b" * 64,
        999,
        now,
    )
    assert dto == EditRevisionDTO(
        id=row.id,
        revision=2,
        source="web",
        base_revision=1,
        schema_version=19,
        sha256="b" * 64,
        size_bytes=999,
        created_at=now,
    )
    out = EditRevisionOut.from_dto(dto)
    assert out.source == "web"
    assert out.model_dump() == {
        "id": row.id,
        "revision": 2,
        "source": "web",
        "base_revision": 1,
        "schema_version": 19,
        "sha256": "b" * 64,
        "size_bytes": 999,
        "created_at": now,
    }


def test_edit_revision_dto_worker_build_has_no_base() -> None:
    now = datetime.now(UTC)
    row = EditProjectRevision(
        id=new_uuid7(),
        project_id=new_uuid7(),
        revision=1,
        source="worker",
        base_revision=None,
        schema_version=19,
        sha256="c" * 64,
        size_bytes=42,
        path="analysis/edit/revisions/000001.fcproj",
        created_at=now,
    )

    dto = edit_revision_dto(row)

    assert dto.source == "worker"
    assert dto.base_revision is None
    assert EditRevisionOut.from_dto(dto).base_revision is None


def test_schemas_never_import_orm_models() -> None:
    for name in ("seasons.py", "resources.py", "edits.py"):
        text = (SCHEMAS / name).read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("app.models"), name
        assert "from_row" not in text, name


async def test_list_for_show_returns_season_dtos(uow: UnitOfWork) -> None:
    show = await uow.repository(Show).add(ShowFactory.build())
    await uow.commit()
    service = SeasonService(uow)
    await service.create(show.id, "Season 1")

    items = await service.list_for_show(show.id)

    assert len(items) == 1
    assert isinstance(items[0], SeasonDTO)
    assert (items[0].name, items[0].episode_count) == ("Season 1", 0)
