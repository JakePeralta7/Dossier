"""Episode read models: DTO mapping, schema decoupling and loading contracts."""

from __future__ import annotations

import ast
from datetime import UTC, datetime
from pathlib import Path

from app.api.schemas.episodes import EpisodeDetailOut, EpisodeOut
from app.core.ids import new_uuid7
from app.models.episode import Episode
from app.models.season import Season
from app.models.show import Show
from app.models.source import Source
from app.repositories.episode import EpisodeRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.episode_dtos import (
    EpisodeDetailDTO,
    EpisodeDTO,
    episode_detail_dto,
    episode_dto,
    source_dto,
)
from app.services.episodes import EpisodeService
from app.services.seasons import SeasonService
from tests.factories import EpisodeFactory, ShowFactory, SourceFactory

SCHEMA = Path(__file__).resolve().parents[1] / "app" / "api" / "schemas" / "episodes.py"


def _summary_row() -> Episode:
    show = Show(id=new_uuid7(), name="Night Show")
    season = Season(id=new_uuid7(), show_id=show.id, name="Season 1")
    created = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
    return Episode(
        id=new_uuid7(),
        show_id=show.id,
        season_id=season.id,
        title="Pilot",
        source_hash="hash-1",
        duration_s=12.5,
        status="ready",
        created_at=created,
        updated_at=created,
        show=show,
        season=season,
        sources=[
            Source(
                id=new_uuid7(),
                kind="angle",
                key="cam-a",
                path="angles/a.mp4",
                role="program",
                stream_index=1,
                sha256="sha-1",
                width=1920,
                height=1080,
                fps=25.0,
                sample_rate=48000,
                channels=2,
            )
        ],
    )


def test_episode_dto_maps_summary_fields() -> None:
    row = _summary_row()

    dto = episode_dto(row)

    assert dto == EpisodeDTO(
        id=row.id,
        show_id=row.show_id,
        show_name="Night Show",
        season_id=row.season_id,
        season_name="Season 1",
        title="Pilot",
        source_hash="hash-1",
        duration_s=12.5,
        status="ready",
        created_at=row.created_at,
        updated_at=row.updated_at,
    )
    out = EpisodeOut.from_dto(dto).model_dump()
    assert out["show_name"] == "Night Show"
    assert out["season_name"] == "Season 1"


def test_episode_detail_dto_includes_sources_and_shares_summary_shape() -> None:
    row = _summary_row()

    assert issubclass(EpisodeDetailDTO, EpisodeDTO)
    dto = episode_detail_dto(row)

    assert dto.sources == (source_dto(row.sources[0]),)
    detail = EpisodeDetailOut.from_dto(dto, already_existed=True)
    assert detail.already_existed is True
    summary = EpisodeOut.from_dto(dto).model_dump()
    detail_dump = detail.model_dump()
    for field, value in summary.items():
        assert detail_dump[field] == value


def test_episode_schema_never_touches_orm_entities() -> None:
    text = SCHEMA.read_text(encoding="utf-8")

    assert "app.models" not in text
    assert "from_row" not in text
    imported = {
        alias.name
        for node in ast.walk(ast.parse(text))
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    assert "Episode" not in imported


async def _seeded_episode(uow: UnitOfWork) -> tuple[Episode, Season]:
    show = await uow.repository(Show).add(ShowFactory.build())
    season, _ = await SeasonService(uow).create(show.id, "Season 1")
    episode = await uow.repository(Episode).add(
        EpisodeFactory.build(show_id=show.id, season_id=season.id)
    )
    return episode, season


async def test_list_for_show_eager_loads_show_and_season(uow: UnitOfWork) -> None:
    episode, _ = await _seeded_episode(uow)
    uow.session.expunge_all()

    rows = await uow.repo(EpisodeRepository).list_for_show(episode.show_id)
    row = next(item for item in rows if item.id == episode.id)

    # Both attributes would raise under lazy="raise_on_sql" without the load.
    assert row.show.name
    assert row.season is not None
    assert row.season.name == "Season 1"


async def test_with_sources_eager_loads_sources_show_and_season(uow: UnitOfWork) -> None:
    episode, _ = await _seeded_episode(uow)
    source = await uow.repository(Source).add(
        SourceFactory.build(episode_id=episode.id, kind="mic", key="mic-1")
    )
    uow.session.expunge_all()

    row = await uow.repo(EpisodeRepository).with_sources(episode.id)

    assert row is not None
    assert row.show.name
    assert row.season is not None
    assert [item.id for item in row.sources] == [source.id]


async def test_episode_service_read_models(uow: UnitOfWork) -> None:
    episode, _ = await _seeded_episode(uow)
    uow.session.expunge_all()

    page = await EpisodeService(uow).list_for_show(episode.show_id)
    assert page.items
    assert all(isinstance(item, EpisodeDTO) for item in page.items)

    detail = await EpisodeService(uow).detail_view(episode.id)
    assert isinstance(detail, EpisodeDetailDTO)
