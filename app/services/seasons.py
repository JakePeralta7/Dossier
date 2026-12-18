"""Season use cases: named episode groupings within a show."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy.exc import IntegrityError

from app.core.exceptions import ConflictError, InvalidOperationError, NotFoundError
from app.models.season import Season
from app.models.show import Show
from app.repositories.season import SeasonRepository
from app.services.base import BaseService
from app.services.season_dtos import SeasonDTO, season_dto


def _trimmed_name(name: str) -> str:
    trimmed = name.strip()
    if not trimmed:
        raise InvalidOperationError("season name must not be empty")
    return trimmed


class SeasonService(BaseService):
    async def create(self, show_id: UUID, name: str) -> tuple[Season, int]:
        trimmed = _trimmed_name(name)
        await self._uow.repository(Show).require(show_id)
        seasons = self._uow.repository(Season)
        try:
            async with self._uow.transaction():
                season = await seasons.add(Season(show_id=show_id, name=trimmed))
        except IntegrityError as exc:
            raise ConflictError(f"season {trimmed!r} already exists on this show") from exc
        return season, 0

    async def list_for_show(self, show_id: UUID) -> list[SeasonDTO]:
        await self._uow.repository(Show).require(show_id)
        rows = await self._uow.repo(SeasonRepository).list_for_show(show_id)
        return [season_dto(season, count) for season, count in rows]

    async def rename(self, show_id: UUID, season_id: UUID, name: str) -> tuple[Season, int]:
        trimmed = _trimmed_name(name)
        seasons = self._uow.repo(SeasonRepository)
        try:
            async with self._uow.transaction():
                season = await seasons.require_for_show(show_id, season_id)
                season.name = trimmed
                await self._uow.session.flush()
                await self._uow.session.refresh(season)
                episode_count = await seasons.count_episodes(season.id)
        except IntegrityError as exc:
            raise ConflictError(f"season {trimmed!r} already exists on this show") from exc
        return season, episode_count

    async def delete(self, show_id: UUID, season_id: UUID) -> None:
        """Delete a season; its episodes become unseasoned (FK SET NULL)."""

        seasons = self._uow.repo(SeasonRepository)
        async with self._uow.transaction():
            season = await seasons.require_for_show(show_id, season_id)
            await seasons.delete(season)

    async def require_for_show(self, show_id: UUID, season_id: UUID) -> Season:
        """Validate an episode's season assignment target.

        A missing season is a 404 for the season; a season belonging to
        another show is a 422, matching the creation/move contract.
        """

        season = await self._uow.repository(Season).get(season_id)
        if season is None:
            raise NotFoundError("season", season_id)
        if season.show_id != show_id:
            raise InvalidOperationError(f"season {season_id} does not belong to show {show_id}")
        return season
