"""Show use cases."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy.exc import IntegrityError

from app.core.exceptions import ConflictError, NotFoundError
from app.models.person import Person
from app.models.show import Show
from app.repositories.person import PersonRepository
from app.repositories.show import ShowRepository
from app.services.base import BaseService, PageResult


class ShowService(BaseService):
    async def create(self, name: str, language: str = "he") -> Show:
        shows = self._uow.repository(Show)
        try:
            async with self._uow.transaction():
                show = await shows.add(Show(name=name, language=language))
        except IntegrityError as exc:
            raise ConflictError(f"show {name!r} already exists") from exc
        return show

    async def list(self, *, limit: int = 100, offset: int = 0) -> PageResult[Show]:
        shows = self._uow.repository(Show)
        return PageResult(
            items=await shows.list(limit=limit, offset=offset),
            total=await shows.count(),
        )

    async def detail(self, show_id: UUID) -> Show:
        show = await self._uow.repo(ShowRepository).with_people(show_id)
        if show is None:
            raise NotFoundError("show", show_id)
        return show

    async def people(
        self,
        show_id: UUID,
        *,
        search: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> PageResult[Person]:
        await self._uow.repository(Show).require(show_id)
        people = self._uow.repo(PersonRepository)
        return PageResult(
            items=await people.search(
                show_id=show_id, search=search, limit=limit, offset=offset
            ),
            total=await people.count_search(show_id=show_id, search=search),
        )
