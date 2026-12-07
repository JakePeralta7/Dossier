"""Generic async repository: SQLAlchemy queries only, never commits.

Subclasses set ``model`` and override only the hooks or queries they add. The
service layer owns transaction boundaries; ``add``/``delete`` flush so callers
can read server-generated ids inside the transaction.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar, cast

from sqlalchemy import Select, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import NotFoundError
from app.db.base import Base


class BaseRepository[ModelT: Base]:
    model: ClassVar[type[ModelT]]

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    def _select(self) -> Select[ModelT]:
        return cast(Select[ModelT], select(self.model))

    def _order_by(self) -> Sequence[Any]:
        table = cast(Any, self.model.__table__)
        return tuple(table.primary_key.columns)

    async def get(self, *pk: Any) -> ModelT | None:
        key = pk[0] if len(pk) == 1 else pk
        return await self._session.get(self.model, key)

    async def require(self, *pk: Any) -> ModelT:
        entity = await self.get(*pk)
        if entity is None:
            key = pk[0] if len(pk) == 1 else pk
            raise NotFoundError(self.model.__name__, key)
        return entity

    async def find_by(self, **filters: Any) -> ModelT | None:
        # Explicit columns: in SQLAlchemy 2.1 filter_by() searches across all
        # FROM entities, which is surprising for a repository.
        stmt = self._select().where(
            *(getattr(self.model, key) == value for key, value in filters.items())
        )
        return (await self._session.scalars(stmt)).first()

    async def list(self, *, limit: int = 100, offset: int = 0) -> list[ModelT]:
        stmt = (
            self._select()
            .order_by(*self._order_by())
            .limit(limit)
            .offset(offset)
        )
        return list((await self._session.scalars(stmt)).all())

    async def exists(self, *pk: Any) -> bool:
        return await self.get(*pk) is not None

    async def count(self) -> int:
        stmt = select(func.count()).select_from(self.model)
        return int((await self._session.scalar(stmt)) or 0)

    async def add(self, entity: ModelT) -> ModelT:
        self._session.add(entity)
        await self._session.flush()
        return entity

    async def delete(self, entity: ModelT) -> None:
        await self._session.delete(entity)
        await self._session.flush()
