"""Model queries."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sqlalchemy import Select, func, select

from app.models.model import Model
from app.repositories.base import BaseRepository
from app.repositories.registry import register_repository


@register_repository(Model)
class ModelRepository(BaseRepository[Model]):
    model = Model

    def _order_by(self) -> Sequence[Any]:
        # Newest first for the training-runs list; the identity is the tie-break.
        return (Model.created_at.desc(), Model.kind, Model.name, Model.version)

    async def list_by_kind(self, kind: str) -> list[Model]:
        stmt = (
            self._select()
            .where(Model.kind == kind)
            .order_by(*self._order_by())
        )
        return list((await self._session.scalars(stmt)).all())

    async def by_identity(self, kind: str, name: str, version: str) -> Model | None:
        """The row for a unique ``(kind, name, version)`` run identity."""

        stmt = self._select().where(
            Model.kind == kind, Model.name == name, Model.version == version
        )
        return (await self._session.scalars(stmt)).first()

    def _filtered(self, *, kind: str | None) -> Select[Model]:
        stmt: Select[Model] = self._select()
        if kind is not None:
            stmt = stmt.where(Model.kind == kind)
        return stmt

    async def filtered(
        self, *, kind: str | None = None, limit: int = 100, offset: int = 0
    ) -> list[Model]:
        stmt = (
            self._filtered(kind=kind)
            .order_by(*self._order_by())
            .limit(limit)
            .offset(offset)
        )
        return list((await self._session.scalars(stmt)).all())

    async def count_filtered(self, *, kind: str | None = None) -> int:
        stmt = select(func.count()).select_from(
            self._filtered(kind=kind).subquery()
        )
        return int((await self._session.scalar(stmt)) or 0)
