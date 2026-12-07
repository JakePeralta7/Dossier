"""Model queries."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from app.models.model import Model
from app.repositories.base import BaseRepository
from app.repositories.registry import register_repository


@register_repository(Model)
class ModelRepository(BaseRepository[Model]):
    model = Model

    def _order_by(self) -> Sequence[Any]:
        return (Model.kind, Model.name, Model.version)

    async def list_by_kind(self, kind: str) -> list[Model]:
        stmt = (
            self._select()
            .where(Model.kind == kind)
            .order_by(*self._order_by())
        )
        return list((await self._session.scalars(stmt)).all())
