"""Show resource queries.

Every method is SQL-only; the service owns transaction boundaries and the
unit of work commits. Archived rows stay visible to lookups by id because the
file endpoint must keep resolving a resource that was replaced or archived.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy import ColumnElement, func, select

from app.core.exceptions import NotFoundError
from app.models.show_resource import ShowResource
from app.repositories.base import BaseRepository
from app.repositories.registry import register_repository


@register_repository(ShowResource)
class ResourceRepository(BaseRepository[ShowResource]):
    model = ShowResource

    def _order_by(self) -> Sequence[Any]:
        return (ShowResource.kind, ShowResource.name, ShowResource.id)

    def _filters(
        self,
        show_id: UUID,
        *,
        kind: str | None,
        include_archived: bool,
    ) -> list[ColumnElement[bool]]:
        filters: list[ColumnElement[bool]] = [ShowResource.show_id == show_id]
        if kind is not None:
            filters.append(ShowResource.kind == kind)
        if not include_archived:
            filters.append(ShowResource.archived_at.is_(None))
        return filters

    async def list_for_show(
        self,
        show_id: UUID,
        *,
        kind: str | None = None,
        include_archived: bool = False,
        limit: int = 100,
        offset: int = 0,
    ) -> list[ShowResource]:
        stmt = (
            self._select()
            .where(
                *self._filters(
                    show_id, kind=kind, include_archived=include_archived
                )
            )
            .order_by(*self._order_by())
            .limit(limit)
            .offset(offset)
        )
        return list((await self._session.scalars(stmt)).all())

    async def count_for_show(
        self,
        show_id: UUID,
        *,
        kind: str | None = None,
        include_archived: bool = False,
    ) -> int:
        stmt = (
            select(func.count())
            .select_from(ShowResource)
            .where(
                *self._filters(
                    show_id, kind=kind, include_archived=include_archived
                )
            )
        )
        return int((await self._session.scalar(stmt)) or 0)

    async def find_active(
        self, show_id: UUID, kind: str, name: str
    ) -> ShowResource | None:
        """The active row with this name, compared case-insensitively by CITEXT."""

        stmt = self._select().where(
            ShowResource.show_id == show_id,
            ShowResource.kind == kind,
            ShowResource.name == name,
            ShowResource.archived_at.is_(None),
        )
        return await self._session.scalar(stmt)

    async def count_active(self, show_id: UUID) -> int:
        stmt = (
            select(func.count())
            .select_from(ShowResource)
            .where(
                ShowResource.show_id == show_id,
                ShowResource.archived_at.is_(None),
            )
        )
        return int((await self._session.scalar(stmt)) or 0)

    async def require_in_show(
        self, show_id: UUID, resource_id: UUID
    ) -> ShowResource:
        """One resource scoped to its show; another show's id is a 404."""

        stmt = self._select().where(
            ShowResource.id == resource_id,
            ShowResource.show_id == show_id,
        )
        resource = await self._session.scalar(stmt)
        if resource is None:
            raise NotFoundError("resource", resource_id)
        return resource

    async def count_by_sha256(self, sha256: str) -> int:
        """How many rows (active or archived) reference one content hash."""

        stmt = (
            select(func.count())
            .select_from(ShowResource)
            .where(ShowResource.sha256 == sha256)
        )
        return int((await self._session.scalar(stmt)) or 0)

    async def set_archived(
        self, resource: ShowResource, archived_at: datetime | None
    ) -> ShowResource:
        """Archive (or restore) one row and flush so the unique index sees it."""

        resource.archived_at = archived_at
        await self._session.flush()
        return resource


__all__ = ["ResourceRepository"]
