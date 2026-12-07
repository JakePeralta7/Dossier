"""Job queries."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from app.models.job import Job
from app.repositories.base import BaseRepository
from app.repositories.registry import register_repository


@register_repository(Job)
class JobRepository(BaseRepository[Job]):
    model = Job

    def _order_by(self) -> Sequence[Any]:
        return (Job.created_at.desc(), Job.id.desc())

    async def list_recent(self, *, limit: int = 50) -> list[Job]:
        stmt = self._select().order_by(*self._order_by()).limit(limit)
        return list((await self._session.scalars(stmt)).all())

    async def active(self) -> list[Job]:
        stmt = (
            self._select()
            .where(Job.status.in_(("queued", "running")))
            .order_by(*self._order_by())
        )
        return list((await self._session.scalars(stmt)).all())
