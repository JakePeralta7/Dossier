"""Edit project and revision queries.

The project row is the per-episode head counter; revisions are ordered by
their number and never updated. ``lock_head`` is the compare-and-set point: a
store takes the row ``FOR UPDATE`` and reads the head as a scalar before
allocating the next revision, so two saves for one episode serialize and the
loser never trusts a stale identity-mapped value. Every method is SQL-only; the
service owns transaction boundaries and the unit of work commits.
"""

from __future__ import annotations

from uuid import UUID

from sqlalchemy import func, select

from app.core.exceptions import NotFoundError
from app.models.edit_project import EditProject, EditProjectRevision
from app.repositories.base import BaseRepository
from app.repositories.registry import register_repository


@register_repository(EditProject)
class EditProjectRepository(BaseRepository[EditProject]):
    model = EditProject

    async def by_episode(self, episode_id: UUID) -> EditProject | None:
        stmt = self._select().where(EditProject.episode_id == episode_id)
        return await self._session.scalar(stmt)

    async def require_by_episode(self, episode_id: UUID) -> EditProject:
        project = await self.by_episode(episode_id)
        if project is None:
            raise NotFoundError(EditProject.__name__, episode_id)
        return project

    async def lock_head(self, episode_id: UUID) -> int | None:
        """Lock the episode's project row and read its head fresh.

        Returns None before the first store. The scalar column is never served
        from the identity map, unlike a locked entity select: a session that
        loaded the project earlier (the optimistic pre-check) still sees the
        committed head here, so a concurrent save cannot pass the re-check with
        a stale value and overwrite the winner's revision file.
        """

        stmt = (
            select(EditProject.head_revision)
            .where(EditProject.episode_id == episode_id)
            .with_for_update()
        )
        return await self._session.scalar(stmt)

    async def revisions(
        self, project_id: UUID, *, limit: int = 50, offset: int = 0
    ) -> list[EditProjectRevision]:
        stmt = (
            select(EditProjectRevision)
            .where(EditProjectRevision.project_id == project_id)
            .order_by(
                EditProjectRevision.revision.desc(),
                EditProjectRevision.id.desc(),
            )
            .limit(limit)
            .offset(offset)
        )
        return list((await self._session.scalars(stmt)).all())

    async def revision(
        self, project_id: UUID, revision: int
    ) -> EditProjectRevision | None:
        stmt = select(EditProjectRevision).where(
            EditProjectRevision.project_id == project_id,
            EditProjectRevision.revision == revision,
        )
        return await self._session.scalar(stmt)

    async def count_revisions(self, project_id: UUID) -> int:
        stmt = (
            select(func.count())
            .select_from(EditProjectRevision)
            .where(EditProjectRevision.project_id == project_id)
        )
        return int((await self._session.scalar(stmt)) or 0)


@register_repository(EditProjectRevision)
class EditProjectRevisionRepository(BaseRepository[EditProjectRevision]):
    """The revision table's repository.

    Revision *queries* are scoped through the project and live on
    :class:`EditProjectRepository`; this class exists so every mapped model has
    exactly one registered repository (``app.checks`` enforces the pairing).
    """

    model = EditProjectRevision


__all__ = ["EditProjectRepository", "EditProjectRevisionRepository"]
