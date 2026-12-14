"""Job queries, including the guarded state transitions used by the worker."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast
from uuid import UUID

from sqlalchemy import Select, func, select, update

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

    async def active_for_episode(self, episode_id: UUID) -> list[Job]:
        """Queued/running rows for one episode (episode deletion cancels these)."""
        stmt = (
            self._select()
            .where(
                Job.episode_id == episode_id,
                Job.status.in_(("queued", "running")),
            )
            .order_by(*self._order_by())
        )
        return list((await self._session.scalars(stmt)).all())

    async def by_input(
        self, episode_id: UUID | None, kind: str, input_hash: str
    ) -> Job | None:
        """The job for one (episode, kind, config) input, if it exists.

        ``Job.episode_id.is_(None)`` is explicit: the partial unique index cannot
        dedupe null-episode jobs because Postgres treats NULLs as distinct.
        """

        episode_filter = (
            Job.episode_id.is_(None)
            if episode_id is None
            else Job.episode_id == episode_id
        )
        stmt = (
            self._select()
            .where(episode_filter, Job.kind == kind, Job.input_hash == input_hash)
            .order_by(*self._order_by())
        )
        return (await self._session.scalars(stmt)).first()

    async def latest_chain_root(self, episode_id: UUID) -> Job | None:
        """Newest analysis-chain root for one episode, or None.

        Chain roots are the analyze_episode rows whose params carry the
        chain contract (jsonb_exists on chain_stages), so a legacy
        pre-chain analyze_episode row never qualifies. Used by the R4
        resume rule: only the latest root decides resume-vs-new-chain.
        """

        stmt = (
            self._select()
            .where(
                Job.episode_id == episode_id,
                Job.kind == "analyze_episode",
                func.jsonb_exists(Job.params, "chain_stages"),
            )
            .order_by(Job.created_at.desc(), Job.id.desc())
            .limit(1)
        )
        return (await self._session.scalars(stmt)).first()

    async def by_chain(self, chain_job_id: UUID) -> list[Job]:
        """Stage rows of one analysis chain, oldest first.

        Chain linkage rides params.chain_job_id (the root row id), so the
        lookup is a JSONB text extraction. Service-layer use only: queue tasks
        reach chain state through JobService, never this repository.
        """

        stmt = (
            self._select()
            .where(Job.params["chain_job_id"].astext == str(chain_job_id))
            .order_by(Job.created_at, Job.id)
        )
        return list((await self._session.scalars(stmt)).all())

    def _filtered(
        self,
        *,
        status: str | None,
        kind: str | None,
        episode_id: UUID | None,
    ) -> Select[Job]:
        stmt: Select[Job] = self._select()
        if status is not None:
            stmt = stmt.where(Job.status == status)
        if kind is not None:
            stmt = stmt.where(Job.kind == kind)
        if episode_id is not None:
            stmt = stmt.where(Job.episode_id == episode_id)
        return stmt

    async def filtered(
        self,
        *,
        status: str | None = None,
        kind: str | None = None,
        episode_id: UUID | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Job]:
        stmt = (
            self._filtered(status=status, kind=kind, episode_id=episode_id)
            .order_by(*self._order_by())
            .limit(limit)
            .offset(offset)
        )
        return list((await self._session.scalars(stmt)).all())

    async def count_filtered(
        self,
        *,
        status: str | None = None,
        kind: str | None = None,
        episode_id: UUID | None = None,
    ) -> int:
        stmt = select(func.count()).select_from(
            self._filtered(status=status, kind=kind, episode_id=episode_id).subquery()
        )
        return int((await self._session.scalar(stmt)) or 0)

    async def transition(
        self,
        job_id: UUID,
        *,
        from_statuses: Sequence[str],
        **values: Any,
    ) -> bool:
        """Compare-and-set one row; returns False when the row moved first.

        The guard is what makes cancellation authoritative: a worker finishing
        after a cancel cannot overwrite ``cancelled`` with ``succeeded``.
        """

        stmt = (
            update(Job)
            .where(Job.id == job_id, Job.status.in_(tuple(from_statuses)))
            .values(**values)
        )
        result = await self._session.execute(stmt)
        return bool(cast(Any, result).rowcount)


__all__ = ["JobRepository"]
