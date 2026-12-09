"""Unit of Work: the only place that resolves repositories from the registry.

One session and one UoW per request or worker task. Repositories are created
lazily and cached for the UoW's lifetime. The UoW owns commit/rollback; only the
top-level service starts a transaction.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, TypeVar, cast

from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from app.db.base import Base
from app.repositories.base import BaseRepository
from app.repositories.registry import REPOSITORY_REGISTRY

ModelT = TypeVar("ModelT", bound=Base)
RepoT = TypeVar("RepoT", bound=BaseRepository[Any])


class UnitOfWork:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session
        self._repos: dict[type[BaseRepository[Any]], BaseRepository[Any]] = {}
        self._transaction_depth = 0
        # A flushed INSERT/UPDATE/DELETE is no longer visible as
        # new/dirty/deleted at close time, so remember writes until the unit
        # commits or rolls back.
        self._writes_pending = False
        event.listen(session.sync_session, "after_flush", self._note_flush)
        event.listen(session.sync_session, "after_commit", self._note_commit)
        event.listen(
            session.sync_session, "after_soft_rollback", self._note_rollback
        )

    def _note_flush(self, session: Session, flush_context: object) -> None:
        if session.new or session.dirty or session.deleted:
            self._writes_pending = True

    def _note_commit(self, session: Session) -> None:
        # Releasing a savepoint leaves its writes in the outer unit.
        if session.in_nested_transaction():
            return
        self._writes_pending = False

    def _note_rollback(
        self, session: Session, previous_transaction: object
    ) -> None:
        self._writes_pending = False

    @property
    def session(self) -> AsyncSession:
        return self._session

    def repository(self, model: type[ModelT]) -> BaseRepository[ModelT]:
        repo_type = REPOSITORY_REGISTRY.get(model)
        return cast(BaseRepository[ModelT], self._get(repo_type))

    def repo(self, repo_type: type[RepoT]) -> RepoT:
        return cast(RepoT, self._get(repo_type))

    def _get(self, repo_type: type[BaseRepository[Any]]) -> BaseRepository[Any]:
        if repo_type not in self._repos:
            self._repos[repo_type] = repo_type(self._session)
        return self._repos[repo_type]

    async def commit(self) -> None:
        await self._session.commit()

    async def rollback(self) -> None:
        await self._session.rollback()

    def _has_pending_writes(self) -> bool:
        return self._writes_pending or bool(
            self._session.new or self._session.dirty or self._session.deleted
        )

    async def end_read_transaction(self) -> None:
        """Close the read phase before long inference runs.

        SQLAlchemy autobegins a transaction on the first read, so a method that
        reads rows and then calls a model would hold a connection ``idle in
        transaction`` for the whole call. Callers copy the scalars they still
        need and call this at the read/inference boundary. A phase boundary must
        never bypass a savepoint: inside ``transaction()`` this raises instead.
        It is a *read* boundary: committing pending writes here would hide a
        service that forgot its ``transaction()``, so that raises too.
        """

        if self._transaction_depth > 0:
            raise RuntimeError(
                "end_read_transaction() cannot run inside transaction(); "
                "end the phase outside the transaction boundary"
            )
        if self._has_pending_writes():
            raise RuntimeError(
                "end_read_transaction() called with uncommitted writes; "
                "a service probably forgot its transaction()"
            )
        if self._session.in_transaction():
            await self._session.commit()

    async def rollback_if_idle(self) -> None:
        """Reset the session unless a ``transaction()``/savepoint owns it.

        Cleanup paths call this after a failure. Rolling back inside a nested
        transaction would destroy the caller's savepoint (or its whole unit),
        so an open ``transaction()`` is an error the caller must not bypass.
        """

        if self._transaction_depth > 0:
            raise RuntimeError(
                "rollback_if_idle() cannot bypass an open transaction(); "
                "let the transaction() boundary roll back"
            )
        await self._session.rollback()

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[None]:
        # Nested service calls share the UoW. The outermost boundary commits
        # exactly once; deeper calls use savepoints so an inner failure that the
        # caller catches leaves the session usable for the rest of the unit.
        self._transaction_depth += 1
        savepoint = None
        try:
            if self._transaction_depth > 1:
                savepoint = await self._session.begin_nested()
            yield
        except BaseException:
            if self._transaction_depth == 1:
                await self.rollback()
            elif savepoint is not None:
                await savepoint.rollback()
            raise
        else:
            if self._transaction_depth == 1:
                await self.commit()
            elif savepoint is not None:
                await savepoint.commit()
        finally:
            self._transaction_depth -= 1

    async def __aenter__(self) -> UnitOfWork:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        open_transaction = self._session.in_transaction()
        pending_writes = self._has_pending_writes()
        if exc_type is not None:
            # Never replace the exception that is already propagating.
            await self._session.rollback()
            return
        if pending_writes:
            await self._session.rollback()
            raise RuntimeError(
                "UnitOfWork closed with uncommitted writes; a service probably "
                "forgot its transaction() or commit()"
            )
        if open_transaction:
            # A read-only transaction left open by the last query: release the
            # connection quietly.
            await self._session.rollback()
