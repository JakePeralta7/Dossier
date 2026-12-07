"""Unit of Work: the only place that resolves repositories from the registry.

One session and one UoW per request or worker task. Repositories are created
lazily and cached for the UoW's lifetime. The UoW owns commit/rollback; only the
top-level service starts a transaction.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, TypeVar, cast

from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db.base import Base
from app.repositories.base import BaseRepository
from app.repositories.registry import REPOSITORY_REGISTRY

logger = logging.getLogger("dossier.uow")

ModelT = TypeVar("ModelT", bound=Base)
RepoT = TypeVar("RepoT", bound=BaseRepository[Any])


class UnitOfWork:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session
        self._repos: dict[type[BaseRepository[Any]], BaseRepository[Any]] = {}
        self._transaction_depth = 0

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
        pending_writes = bool(
            self._session.new or self._session.dirty or self._session.deleted
        )
        if exc_type is not None or open_transaction:
            await self._session.rollback()
            if (
                settings.env == "dev"
                and exc_type is None
                and open_transaction
                and pending_writes
            ):
                logger.warning(
                    "UnitOfWork closed an open transaction with pending writes; "
                    "a write service probably forgot its commit or transaction()"
                )
