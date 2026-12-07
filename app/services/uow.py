"""Unit-of-work factory for queue tasks and background readers.

The API gets its UoW from a FastAPI dependency; an arq task (and the WebSocket
snapshot poller) has no request scope, so it opens one through this helper. The
queue package is allowed to import services but not repositories, so every task
uses this factory and then talks to a service.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from app.db.session import SessionFactory
from app.repositories.unit_of_work import UnitOfWork


@asynccontextmanager
async def open_uow() -> AsyncIterator[UnitOfWork]:
    """Open one session and one UnitOfWork for the duration of a task."""

    async with SessionFactory() as session, UnitOfWork(session) as uow:
        yield uow


__all__ = ["open_uow"]
