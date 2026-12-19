"""Async engine and session factory.

The engine object is created at import time but does not connect. Importing
``app.main`` therefore works without a reachable database; the first request or
startup check performs the connection.
"""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import settings
from app.db.engine import create_async_db_engine

engine = create_async_db_engine(settings.database_url, settings, echo=settings.db_echo)

SessionFactory: async_sessionmaker[AsyncSession] = async_sessionmaker(
    engine,
    expire_on_commit=False,
    autoflush=False,
)

__all__ = ["SessionFactory", "engine"]
