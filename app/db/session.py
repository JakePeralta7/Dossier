"""Async engine and session factory.

The engine object is created at import time but does not connect. Importing
``app.main`` therefore works without a reachable database; the first request or
startup check performs the connection.
"""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.config import settings

engine = create_async_engine(
    settings.database_url,
    echo=settings.db_echo,
    pool_pre_ping=True,
    pool_size=settings.db_pool_size,
    max_overflow=settings.db_max_overflow,
    pool_recycle=settings.db_pool_recycle_s,
    pool_timeout=settings.db_pool_timeout_s,
)

SessionFactory: async_sessionmaker[AsyncSession] = async_sessionmaker(
    engine,
    expire_on_commit=False,
    autoflush=False,
)

__all__ = ["SessionFactory", "engine"]
