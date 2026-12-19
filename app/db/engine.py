"""Shared SQLAlchemy engine construction (EAB-7 engine-kwargs helper).

Every Dossier engine -- the application pool, the transient NullPool engines
(schema checks, migration advisory lock, sync settings readers, the setup
flow) and the Alembic environment -- is built through this module so pool
knobs and connect arguments have one owner. Field values still live in
``app.config.Settings``; nothing here reads the global settings singleton.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import Engine, create_engine
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from sqlalchemy.pool import Pool

#: Settings fields owned by the pool contract (DbPoolSettings shape).
POOL_FIELDS: tuple[str, ...] = (
    "db_pool_size",
    "db_max_overflow",
    "db_pool_recycle_s",
    "db_pool_timeout_s",
)


def pool_kwargs(settings: Any) -> dict[str, Any]:
    """Explicit QueuePool knobs from a Settings-shaped object."""
    return {
        "pool_size": settings.db_pool_size,
        "max_overflow": settings.db_max_overflow,
        "pool_recycle": settings.db_pool_recycle_s,
        "pool_timeout": settings.db_pool_timeout_s,
    }


def engine_kwargs(
    settings: Any | None,
    *,
    echo: bool = False,
    poolclass: type[Pool] | None = None,
) -> dict[str, Any]:
    """Keyword arguments for ``create_engine``/``create_async_engine``.

    ``pool_pre_ping`` is always on. Pool sizing is only passed for the
    default QueuePool: an explicit ``poolclass`` (NullPool for transient
    engines) rejects size arguments, so ``settings`` may be None there.
    """
    kwargs: dict[str, Any] = {"echo": echo, "pool_pre_ping": True}
    if poolclass is not None:
        kwargs["poolclass"] = poolclass
    else:
        if settings is None:
            raise TypeError("engine_kwargs() needs settings for the default pool")
        kwargs.update(pool_kwargs(settings))
    return kwargs


def create_sync_engine(
    url: str,
    settings: Any | None,
    *,
    echo: bool = False,
    poolclass: type[Pool] | None = None,
) -> Engine:
    """Build a synchronous engine through the shared kwargs helper."""
    return create_engine(url, **engine_kwargs(settings, echo=echo, poolclass=poolclass))


def create_async_db_engine(
    url: str,
    settings: Any | None,
    *,
    echo: bool = False,
    poolclass: type[Pool] | None = None,
) -> AsyncEngine:
    """Build an asynchronous engine through the shared kwargs helper."""
    return create_async_engine(url, **engine_kwargs(settings, echo=echo, poolclass=poolclass))
