"""Session advisory lock serialising Alembic runs (DT9, T58 pattern).

Every online Alembic invocation funnels through ``migrations/env.py``,
so the lock lives there: the Compose ``migrate`` service (bare
``alembic upgrade head``), a manual operator upgrade and the test
suite's ``command.upgrade`` all serialise on the same key instead of
racing DDL against each other. The API and worker lifespans never run
migrations, so startup itself cannot race; this lock covers the entry
points that remain (a second ``migrate`` invocation overlapping the
first, or by hand while the service runs).

The lock is taken on a dedicated pinned connection from a throwaway
NullPool engine, separate from every Alembic/check connection, so pool
churn or Alembic connection swaps cannot drop it mid-run. It is a
session-level lock: releasing the transaction (``commit`` after
acquiring) does not drop it, and the ``finally`` unlock plus engine
disposal release it on success and failure alike.

Key inventory: a census of ``pg_advisory*`` over ``app/``, ``tests/``,
``migrations/`` and ``training/`` at DT9 found no other advisory locks
in Dossier, so (0, "DOSS") cannot collide with anything.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import text
from sqlalchemy.pool import NullPool

from app.db.engine import create_sync_engine

logger = logging.getLogger("dossier.db.migration_lock")

# Two-integer advisory-lock namespace reserved for non-row locks: key 1
# == 0, key 2 == "DOSS" (the migration-run lock). No other advisory
# lock exists in Dossier at DT9 (see module docstring).
MIGRATION_LOCK_KEY_1 = 0
MIGRATION_LOCK_KEY_2 = 0x444F5353  # "DOSS"


def _sync_url(url: str) -> str:
    """Return a synchronous psycopg URL (mirrors ``migrations/env.py``)."""
    if url.startswith("postgresql+asyncpg://"):
        return "postgresql+psycopg://" + url.removeprefix("postgresql+asyncpg://")
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url.removeprefix("postgresql://")
    return url


@contextmanager
def migration_lock(database_url: str) -> Iterator[None]:
    """Hold the migration-run advisory lock for *database_url*'s database.

    Blocks until any current holder finishes. The lock is released in
    ``finally`` on success and failure; an unlock that itself fails
    (dead lock connection) is logged, not raised over the original
    error, because disposing the engine closes the connection and the
    session lock dies with it.
    """
    engine = create_sync_engine(_sync_url(database_url), None, poolclass=NullPool)
    try:
        with engine.connect() as lock_conn:
            lock_conn.execute(
                text("SELECT pg_advisory_lock(:key1, :key2)"),
                {"key1": MIGRATION_LOCK_KEY_1, "key2": MIGRATION_LOCK_KEY_2},
            )
            lock_conn.commit()  # end the txn; the session lock persists
            try:
                yield
            finally:
                try:
                    lock_conn.execute(
                        text("SELECT pg_advisory_unlock(:key1, :key2)"),
                        {"key1": MIGRATION_LOCK_KEY_1, "key2": MIGRATION_LOCK_KEY_2},
                    )
                    lock_conn.commit()
                except Exception:  # noqa: BLE001 - never mask the run's own outcome
                    logger.warning(
                        "migration advisory unlock failed; "
                        "closing the lock connection releases the session lock",
                        exc_info=True,
                    )
    finally:
        engine.dispose()
