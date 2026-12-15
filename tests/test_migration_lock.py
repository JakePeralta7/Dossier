"""Migration advisory-lock proofs (DT9, Dispatch T58 pattern).

Postgres-backed, deterministic: holders and waiters are observed
through ``pg_try_advisory_lock`` / ``pg_locks`` with bounded polls, never
sleeps racing a lock handoff. The concurrent-upgrade case holds the
lock externally, starts a real ``alembic upgrade head`` in a thread and
waits until a backend is actually queued ungranted on the advisory
lock before releasing it.
"""

from __future__ import annotations

import threading
import time
from contextlib import ExitStack

import pytest
from alembic import command
from sqlalchemy import create_engine, text
from sqlalchemy.pool import NullPool

from app.db.migration_lock import MIGRATION_LOCK_KEY_1, MIGRATION_LOCK_KEY_2, migration_lock
from tests.conftest import TEST_DATABASE_URL, alembic_config

_POLL_TIMEOUT_S = 10.0
_POLL_INTERVAL_S = 0.01


def _sync_engine():
    return create_engine(TEST_DATABASE_URL, poolclass=NullPool)


def _try_lock() -> bool:
    """True when the migration lock is free (takes and releases it at once)."""
    engine = _sync_engine()
    try:
        with engine.connect() as conn:
            got = conn.execute(
                text("SELECT pg_try_advisory_lock(:key1, :key2)"),
                {"key1": MIGRATION_LOCK_KEY_1, "key2": MIGRATION_LOCK_KEY_2},
            ).scalar_one()
            if got:
                conn.execute(
                    text("SELECT pg_advisory_unlock(:key1, :key2)"),
                    {"key1": MIGRATION_LOCK_KEY_1, "key2": MIGRATION_LOCK_KEY_2},
                )
                conn.commit()
            return bool(got)
    finally:
        engine.dispose()


def _waiting_on_advisory_lock() -> bool:
    engine = _sync_engine()
    try:
        with engine.connect() as conn:
            count = conn.execute(
                text("SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND NOT granted")
            ).scalar_one()
            return int(count) > 0
    finally:
        engine.dispose()


def test_lock_key_is_the_documented_dossier_pair() -> None:
    assert (MIGRATION_LOCK_KEY_1, MIGRATION_LOCK_KEY_2) == (0, 0x444F5353)


def test_migration_lock_blocks_a_second_taker_until_released() -> None:
    with migration_lock(TEST_DATABASE_URL):
        assert _try_lock() is False
    assert _try_lock() is True


def test_migration_lock_is_released_when_the_holder_fails() -> None:
    with pytest.raises(RuntimeError, match="boom"), migration_lock(TEST_DATABASE_URL):
        raise RuntimeError("boom")
    assert _try_lock() is True


def test_concurrent_upgrade_waits_on_the_advisory_lock() -> None:
    errors: list[BaseException] = []

    def _upgrade() -> None:
        try:
            command.upgrade(alembic_config(TEST_DATABASE_URL), "head")
        except BaseException as exc:  # noqa: BLE001 - asserted empty below
            errors.append(exc)

    worker = threading.Thread(target=_upgrade, name="dt9-concurrent-upgrade")
    stack = ExitStack()
    stack.enter_context(migration_lock(TEST_DATABASE_URL))
    try:
        worker.start()
        deadline = time.monotonic() + _POLL_TIMEOUT_S
        while time.monotonic() < deadline and not _waiting_on_advisory_lock():
            time.sleep(_POLL_INTERVAL_S)
        assert _waiting_on_advisory_lock(), "upgrade thread never queued on the lock"
        assert worker.is_alive(), "upgrade finished while the lock was held"
    finally:
        stack.close()
        worker.join(timeout=60)
    assert not worker.is_alive(), "upgrade thread did not finish after release"
    assert errors == []
    assert _try_lock() is True
