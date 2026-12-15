"""Postgres-backed test harness.

The migration itself is under test: the session fixture runs ``alembic upgrade
head`` once against ``DOSSIER_TEST_DATABASE_URL``. Every test then runs inside an
outer transaction with a savepoint-bound AsyncSession, so no rows leak between
tests. SQLite is never used.
"""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
from collections.abc import AsyncIterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool

if TYPE_CHECKING:
    from httpx import AsyncClient

    from app.repositories.unit_of_work import UnitOfWork
    from tests.fakes import FakeJobQueue

# psycopg's async driver cannot use Windows' default ProactorEventLoop.
# pytest-asyncio's loop-factory hook avoids the deprecated event-loop policy.


def pytest_asyncio_loop_factories(
    config: object,
    item: object,  # noqa: ARG001
) -> dict[str, Any] | None:
    if sys.platform == "win32":
        return {"selector": asyncio.SelectorEventLoop}
    return {"default": asyncio.new_event_loop}


ROOT = Path(__file__).resolve().parents[1]
# The training package is deliberately not installed into the app environment;
# eval tests import it from the checkout instead. Nothing in app/ may import it.
TRAINING_ROOT = ROOT / "training"
if str(TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINING_ROOT))
# Default matches `docker compose exec api pytest`: the Compose network reaches
# Postgres as `postgres:5432`. Host runs must export
# DOSSIER_TEST_DATABASE_URL (127.0.0.1:55432 with compose.test.yaml).
TEST_DATABASE_URL = os.environ.get(
    "DOSSIER_TEST_DATABASE_URL",
    "postgresql+psycopg://dossier:devpassword@postgres:5432/dossier_test",
)

# Settings are instantiated at import time, so point every URL at the test
# database before any app module is imported.
os.environ["DOSSIER_TEST_DATABASE_URL"] = TEST_DATABASE_URL
os.environ["DOSSIER_DATABASE_URL"] = TEST_DATABASE_URL
os.environ["DOSSIER_MIGRATION_DATABASE_URL"] = TEST_DATABASE_URL
os.environ.setdefault("DOSSIER_ENV", "dev")

# The suite exercises a configured (post-setup) application: point the
# settings singleton at a completed config dir so the first-run gate lets
# requests through. Setup-mode tests repoint ``settings.config_dir`` at
# their own tmp dirs. The file carries only the completion marker - no
# S3 fields - so constructing ``Settings()`` elsewhere stays unaffected.
_TEST_CONFIG_DIR = Path(tempfile.gettempdir()) / "dossier-test-config"
_TEST_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
(_TEST_CONFIG_DIR / "settings.json").write_text(
    '{"schema_version": 1, "setup_completed_at": "2026-01-01T00:00:00Z"}\n',
    encoding="utf-8",
)
os.environ["DOSSIER_CONFIG_DIR"] = str(_TEST_CONFIG_DIR)


def alembic_config(url: str) -> Config:
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "migrations"))
    # env.py reads this override; tests never mutate process-wide settings.
    config.attributes["url"] = url
    return config


@pytest.fixture(scope="session", autouse=True)
def migrated_database() -> None:
    command.upgrade(alembic_config(TEST_DATABASE_URL), "head")


@pytest.fixture(scope="session")
async def engine() -> AsyncIterator[AsyncEngine]:
    engine = create_async_engine(TEST_DATABASE_URL, poolclass=NullPool)
    try:
        yield engine
    finally:
        await engine.dispose()


@pytest.fixture
async def session(engine: AsyncEngine) -> AsyncIterator[AsyncSession]:
    async with engine.connect() as connection:
        transaction = await connection.begin()
        async_session = AsyncSession(
            bind=connection,
            join_transaction_mode="create_savepoint",
            expire_on_commit=False,
            autoflush=False,
        )
        try:
            yield async_session
        finally:
            await async_session.close()
            await transaction.rollback()


@pytest.fixture
def factory(session: AsyncSession) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(
        bind=session.bind,
        expire_on_commit=False,
        autoflush=False,
        join_transaction_mode="create_savepoint",
    )


@pytest.fixture
def uow(session: AsyncSession):  # type: ignore[no-untyped-def]
    from app.repositories.unit_of_work import UnitOfWork

    return UnitOfWork(session)


@pytest.fixture
def queue() -> FakeJobQueue:
    from tests.fakes import FakeJobQueue

    return FakeJobQueue()


@pytest.fixture
def api_overrides() -> dict[Any, Any]:
    """Extra ``app.dependency_overrides`` a test module adds to ``client``.

    Modules override this fixture (it may request the module's own fixtures:
    ``uow``, ``queue``, its store/dirs) to register service providers; the
    shared ``client`` fixture applies them over the ``get_uow`` override and
    clears every override at teardown. Tests may still mutate
    ``app.dependency_overrides`` mid-test; teardown clears those too.
    """
    return {}


@pytest.fixture
async def client(uow: UnitOfWork, api_overrides: dict[Any, Any]) -> AsyncIterator[AsyncClient]:
    """ASGI client sharing the test UoW (the API service sees the rows)."""
    from httpx import ASGITransport, AsyncClient

    from app.api.deps import get_uow
    from app.main import app

    async def override_uow() -> AsyncIterator[UnitOfWork]:
        yield uow

    app.dependency_overrides[get_uow] = override_uow
    app.dependency_overrides.update(api_overrides)
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as http_client:
            yield http_client
    finally:
        app.dependency_overrides.clear()
