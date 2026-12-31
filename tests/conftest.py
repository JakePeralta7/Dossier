"""Postgres-backed test harness.

The migration itself is under test: the session fixture runs ``alembic upgrade
head`` once against ``DOSSIER_TEST_DATABASE_URL``. Every test then runs inside an
outer transaction with a savepoint-bound AsyncSession, so no rows leak between
tests. The configured URL is validated by the shared quoin-devtools
destructive-database guard before any migration runs. SQLite is never used.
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
from quoin_devtools.pytest_helpers import require_destructive_database_url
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
    from tests.fakes import FakeJobQueue, FakeObjectStore

# psycopg's async driver cannot use Windows' default ProactorEventLoop.
# pytest-asyncio's loop-factory hook avoids the deprecated event-loop policy.


if sys.platform == "win32":
    # psycopg's async driver cannot use Windows' default Proactor loop; sync
    # TestClient portals create their loop outside pytest-asyncio, so select
    # the selector loop at process setup as well.
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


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
TEST_DATABASE_URL_ENV = "DOSSIER_TEST_DATABASE_URL"
DESTRUCTIVE_OVERRIDE_ENV = "DOSSIER_TEST_ALLOW_DESTRUCTIVE"
DEFAULT_TEST_DATABASE_URL = "postgresql+psycopg://dossier:devpassword@postgres:5432/dossier_test"
# Shared fail-closed guard: normalize the PostgreSQL URL and require a
# disposable database name containing `_test` (dossier_test, and the derived
# dossier_test_migrations database) unless DOSSIER_TEST_ALLOW_DESTRUCTIVE=1
# explicitly acknowledges destruction. Errors never echo credentials. The
# explicit mapping only exposes the two guard inputs, using the documented
# container default when the URL variable is unset (an empty value still fails).
_GUARD_ENV = {
    TEST_DATABASE_URL_ENV: os.environ.get(TEST_DATABASE_URL_ENV, DEFAULT_TEST_DATABASE_URL),
    DESTRUCTIVE_OVERRIDE_ENV: os.environ.get(DESTRUCTIVE_OVERRIDE_ENV, ""),
}
TEST_DATABASE_URL = require_destructive_database_url(
    TEST_DATABASE_URL_ENV,
    override_env=DESTRUCTIVE_OVERRIDE_ENV,
    match="contains",
    environ=_GUARD_ENV,
    missing_message=(
        "Cannot run tests: DOSSIER_TEST_DATABASE_URL is not set. "
        "Point it at an empty PostgreSQL database whose name contains _test."
    ),
    error_context="the test suite runs Alembic migrations and deletes settings rows",
)

# Settings are instantiated at import time, so point every URL at the test
# database before any app module is imported.
os.environ["DOSSIER_TEST_DATABASE_URL"] = TEST_DATABASE_URL
os.environ["DOSSIER_DATABASE_URL"] = TEST_DATABASE_URL
os.environ["DOSSIER_MIGRATION_DATABASE_URL"] = TEST_DATABASE_URL
os.environ.setdefault("DOSSIER_ENV", "dev")

# The suite exercises a configured (post-setup) application. The persisted
# state lives in PostgreSQL: the migrated test database is seeded once with a
# completed setup marker (and the legacy import marked done) so the first-run
# gate lets requests through. Setup-mode tests clear/restore that row in their
# own transaction or disposable-state fixture. ``DOSSIER_CONFIG_DIR`` still
# points at a tmp dir for the OIDC state-cookie signing key file.
_TEST_CONFIG_DIR = Path(tempfile.gettempdir()) / "dossier-test-config"
_TEST_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ["DOSSIER_CONFIG_DIR"] = str(_TEST_CONFIG_DIR)

# Test fixture setting key for encrypted persisted secrets (never a real key).
TEST_SETTINGS_KEY = "test-settings-key-0123456789abcdef0123456789abcdef"
os.environ.setdefault("DOSSIER_SETTINGS_KEY", TEST_SETTINGS_KEY)

# Data roots. The shipped Settings defaults are Compose volume mounts
# (`/data/...`); a bare host - the GitHub runner included - may have no
# writable `/data`, so every test writes under temp instead. Training reads
# these two roots from the environment (not the persisted Settings layer), so
# they are set here; the persisted Settings roots are isolated per test by the
# '_isolated_data_roots' fixture below.
_TEST_DATA_DIR = Path(tempfile.gettempdir()) / "dossier-test-data"
_TEST_DATA_DIR.mkdir(parents=True, exist_ok=True)
os.environ["DOSSIER_RUNS_DIR"] = str(_TEST_DATA_DIR / "runs")
os.environ["DOSSIER_TRAINING_SCRATCH_DIR"] = str(_TEST_DATA_DIR / "training-scratch")


def alembic_config(url: str) -> Config:
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "alembic"))
    # env.py reads this override; tests never mutate process-wide settings.
    config.attributes["url"] = url
    return config


def _seed_baseline_settings_row(url: str, *, setup_complete: bool, legacy_imported: bool) -> None:
    """Write the committed baseline settings_state row directly (sync helper)."""

    from sqlalchemy import create_engine, text
    from sqlalchemy.pool import NullPool

    engine = create_engine(url, poolclass=NullPool)
    try:
        with engine.begin() as connection:
            connection.execute(text("DELETE FROM settings_values"))
            connection.execute(text("DELETE FROM settings_secrets"))
            connection.execute(
                text(
                    "INSERT INTO settings_state (id, revision) VALUES (1, 0) "
                    "ON CONFLICT (id) DO NOTHING"
                )
            )
            connection.execute(
                text(
                    "UPDATE settings_state SET "
                    "setup_completed_at = CASE WHEN :complete THEN "
                    "'2026-01-01T00:00:00+00:00'::timestamptz ELSE NULL END, "
                    "legacy_imported_at = CASE WHEN :imported THEN "
                    "'2026-01-01T00:00:00+00:00'::timestamptz ELSE NULL END, "
                    "revision = revision + 1, updated_at = now() WHERE id = 1"
                ),
                {"complete": setup_complete, "imported": legacy_imported},
            )
    finally:
        engine.dispose()


@pytest.fixture(scope="session", autouse=True)
def migrated_database() -> None:
    command.upgrade(alembic_config(TEST_DATABASE_URL), "head")
    _seed_baseline_settings_row(TEST_DATABASE_URL, setup_complete=True, legacy_imported=True)


@pytest.fixture(autouse=True)
def _isolated_data_roots(
    _reset_runtime_settings_state: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Point every data root at this test's tmp directory.

    Code under test that falls back to a default must never touch the host's
    `/data` volume mounts: the live Settings roots are patched (model paths
    rebased with them), and the training worker's direct PostgreSQL reads fall
    back to the same tree only when the database has no persisted value. A test
    that pins a specific root still monkeypatches it itself and wins until its
    own teardown.
    """

    from app.config import MODEL_PATH_FIELDS, settings
    from tests.settings_support import apply_settings

    previous_models_dir = Path(settings.models_dir)
    roots = {
        "datasets_dir": tmp_path / "datasets_dir",
        "upload_dir": tmp_path / "upload_dir",
        "models_dir": tmp_path / "models_dir",
        "exports_dir": tmp_path / "exports_dir",
        "resources_dir": tmp_path / "resources_dir",
        "storage_cache_dir": tmp_path / "storage_cache_dir",
    }
    model_paths: dict[str, Path] = {}
    for name in MODEL_PATH_FIELDS:
        value = getattr(settings, name)
        if value is None:
            continue
        path = Path(value)
        if path.is_relative_to(previous_models_dir):
            model_paths[name] = roots["models_dir"] / path.relative_to(previous_models_dir)
    # One validated snapshot through the app's applier, not field monkeypatches.
    apply_settings(monkeypatch, **roots, **model_paths)

    # The training worker resolves datasets/models straight from PostgreSQL
    # (its own env has no app Settings), so the Settings patch cannot reach it.
    # Keep persisted values when the store has them; otherwise fall back to
    # this test's temp roots instead of the /data defaults.
    import dossier_training.storage as training_storage

    read_persisted_value = training_storage.read_persisted_value

    def isolated_read(key: str) -> object:
        value = read_persisted_value(key)
        if value is None and key in ("datasets_dir", "models_dir"):
            return str(roots[key])
        return value

    monkeypatch.setattr(training_storage, "read_persisted_value", isolated_read)


@pytest.fixture(autouse=True)
def _reset_runtime_settings_state() -> Any:
    from app.core.settings_runtime import reset_runtime_settings_state

    reset_runtime_settings_state()
    yield
    reset_runtime_settings_state()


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
def fake_store() -> FakeObjectStore:
    """Fresh in-memory object store per test for API/service override wiring."""
    from tests.fakes import FakeObjectStore

    return FakeObjectStore()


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
