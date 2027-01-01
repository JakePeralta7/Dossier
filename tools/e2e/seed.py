"""Prepare the disposable Postgres database for the real-backend E2E journey.

Runs Alembic migrations, marks first-run setup complete and persists the
loopback OIDC provider settings (auth enabled, no client secret, public PKCE
client). The database URL defaults to the Compose test database documented in
AGENTS.md and is overridden by ``DOSSIER_TEST_DATABASE_URL``.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest
from quoin_devtools.pytest_helpers import require_destructive_database_url

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATABASE_URL = "postgresql+psycopg://dossier:devpassword@127.0.0.1:55433/dossier_test"
E2E_SETTINGS_KEY = "e2e-test-settings-key-0123456789abcdef0123456789"
DATABASE_URL_ENV = "DOSSIER_TEST_DATABASE_URL"
DESTRUCTIVE_OVERRIDE_ENV = "DOSSIER_TEST_ALLOW_DESTRUCTIVE"


def require_e2e_database_url(database_url: str) -> str:
    """Fail closed unless the URL targets a disposable ``*_test*`` database."""

    try:
        return require_destructive_database_url(
            DATABASE_URL_ENV,
            override_env=DESTRUCTIVE_OVERRIDE_ENV,
            match="contains",
            environ={
                DATABASE_URL_ENV: database_url,
                DESTRUCTIVE_OVERRIDE_ENV: os.environ.get(DESTRUCTIVE_OVERRIDE_ENV, ""),
            },
            missing_message=(
                "Cannot run the real-backend E2E journey: DOSSIER_TEST_DATABASE_URL is not set. "
                "Point it at a disposable PostgreSQL database whose name contains _test."
            ),
            error_context=(
                "the E2E seed runs Alembic migrations and overwrites persisted settings"
            ),
        )
    except pytest.UsageError as exc:
        raise ValueError(str(exc)) from None


def _configure_environment(database_url: str, config_dir: Path) -> None:
    os.environ["DOSSIER_DATABASE_URL"] = database_url
    os.environ["DOSSIER_MIGRATION_DATABASE_URL"] = database_url
    os.environ["DOSSIER_CONFIG_DIR"] = str(config_dir)
    os.environ.setdefault("DOSSIER_SETTINGS_KEY", E2E_SETTINGS_KEY)


def run_migrations(database_url: str) -> None:
    from alembic import command
    from alembic.config import Config

    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "alembic"))
    config.attributes["url"] = database_url
    command.upgrade(config, "head")


async def seed_settings(*, issuer: str, client_id: str, redirect_uri: str) -> None:
    from app.services.settings_store import SettingsStoreService
    from app.services.uow import open_uow

    async with open_uow() as uow:
        await SettingsStoreService(uow).update_settings(
            values={
                "oidc_enabled": True,
                "oidc_issuer_url": issuer,
                "oidc_client_id": client_id,
                "oidc_redirect_uri": redirect_uri,
                "oidc_allowed_groups": [],
                "cookie_secure": False,
            },
            setup_completed_at=datetime.now(UTC),
            actor="e2e-setup",
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--database-url",
        default=os.environ.get("DOSSIER_TEST_DATABASE_URL", DEFAULT_DATABASE_URL),
    )
    parser.add_argument("--issuer", required=True)
    parser.add_argument("--client-id", required=True)
    parser.add_argument("--redirect-uri", required=True)
    parser.add_argument("--config-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        database_url = require_e2e_database_url(args.database_url)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    args.config_dir.mkdir(parents=True, exist_ok=True)
    _configure_environment(database_url, args.config_dir)
    run_migrations(database_url)
    asyncio.run(
        seed_settings(
            issuer=args.issuer,
            client_id=args.client_id,
            redirect_uri=args.redirect_uri,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
