"""Synchronous PostgreSQL reader/writer for settings/secrets (tools, sync seams).

Uses a short-lived sync SQLAlchemy connection against the same database URL;
the SQL lives in ``app.repositories.settings_sync`` and the shared session
snapshot query in ``app.repositories.settings``. Failures are coded and
secret-free; values are validated through the complete ``Settings`` model and
secrets decrypted with ``DOSSIER_SETTINGS_KEY``. The refresher also performs
the same one-time legacy import (shared pure planner) as the async service so
standalone tools/training-like sync consumers see migrated legacy values.
"""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy.engine import Connection
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.pool import NullPool

from app.config import Settings, settings
from app.core.settings_crypto import encrypt_secret
from app.core.settings_errors import (
    SettingsStoreError,
    SettingsStoreUnavailableError,
)
from app.core.settings_import import (
    log_legacy_import_plan_warnings,
    log_legacy_import_problems,
    log_legacy_import_summary,
    plan_legacy_import,
)
from app.core.settings_legacy import gather_legacy_sources
from app.core.settings_runtime import (
    PersistedSnapshot,
    apply_snapshot_to_settings,
    assemble_snapshot,
    remember_snapshot,
)
from app.db.engine import create_sync_engine
from app.repositories.settings_sync import SettingsSyncRepository


def _sync_url(url: str) -> str:
    if url.startswith("postgresql+asyncpg://"):
        return "postgresql+psycopg://" + url.removeprefix("postgresql+asyncpg://")
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url.removeprefix("postgresql://")
    return url


def _read_snapshot_from_connection(connection: Connection, cfg: Settings) -> PersistedSnapshot:
    snapshot_row = SettingsSyncRepository(connection).read_snapshot()
    if snapshot_row is None:
        return PersistedSnapshot()
    return assemble_snapshot(
        cfg,
        values=snapshot_row.values,
        secrets=snapshot_row.secrets,
        revision=snapshot_row.revision,
        setup_completed_at=snapshot_row.setup_completed_at,
        legacy_imported_at=snapshot_row.legacy_imported_at,
        updated_at=snapshot_row.updated_at,
        updated_by=snapshot_row.updated_by,
    )


def read_snapshot_sync(config: Settings | None = None) -> PersistedSnapshot:
    cfg = config or settings
    engine = create_sync_engine(_sync_url(cfg.database_url), cfg, poolclass=NullPool)
    try:
        with engine.connect() as connection:
            return _read_snapshot_from_connection(connection, cfg)
    except SettingsStoreError:
        raise
    except SQLAlchemyError:
        raise SettingsStoreUnavailableError() from None
    finally:
        engine.dispose()


def _import_legacy_sync_if_needed(cfg: Settings) -> None:
    """Idempotent sync one-time legacy import (shared by tools/sync seams)."""

    engine = create_sync_engine(_sync_url(cfg.database_url), cfg, poolclass=NullPool)
    try:
        with engine.begin() as connection:
            repository = SettingsSyncRepository(connection)
            legacy_imported_at, setup_completed_at = repository.ensure_state_locked()
            if legacy_imported_at is not None:
                return
            sources = gather_legacy_sources(cfg)
            plan = plan_legacy_import(
                cfg,
                sources,
                existing_values=repository.list_values(),
                existing_secrets=repository.list_secret_keys(),
                setup_completed_at=setup_completed_at,
            )
            log_legacy_import_plan_warnings(plan)
            if plan.deferred_key_missing:
                return
            for name, value in plan.values.items():
                repository.upsert_value(name, value, actor="legacy-import")
            for name, plaintext in plan.secrets.items():
                ciphertext = encrypt_secret(cfg.settings_key, plaintext)
                repository.upsert_secret(name, ciphertext, actor="legacy-import")
            repository.finish_legacy_import(
                setup_completed_at=(
                    plan.setup_completed_at if plan.imported_setup_complete else None
                ),
                legacy_imported_at=datetime.now(UTC),
                actor="legacy-import",
            )
        log_legacy_import_problems(plan)
        log_legacy_import_summary(plan)
    except SettingsStoreError:
        raise
    except SQLAlchemyError:
        raise SettingsStoreUnavailableError() from None
    finally:
        engine.dispose()


def refresh_runtime_settings_sync(
    config: Settings | None = None,
    *,
    force: bool = True,
    ensure_legacy: bool = True,
) -> PersistedSnapshot:
    del force  # always reads the current committed snapshot
    cfg = config or settings
    if ensure_legacy:
        _import_legacy_sync_if_needed(cfg)
    snapshot = read_snapshot_sync(cfg)
    remember_snapshot(cfg, snapshot)
    apply_snapshot_to_settings(snapshot, cfg)
    return snapshot


__all__ = ["read_snapshot_sync", "refresh_runtime_settings_sync"]
