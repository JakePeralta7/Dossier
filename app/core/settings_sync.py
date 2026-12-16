"""Synchronous PostgreSQL reader for settings/secrets (tools, sync seams).

Uses a short-lived sync SQLAlchemy connection against the same database URL.
Failures are coded and secret-free; values are validated through ``Settings``
and secrets decrypted with ``DOSSIER_SETTINGS_KEY``.
"""

from __future__ import annotations

import json
from typing import Any

from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.pool import NullPool

from app.config import PERSISTED_FIELDS, PERSISTED_SECRET_FIELDS, Settings, settings
from app.core.settings_crypto import decrypt_secret
from app.core.settings_errors import SettingsStoreError, SettingsStoreUnavailableError
from app.core.settings_runtime import (
    PersistedSnapshot,
    apply_snapshot_to_settings,
    remember_snapshot,
    validate_persisted_values,
)


def _sync_url(url: str) -> str:
    if url.startswith("postgresql+asyncpg://"):
        return "postgresql+psycopg://" + url.removeprefix("postgresql+asyncpg://")
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url.removeprefix("postgresql://")
    return url


def _as_json_value(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def read_snapshot_sync(config: Settings | None = None) -> PersistedSnapshot:
    cfg = config or settings
    engine = create_engine(_sync_url(cfg.database_url), poolclass=NullPool)
    try:
        with engine.connect() as connection:
            state_row = connection.execute(
                text(
                    "SELECT revision, setup_completed_at, legacy_imported_at "
                    "FROM settings_state WHERE id = 1"
                )
            ).first()
            value_rows = connection.execute(
                text("SELECT key, value FROM settings_values ORDER BY key")
            ).all()
            secret_rows = connection.execute(
                text("SELECT key, ciphertext FROM settings_secrets ORDER BY key")
            ).all()
    except SQLAlchemyError:
        raise SettingsStoreUnavailableError() from None
    finally:
        engine.dispose()

    raw_values = {
        str(row[0]): _as_json_value(row[1]) for row in value_rows if str(row[0]) in PERSISTED_FIELDS
    }
    normalized = validate_persisted_values(raw_values)
    secret_keys: set[str] = set()
    secrets: dict[str, str] = {}
    secret_errors: dict[str, str] = {}
    for row in secret_rows:
        key = str(row[0])
        if key not in PERSISTED_SECRET_FIELDS:
            continue
        secret_keys.add(key)
        try:
            plaintext = decrypt_secret(cfg.settings_key, str(row[1]))
        except SettingsStoreError as exc:
            secret_errors[key] = exc.code
            continue
        if not plaintext:
            secret_errors[key] = "settings_secret_unreadable"
            continue
        secrets[key] = plaintext
    return PersistedSnapshot(
        revision=int(state_row[0]) if state_row is not None else 0,
        values=normalized,
        secrets=secrets,
        secret_keys=frozenset(secret_keys),
        secret_errors=secret_errors,
        setup_completed_at=state_row[1] if state_row is not None else None,
        legacy_imported_at=state_row[2] if state_row is not None else None,
    )


def refresh_runtime_settings_sync(
    config: Settings | None = None,
    *,
    force: bool = True,
) -> PersistedSnapshot:
    del force  # always reads the current committed snapshot
    cfg = config or settings
    snapshot = read_snapshot_sync(cfg)
    remember_snapshot(cfg, snapshot)
    apply_snapshot_to_settings(snapshot, cfg)
    return snapshot


__all__ = ["read_snapshot_sync", "refresh_runtime_settings_sync"]
