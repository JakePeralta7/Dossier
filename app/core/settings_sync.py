"""Synchronous PostgreSQL reader/writer for settings/secrets (tools, sync seams).

Uses a short-lived sync SQLAlchemy connection against the same database URL.
Failures are coded and secret-free; values are validated through the complete
``Settings`` model and secrets decrypted with ``DOSSIER_SETTINGS_KEY``. The
refresher also performs the same one-time legacy import as the async service
so standalone tools/training-like sync consumers see migrated legacy values.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.pool import NullPool

from app.config import PERSISTED_FIELDS, PERSISTED_SECRET_FIELDS, Settings, settings
from app.core.settings_crypto import decrypt_secret, derive_fernet_key, encrypt_secret
from app.core.settings_errors import (
    SettingsStoreError,
    SettingsStoreUnavailableError,
)
from app.core.settings_legacy import gather_legacy_sources
from app.core.settings_runtime import (
    PersistedSnapshot,
    apply_snapshot_to_settings,
    filter_valid_legacy_values,
    remember_snapshot,
    serialize_persisted_values,
    validate_persisted_values,
)

logger = logging.getLogger("dossier.settings")

_SNAPSHOT_SQL = text(
    """
    SELECT s.revision,
           s.setup_completed_at,
           s.legacy_imported_at,
           s.updated_at,
           s.updated_by,
           COALESCE(
               (
                   SELECT jsonb_agg(
                       jsonb_build_object('key', v.key, 'value', v.value)
                       ORDER BY v.key
                   )
                   FROM settings_values v
               ),
               '[]'::jsonb
           ) AS values,
           COALESCE(
               (
                   SELECT jsonb_agg(
                       jsonb_build_object('key', sec.key, 'ciphertext', sec.ciphertext)
                       ORDER BY sec.key
                   )
                   FROM settings_secrets sec
               ),
               '[]'::jsonb
           ) AS secrets
    FROM settings_state s
    WHERE s.id = 1
    """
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


def _json_rows(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return []
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _read_snapshot_from_connection(connection: Any, cfg: Settings) -> PersistedSnapshot:
    row = connection.execute(_SNAPSHOT_SQL).first()
    if row is None:
        return PersistedSnapshot()
    raw_values = {
        str(item["key"]): _as_json_value(item.get("value"))
        for item in _json_rows(row[5])
        if "key" in item
    }
    raw_secrets = {
        str(item["key"]): str(item.get("ciphertext", ""))
        for item in _json_rows(row[6])
        if "key" in item
    }
    normalized = validate_persisted_values(
        {name: value for name, value in raw_values.items() if name in PERSISTED_FIELDS},
        base=cfg,
    )
    secret_keys: set[str] = set()
    secrets: dict[str, str] = {}
    secret_errors: dict[str, str] = {}
    for key, ciphertext in raw_secrets.items():
        if key not in PERSISTED_SECRET_FIELDS:
            continue
        secret_keys.add(key)
        try:
            plaintext = decrypt_secret(cfg.settings_key, ciphertext)
        except SettingsStoreError as exc:
            secret_errors[key] = exc.code
            continue
        if not plaintext:
            secret_errors[key] = "settings_secret_unreadable"
            continue
        secrets[key] = plaintext
    return PersistedSnapshot(
        revision=int(row[0]),
        values=normalized,
        secrets=secrets,
        secret_keys=frozenset(secret_keys),
        secret_errors=secret_errors,
        setup_completed_at=row[1],
        legacy_imported_at=row[2],
        updated_at=row[3],
        updated_by=row[4],
    )


def read_snapshot_sync(config: Settings | None = None) -> PersistedSnapshot:
    cfg = config or settings
    engine = create_engine(_sync_url(cfg.database_url), poolclass=NullPool)
    try:
        with engine.connect() as connection:
            return _read_snapshot_from_connection(connection, cfg)
    except SettingsStoreError:
        raise
    except SQLAlchemyError:
        raise SettingsStoreUnavailableError() from None
    finally:
        engine.dispose()


def _coerce_marker(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _import_legacy_sync_if_needed(cfg: Settings) -> None:
    """Idempotent sync one-time legacy import (shared by tools/sync seams)."""

    engine = create_engine(_sync_url(cfg.database_url), poolclass=NullPool)
    try:
        with engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO settings_state (id, revision) VALUES (1, 0) "
                    "ON CONFLICT (id) DO NOTHING"
                )
            )
            state_row = connection.execute(
                text(
                    "SELECT legacy_imported_at, setup_completed_at "
                    "FROM settings_state WHERE id = 1 FOR UPDATE"
                )
            ).one()
            if state_row[0] is not None:
                return
            existing_rows = connection.execute(
                text("SELECT key, value FROM settings_values ORDER BY key")
            ).all()
            existing_values = {
                str(row[0]): _as_json_value(row[1])
                for row in existing_rows
                if str(row[0]) in PERSISTED_FIELDS
            }
            existing_secret_rows = connection.execute(
                text("SELECT key FROM settings_secrets")
            ).all()
            existing_secrets = {str(row[0]) for row in existing_secret_rows}

            sources = gather_legacy_sources(cfg)
            candidates = {
                name: value
                for name, value in sources.values.items()
                if name in PERSISTED_FIELDS and name not in existing_values
            }
            accepted, invalid = filter_valid_legacy_values(
                candidates, base_values=existing_values, base=cfg
            )
            for name in invalid:
                logger.warning("legacy setting %s is invalid; skipped", name)
            new_secrets = {
                name: value
                for name, value in sources.secrets.items()
                if name in PERSISTED_SECRET_FIELDS and name not in existing_secrets and value
            }
            if new_secrets:
                try:
                    derive_fernet_key(cfg.settings_key)
                except SettingsStoreError as exc:
                    logger.warning(
                        "legacy settings import deferred: %s; legacy secret names: %s",
                        type(exc).__name__,
                        ", ".join(sorted(new_secrets)),
                    )
                    return

            for name, value in serialize_persisted_values(accepted).items():
                connection.execute(
                    text(
                        "INSERT INTO settings_values (key, value, updated_by) "
                        "VALUES (:key, CAST(:value AS jsonb), 'legacy-import') "
                        "ON CONFLICT (key) DO NOTHING"
                    ),
                    {"key": name, "value": json.dumps(value)},
                )
            for name, plaintext in new_secrets.items():
                ciphertext = encrypt_secret(cfg.settings_key, plaintext)
                connection.execute(
                    text(
                        "INSERT INTO settings_secrets (key, ciphertext, updated_by) "
                        "VALUES (:key, :ciphertext, 'legacy-import') "
                        "ON CONFLICT (key) DO NOTHING"
                    ),
                    {"key": name, "ciphertext": ciphertext},
                )
            marker = _coerce_marker(sources.setup_completed_at)
            if marker is not None and state_row[1] is None:
                connection.execute(
                    text(
                        "UPDATE settings_state SET setup_completed_at = :marker, "
                        "revision = revision + 1, updated_at = now(), "
                        "updated_by = 'legacy-import' WHERE id = 1"
                    ),
                    {"marker": marker},
                )
            connection.execute(
                text(
                    "UPDATE settings_state SET legacy_imported_at = :now, "
                    "revision = revision + 1, updated_at = now(), "
                    "updated_by = 'legacy-import' WHERE id = 1"
                ),
                {"now": datetime.now(UTC)},
            )
            for problem in sources.problems:
                logger.warning("legacy settings import: %s", problem)
            if accepted or new_secrets or marker is not None:
                logger.warning(
                    "imported legacy settings into PostgreSQL: settings=%s "
                    "secrets=%s setup_complete=%s",
                    ", ".join(sorted(accepted)) or "none",
                    ", ".join(sorted(new_secrets)) or "none",
                    str(marker is not None).lower(),
                )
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
