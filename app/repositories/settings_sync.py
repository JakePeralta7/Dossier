"""Synchronous PostgreSQL access for the settings sync seam (tools, sync loaders).

Mirrors the async settings repositories on a short-lived synchronous
connection: snapshot read and legacy-import locking/writes only. The
orchestration and validation live in ``app.core.settings_sync`` and
``app.core.settings_import``; this module owns the SQL.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import Connection

from app.repositories.settings import SETTINGS_SNAPSHOT_SQL, json_rows


def _decode_json_value(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


@dataclass(frozen=True, slots=True)
class SyncSettingsSnapshot:
    revision: int
    setup_completed_at: datetime | None
    legacy_imported_at: datetime | None
    updated_at: datetime | None
    updated_by: str | None
    values: dict[str, Any]
    secrets: dict[str, str]


class SettingsSyncRepository:
    """Synchronous SQL for the settings snapshot and one-time legacy import."""

    def __init__(self, connection: Connection) -> None:
        self._connection = connection

    def read_snapshot(self) -> SyncSettingsSnapshot | None:
        row = self._connection.execute(SETTINGS_SNAPSHOT_SQL).first()
        if row is None:
            return None
        raw_values = {
            str(item["key"]): _decode_json_value(item.get("value"))
            for item in json_rows(row[5])
            if "key" in item
        }
        raw_secrets = {
            str(item["key"]): str(item.get("ciphertext", ""))
            for item in json_rows(row[6])
            if "key" in item
        }
        return SyncSettingsSnapshot(
            revision=int(row[0]),
            setup_completed_at=row[1],
            legacy_imported_at=row[2],
            updated_at=row[3],
            updated_by=row[4],
            values=raw_values,
            secrets=raw_secrets,
        )

    def ensure_state_locked(self) -> tuple[datetime | None, datetime | None]:
        """Return ``(legacy_imported_at, setup_completed_at)`` under a row lock."""

        self._connection.execute(
            text(
                "INSERT INTO settings_state (id, revision) VALUES (1, 0) "
                "ON CONFLICT (id) DO NOTHING"
            )
        )
        row = self._connection.execute(
            text(
                "SELECT legacy_imported_at, setup_completed_at "
                "FROM settings_state WHERE id = 1 FOR UPDATE"
            )
        ).one()
        return row[0], row[1]

    def list_values(self) -> dict[str, Any]:
        rows = self._connection.execute(
            text("SELECT key, value FROM settings_values ORDER BY key")
        ).all()
        return {str(row[0]): _decode_json_value(row[1]) for row in rows}

    def list_secret_keys(self) -> set[str]:
        rows = self._connection.execute(text("SELECT key FROM settings_secrets")).all()
        return {str(row[0]) for row in rows}

    def upsert_value(self, key: str, value: Any, *, actor: str) -> None:
        self._connection.execute(
            text(
                "INSERT INTO settings_values (key, value, updated_by) "
                "VALUES (:key, CAST(:value AS jsonb), :actor) "
                "ON CONFLICT (key) DO NOTHING"
            ),
            {"key": key, "value": json.dumps(value), "actor": actor},
        )

    def upsert_secret(self, key: str, ciphertext: str, *, actor: str) -> None:
        self._connection.execute(
            text(
                "INSERT INTO settings_secrets (key, ciphertext, updated_by) "
                "VALUES (:key, :ciphertext, :actor) "
                "ON CONFLICT (key) DO NOTHING"
            ),
            {"key": key, "ciphertext": ciphertext, "actor": actor},
        )

    def finish_legacy_import(
        self,
        *,
        setup_completed_at: datetime | None,
        legacy_imported_at: datetime,
        actor: str,
    ) -> None:
        """Set the legacy marker (and optional setup marker) with one revision bump."""

        self._connection.execute(
            text(
                "UPDATE settings_state SET "
                "setup_completed_at = COALESCE(CAST(:marker AS timestamptz), setup_completed_at), "
                "legacy_imported_at = :now, revision = revision + 1, "
                "updated_at = now(), updated_by = :actor WHERE id = 1"
            ),
            {"marker": setup_completed_at, "now": legacy_imported_at, "actor": actor},
        )


__all__ = ["SettingsSyncRepository", "SyncSettingsSnapshot"]
