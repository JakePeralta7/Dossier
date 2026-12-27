"""Queries for PostgreSQL settings, encrypted secrets and setup state."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from sqlalchemy import select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.models.settings import SettingsSecret, SettingsState, SettingsValue
from app.repositories.base import BaseRepository
from app.repositories.registry import register_repository

SETTINGS_SNAPSHOT_SQL = text(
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


def json_rows(value: Any) -> list[dict[str, Any]]:
    """Normalize the JSONB row arrays returned by the snapshot query."""

    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except ValueError:
            return []
        value = parsed
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


@register_repository(SettingsState)
class SettingsStateRepository(BaseRepository[SettingsState]):
    model = SettingsState

    async def get_state(self) -> SettingsState | None:
        return await self.get(1)

    async def ensure_locked(self) -> SettingsState:
        """Return the singleton row locked FOR UPDATE, creating it if absent."""

        statement = pg_insert(SettingsState).values(id=1, revision=0).on_conflict_do_nothing()
        await self._session.execute(statement)
        stmt = select(SettingsState).where(SettingsState.id == 1).with_for_update()
        state = await self._session.scalar(stmt)
        if state is None:  # pragma: no cover - defensive (singleton seeded)
            state = SettingsState(id=1, revision=0)
            self._session.add(state)
            await self._session.flush()
        return state

    async def bump_revision(self, state: SettingsState) -> None:
        state.revision = int(state.revision) + 1
        await self._session.flush()

    async def read_snapshot(
        self,
    ) -> tuple[
        int,
        datetime | None,
        datetime | None,
        datetime | None,
        str | None,
        dict[str, Any],
        dict[str, str],
    ]:
        """Read state+values+secrets in ONE SQL statement (consistent snapshot)."""

        row = (await self._session.execute(SETTINGS_SNAPSHOT_SQL)).first()
        if row is None:
            return 0, None, None, None, None, {}, {}
        raw_values = {
            str(item["key"]): item.get("value") for item in json_rows(row[5]) if "key" in item
        }
        raw_secrets = {
            str(item["key"]): str(item.get("ciphertext", ""))
            for item in json_rows(row[6])
            if "key" in item
        }
        return int(row[0]), row[1], row[2], row[3], row[4], raw_values, raw_secrets


@register_repository(SettingsValue)
class SettingsValueRepository(BaseRepository[SettingsValue]):
    model = SettingsValue

    async def list_all(self) -> list[SettingsValue]:
        stmt = select(SettingsValue).order_by(SettingsValue.key)
        return list((await self._session.scalars(stmt)).all())

    async def upsert(self, key: str, value: Any, *, actor: str | None) -> SettingsValue:
        record = await self.get(key)
        if record is None:
            record = SettingsValue(key=key, value=value, updated_by=actor)
            self._session.add(record)
        else:
            record.value = value
            record.updated_by = actor
        await self._session.flush()
        return record

    async def remove(self, key: str) -> bool:
        record = await self.get(key)
        if record is None:
            return False
        await self.delete(record)
        return True


@register_repository(SettingsSecret)
class SettingsSecretRepository(BaseRepository[SettingsSecret]):
    model = SettingsSecret

    async def list_all(self) -> list[SettingsSecret]:
        stmt = select(SettingsSecret).order_by(SettingsSecret.key)
        return list((await self._session.scalars(stmt)).all())

    async def upsert(self, key: str, ciphertext: str, *, actor: str | None) -> SettingsSecret:
        record = await self.get(key)
        if record is None:
            record = SettingsSecret(key=key, ciphertext=ciphertext, updated_by=actor)
            self._session.add(record)
        else:
            record.ciphertext = ciphertext
            record.updated_by = actor
        await self._session.flush()
        return record

    async def remove(self, key: str) -> bool:
        record = await self.get(key)
        if record is None:
            return False
        await self.delete(record)
        return True


__all__ = [
    "SETTINGS_SNAPSHOT_SQL",
    "SettingsSecretRepository",
    "SettingsStateRepository",
    "SettingsValueRepository",
    "json_rows",
]
