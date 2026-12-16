"""Queries for PostgreSQL settings, encrypted secrets and setup state."""

from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.models.settings import SettingsSecret, SettingsState, SettingsValue
from app.repositories.base import BaseRepository
from app.repositories.registry import register_repository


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
    "SettingsSecretRepository",
    "SettingsStateRepository",
    "SettingsValueRepository",
]
