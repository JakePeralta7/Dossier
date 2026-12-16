"""PostgreSQL-backed runtime settings, encrypted secrets and setup state.

Transport-free service: the API setup routes, settings middleware, worker
tasks and Task 12 settings API share this seam. All writes run under the
singleton state-row row lock with a global monotonic revision; secrets are
encrypted before storage and never logged in plaintext. Legacy
settings.json/secret-file/env values are imported once atomically when the
store lacks values and the import marker is unset.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from app.config import PERSISTED_FIELDS, PERSISTED_SECRET_FIELDS, Settings, settings
from app.core.settings_crypto import decrypt_secret, derive_fernet_key, encrypt_secret
from app.core.settings_errors import (
    SettingsConflictError,
    SettingsKeyMissingError,
    SettingsStoreError,
    SettingsValidationError,
)
from app.core.settings_legacy import gather_legacy_sources
from app.core.settings_runtime import (
    PersistedSnapshot,
    apply_snapshot_to_settings,
    cached_snapshot_for,
    filter_valid_legacy_values,
    legacy_import_attempted,
    mark_legacy_import_attempted,
    remember_snapshot,
    serialize_persisted_values,
    validate_persisted_values,
)
from app.repositories.settings import (
    SettingsSecretRepository,
    SettingsStateRepository,
    SettingsValueRepository,
)
from app.services.base import BaseService
from app.services.uow import open_uow

logger = logging.getLogger("dossier.settings")

_UNSET = object()


@dataclass(frozen=True, slots=True)
class LegacyImportResult:
    already_imported: bool = False
    imported_settings: tuple[str, ...] = ()
    imported_secrets: tuple[str, ...] = ()
    imported_setup_complete: bool = False
    skipped_existing: tuple[str, ...] = ()
    deferred_key_missing: bool = False
    deferred_secrets: tuple[str, ...] = ()
    problems: tuple[str, ...] = ()


def _coerce_datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise SettingsValidationError({"setup_completed_at": "invalid value"})
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            raise SettingsValidationError({"setup_completed_at": "invalid value"}) from None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC)
    raise SettingsValidationError({"setup_completed_at": "invalid value"})


class SettingsStoreService(BaseService):
    def __init__(self, uow: Any, *, config: Settings | None = None) -> None:
        super().__init__(uow)
        self._config = config or settings

    def _build_snapshot(
        self,
        *,
        revision: int,
        setup_completed_at: Any,
        legacy_imported_at: Any,
        updated_at: Any,
        updated_by: Any,
        raw_values: Mapping[str, Any],
        raw_secrets: Mapping[str, str],
    ) -> PersistedSnapshot:
        config = self._config
        filtered_values = {
            name: raw_values[name] for name in raw_values if name in PERSISTED_FIELDS
        }
        normalized = validate_persisted_values(filtered_values, base=config)
        secret_keys: set[str] = set()
        secrets: dict[str, str] = {}
        secret_errors: dict[str, str] = {}
        for key, ciphertext in raw_secrets.items():
            if key not in PERSISTED_SECRET_FIELDS:
                continue
            secret_keys.add(key)
            try:
                plaintext = decrypt_secret(config.settings_key, ciphertext)
            except SettingsStoreError as exc:
                secret_errors[key] = exc.code
                continue
            if not plaintext:
                secret_errors[key] = "settings_secret_unreadable"
                continue
            secrets[key] = plaintext
        return PersistedSnapshot(
            revision=revision,
            values=normalized,
            secrets=secrets,
            secret_keys=frozenset(secret_keys),
            secret_errors=secret_errors,
            setup_completed_at=setup_completed_at,
            legacy_imported_at=legacy_imported_at,
            updated_at=updated_at,
            updated_by=updated_by,
        )

    async def _release_read_phase(self) -> None:
        """End an autobegun read transaction when not inside a caller unit."""

        with suppress(RuntimeError):
            await self._uow.end_read_transaction()

    async def current_snapshot(
        self,
        config: Settings | None = None,
        *,
        force: bool = False,
    ) -> PersistedSnapshot:
        if config is not None:
            self._config = config
        cfg = self._config
        state_repo = self._uow.repo(SettingsStateRepository)
        if not force:
            cached = cached_snapshot_for(cfg)
            if cached is not None:
                state = await state_repo.get_state()
                revision = int(state.revision) if state is not None else 0
                marker = state.setup_completed_at if state is not None else None
                legacy = state.legacy_imported_at if state is not None else None
                if (
                    cached.revision == revision
                    and cached.setup_completed_at == marker
                    and cached.legacy_imported_at == legacy
                ):
                    return cached
        (
            revision,
            setup_completed_at,
            legacy_imported_at,
            updated_at,
            updated_by,
            raw_values,
            raw_secrets,
        ) = await state_repo.read_snapshot()
        snapshot = self._build_snapshot(
            revision=revision,
            setup_completed_at=setup_completed_at,
            legacy_imported_at=legacy_imported_at,
            updated_at=updated_at,
            updated_by=updated_by,
            raw_values=raw_values,
            raw_secrets=raw_secrets,
        )
        remember_snapshot(cfg, snapshot)
        return snapshot

    async def import_legacy_if_needed(
        self,
        config: Settings | None = None,
        *,
        actor: str = "legacy-import",
        apply_after: bool = True,
    ) -> LegacyImportResult:
        """Atomically import legacy sources once when the store lacks values."""

        if config is not None:
            self._config = config
        cfg = self._config
        problems: list[str] = []
        async with self._uow.transaction():
            state_repo = self._uow.repo(SettingsStateRepository)
            values_repo = self._uow.repo(SettingsValueRepository)
            secrets_repo = self._uow.repo(SettingsSecretRepository)
            state = await state_repo.ensure_locked()
            if state.legacy_imported_at is not None:
                return LegacyImportResult(already_imported=True)
            existing_values = {row.key: row.value for row in await values_repo.list_all()}
            existing_secrets = {row.key for row in await secrets_repo.list_all()}

            sources = gather_legacy_sources(cfg)
            problems.extend(sources.problems)

            candidate_values: dict[str, Any] = {}
            skipped_existing: list[str] = []
            for name in sorted(sources.values):
                if name in existing_values:
                    skipped_existing.append(name)
                    continue
                if name in PERSISTED_FIELDS:
                    candidate_values[name] = sources.values[name]
            new_values, invalid_names = filter_valid_legacy_values(
                candidate_values,
                base_values=existing_values,
                base=cfg,
            )
            for name in invalid_names:
                problems.append(f"legacy setting {name} is invalid")
                logger.warning("legacy setting %s is invalid; skipped", name)
            imported_values = sorted(new_values)
            skipped: list[str] = list(skipped_existing)

            new_secrets: dict[str, str] = {}
            imported_secrets: list[str] = []
            for name in sorted(sources.secrets):
                if name in existing_secrets:
                    skipped.append(name)
                    continue
                value = sources.secrets[name]
                if value:
                    new_secrets[name] = value
                    imported_secrets.append(name)

            if new_secrets:
                try:
                    derive_fernet_key(cfg.settings_key)
                except SettingsStoreError as exc:
                    logger.warning(
                        "legacy settings import deferred: %s; legacy secret names: %s",
                        type(exc).__name__,
                        ", ".join(sorted(new_secrets)),
                    )
                    return LegacyImportResult(
                        deferred_key_missing=True,
                        deferred_secrets=tuple(sorted(new_secrets)),
                        problems=tuple(problems),
                    )

            marker: datetime | None = None
            imported_marker = False
            if sources.setup_completed_at and state.setup_completed_at is None:
                try:
                    marker = _coerce_datetime(sources.setup_completed_at)
                except SettingsValidationError:
                    problems.append("legacy setup_completed_at is invalid")
                    logger.warning("legacy setup_completed_at is invalid; skipped")
                else:
                    state.setup_completed_at = marker
                    imported_marker = True
            elif sources.setup_completed_at and state.setup_completed_at is not None:
                skipped.append("setup_completed_at")

            for name, value in serialize_persisted_values(new_values).items():
                await values_repo.upsert(name, value, actor=actor)
            for name, plaintext in new_secrets.items():
                ciphertext = encrypt_secret(cfg.settings_key, plaintext)
                await secrets_repo.upsert(name, ciphertext, actor=actor)

            now = datetime.now(UTC)
            state.legacy_imported_at = now
            state.updated_by = actor
            state.updated_at = now
            await state_repo.bump_revision(state)

        for problem in problems:
            logger.warning("legacy settings import: %s", problem)
        if imported_values or imported_secrets or imported_marker:
            logger.warning(
                "imported legacy settings into PostgreSQL: settings=%s secrets=%s setup_complete=%s",
                ", ".join(sorted(imported_values)) or "none",
                ", ".join(sorted(imported_secrets)) or "none",
                str(imported_marker).lower(),
            )
        result = LegacyImportResult(
            imported_settings=tuple(sorted(imported_values)),
            imported_secrets=tuple(sorted(imported_secrets)),
            imported_setup_complete=imported_marker,
            skipped_existing=tuple(sorted(set(skipped))),
            problems=tuple(problems),
        )
        if apply_after:
            await self.refresh_live(cfg, ensure_legacy=False, force=True)
            await self._release_read_phase()
        return result

    async def refresh_live(
        self,
        config: Settings | None = None,
        *,
        ensure_legacy: bool = True,
        force: bool = False,
    ) -> PersistedSnapshot:
        """Load current store state, apply overlay to the live Settings."""

        if config is not None:
            self._config = config
        cfg = self._config
        if ensure_legacy and not legacy_import_attempted():
            result = await self.import_legacy_if_needed(cfg, apply_after=False)
            if result.already_imported or not result.deferred_key_missing:
                mark_legacy_import_attempted()
        snapshot = await self.current_snapshot(cfg, force=force)
        apply_snapshot_to_settings(snapshot, cfg)
        return snapshot

    async def update_settings(
        self,
        *,
        values: Mapping[str, Any] | None = None,
        secrets: Mapping[str, str | None] | None = None,
        setup_completed_at: Any = _UNSET,
        actor: str | None = None,
        expected_revision: int | None = None,
        config: Settings | None = None,
    ) -> PersistedSnapshot:
        """Atomically validate and persist settings/secrets/setup marker.

        Secret semantics: omitted/blank keeps, None clears, non-empty replaces.
        Bumps the global revision and refreshes the live snapshot afterwards.
        """

        if config is not None:
            self._config = config
        cfg = self._config
        secret_updates: dict[str, str | None] = {}
        if secrets:
            unknown = sorted(set(secrets) - PERSISTED_SECRET_FIELDS)
            if unknown:
                raise SettingsValidationError({name: "unknown secret" for name in unknown})
            for name, value in secrets.items():
                if value is None:
                    secret_updates[name] = None
                elif isinstance(value, str):
                    text = value.strip()
                    if text:
                        secret_updates[name] = text
                else:
                    raise SettingsValidationError({name: "must be a string or null"})
        ciphertexts = {
            name: encrypt_secret(cfg.settings_key, value)
            for name, value in secret_updates.items()
            if value is not None
        }
        marker_value: datetime | None | object = _UNSET
        if setup_completed_at is not _UNSET:
            marker_value = (
                None if setup_completed_at is None else _coerce_datetime(setup_completed_at)
            )
        async with self._uow.transaction():
            state_repo = self._uow.repo(SettingsStateRepository)
            values_repo = self._uow.repo(SettingsValueRepository)
            secrets_repo = self._uow.repo(SettingsSecretRepository)
            state = await state_repo.ensure_locked()
            if expected_revision is not None and int(state.revision) != expected_revision:
                raise SettingsConflictError()
            normalized_values: dict[str, Any] = {}
            if values is not None:
                existing_rows = await values_repo.list_all()
                existing_values = {
                    row.key: row.value for row in existing_rows if row.key in PERSISTED_FIELDS
                }
                normalized_values = validate_persisted_values(
                    values, base_values=existing_values, base=cfg
                )
            for name, value in serialize_persisted_values(normalized_values).items():
                await values_repo.upsert(name, value, actor=actor)
            for name, value in secret_updates.items():
                if value is None:
                    await secrets_repo.remove(name)
                else:
                    await secrets_repo.upsert(name, ciphertexts[name], actor=actor)
            if marker_value is not _UNSET:
                state.setup_completed_at = marker_value  # type: ignore[assignment]
            now = datetime.now(UTC)
            state.updated_by = actor
            state.updated_at = now
            await state_repo.bump_revision(state)
        snapshot = await self.refresh_live(cfg, ensure_legacy=False, force=True)
        await self._release_read_phase()
        return snapshot

    async def set_setup_completed(
        self,
        completed_at: datetime | str | None,
        *,
        actor: str = "setup",
    ) -> PersistedSnapshot:
        return await self.update_settings(
            setup_completed_at=completed_at,
            actor=actor,
        )


async def refresh_runtime_settings_async(
    config: Settings | None = None,
    *,
    ensure_legacy: bool = True,
    force: bool = False,
) -> PersistedSnapshot:
    cfg = config or settings
    async with open_uow() as uow:
        return await SettingsStoreService(uow, config=cfg).refresh_live(
            cfg, ensure_legacy=ensure_legacy, force=force
        )


async def initialize_settings_store(config: Settings | None = None) -> PersistedSnapshot:
    """Startup helper: one-time legacy import + live snapshot refresh."""

    return await refresh_runtime_settings_async(config, ensure_legacy=True, force=True)


__all__ = [
    "LegacyImportResult",
    "SettingsKeyMissingError",
    "SettingsStoreService",
    "initialize_settings_store",
    "refresh_runtime_settings_async",
]
