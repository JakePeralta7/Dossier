"""Process-local snapshot of persisted settings, applied to ``Settings``.

PostgreSQL is the source of truth. Async request/task loaders read the store
through a unit of work, decrypt secrets, validate values through the existing
``Settings`` validators and apply the overlay to the module ``settings`
singleton (and optionally a passed ``Settings`` instance). Sync loaders
(tools, storage factories, training) read the same tables through
``app.core.settings_sync``.

Nothing here logs secret values, ciphertexts or key material.
"""

from __future__ import annotations

import hashlib
import re
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import SecretStr, ValidationError

from app.config import (
    PERSISTED_FIELDS,
    PERSISTED_SECRET_FIELDS,
    Settings,
    settings,
)
from app.core.settings_errors import SettingsValidationError


@dataclass(frozen=True, slots=True)
class PersistedSnapshot:
    revision: int = 0
    values: Mapping[str, Any] = field(default_factory=dict)
    secrets: Mapping[str, str] = field(default_factory=dict)
    secret_keys: frozenset[str] = frozenset()
    secret_errors: Mapping[str, str] = field(default_factory=dict)
    setup_completed_at: datetime | None = None
    legacy_imported_at: datetime | None = None

    @property
    def setup_complete(self) -> bool:
        return self.setup_completed_at is not None


_cache_lock = threading.RLock()
_cached_snapshot: PersistedSnapshot | None = None
_cached_identity: tuple[str, str] | None = None
_legacy_import_attempted = False


def settings_key_fingerprint(value: Any) -> str:
    from app.core.settings_crypto import settings_key_fingerprint as _fp

    return _fp(value)


def cache_identity(config: Settings) -> tuple[str, str]:
    key = getattr(config, "settings_key", SecretStr(""))
    return (str(config.database_url), settings_key_fingerprint(key))


def cached_snapshot_for(config: Settings) -> PersistedSnapshot | None:
    with _cache_lock:
        if _cached_identity == cache_identity(config):
            return _cached_snapshot
        return None


def cache_is_initialized_for(config: Settings) -> bool:
    with _cache_lock:
        return _cached_identity == cache_identity(config)


def remember_snapshot(config: Settings, snapshot: PersistedSnapshot) -> None:
    global _cached_snapshot, _cached_identity
    with _cache_lock:
        _cached_identity = cache_identity(config)
        _cached_snapshot = snapshot


def legacy_import_attempted() -> bool:
    with _cache_lock:
        return _legacy_import_attempted


def mark_legacy_import_attempted() -> None:
    global _legacy_import_attempted
    with _cache_lock:
        _legacy_import_attempted = True


def _default_for(name: str) -> Any:
    field_info = Settings.model_fields.get(name)
    if field_info is None:
        return None
    value = field_info.get_default(call_default_factory=True)
    if isinstance(value, (dict, list, set)):
        return value.copy() if hasattr(value, "copy") else value
    return value


def validate_persisted_values(values: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a partial runtime-settings mapping through ``Settings``.

    Unknown keys and invalid values are rejected before any write, with
    field-keyed errors that never carry the submitted value.
    """

    if not isinstance(values, Mapping):
        raise SettingsValidationError({"_settings": "must be a mapping"})
    unknown = sorted(set(values) - PERSISTED_FIELDS)
    if unknown:
        raise SettingsValidationError({name: "unknown setting" for name in unknown})
    if not values:
        return {}
    try:
        validated = Settings(_env_file=None, **dict(values))
    except ValidationError as exc:
        fields: dict[str, str] = {}
        for error in exc.errors():
            loc_parts = [str(part) for part in error.get("loc", ())]
            error_type = str(error.get("type", "invalid"))
            if loc_parts:
                loc = ".".join(loc_parts)
                fields.setdefault(loc, f"invalid value ({error_type})")
                continue
            message = str(error.get("msg", ""))
            matched = sorted(
                {
                    match.lower()
                    for match in re.findall(r"DOSSIER_([A-Z0-9_]+)", message)
                    if match.lower() in PERSISTED_FIELDS
                }
            )
            for field_name in matched or ["settings"]:
                fields.setdefault(field_name, f"invalid value ({error_type})")
        raise SettingsValidationError(fields) from None
    normalized: dict[str, Any] = {}
    for name in sorted(values):
        value = getattr(validated, name)
        if isinstance(value, list):
            value = list(value)
        normalized[name] = value
    return normalized


def serialize_persisted_values(values: Mapping[str, Any]) -> dict[str, Any]:
    """Convert validated runtime values to JSON-safe PostgreSQL values.

    Path fields serialize as strings; lists/scalars remain JSON-native. Numbers,
    booleans, strings and nullable values are unchanged.
    """

    serialized: dict[str, Any] = {}
    for name in sorted(values):
        value = values[name]
        if isinstance(value, Path):
            serialized[name] = str(value)
        elif isinstance(value, list):
            serialized[name] = [str(item) if isinstance(item, Path) else item for item in value]
        else:
            serialized[name] = value
    return serialized


def apply_snapshot_to_settings(
    snapshot: PersistedSnapshot,
    target: Settings | None = None,
) -> Settings:
    """Apply the persisted overlay onto ``target`` (default module singleton)."""

    destination = target if target is not None else settings
    with _cache_lock:
        applied: set[str] = destination._persisted_applied_fields
        for name in sorted(PERSISTED_FIELDS):
            if name in snapshot.values:
                value = snapshot.values[name]
                if isinstance(value, list):
                    value = list(value)
                setattr(destination, name, value)
                applied.add(name)
            elif name in applied:
                setattr(destination, name, _default_for(name))
                applied.discard(name)
        for name in sorted(PERSISTED_SECRET_FIELDS):
            if name in snapshot.secrets:
                setattr(destination, name, SecretStr(snapshot.secrets[name]))
                applied.add(name)
            elif name in snapshot.secret_errors:
                # Fail closed: never leave a stale/plaintext value in memory.
                setattr(destination, name, SecretStr(""))
                applied.add(name)
            elif name in applied:
                setattr(destination, name, SecretStr(""))
                applied.discard(name)
        destination._persisted_secret_errors = {
            name: snapshot.secret_errors[name]
            for name in PERSISTED_SECRET_FIELDS
            if name in snapshot.secret_errors
        }
        destination._persisted_secret_keys = frozenset(snapshot.secret_keys)
        destination._persisted_setup_completed_at = snapshot.setup_completed_at
    remember_snapshot(destination, snapshot)
    return destination


def reset_runtime_settings_state() -> None:
    """Reset process caches/applied overlay (test isolation, restarts)."""

    global _cached_snapshot, _cached_identity, _legacy_import_attempted
    with _cache_lock:
        applied = settings._persisted_applied_fields
        for name in sorted(applied):
            if name in PERSISTED_FIELDS:
                setattr(settings, name, _default_for(name))
            elif name in PERSISTED_SECRET_FIELDS:
                setattr(settings, name, SecretStr(""))
        applied.clear()
        settings._persisted_secret_errors = {}
        settings._persisted_secret_keys = frozenset()
        settings._persisted_setup_completed_at = None
        _cached_snapshot = None
        _cached_identity = None
        _legacy_import_attempted = False


def cache_key_opaque(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


__all__ = [
    "PersistedSnapshot",
    "apply_snapshot_to_settings",
    "cache_identity",
    "cache_is_initialized_for",
    "cached_snapshot_for",
    "legacy_import_attempted",
    "mark_legacy_import_attempted",
    "remember_snapshot",
    "reset_runtime_settings_state",
    "serialize_persisted_values",
    "validate_persisted_values",
]
