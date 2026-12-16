"""Process-local snapshot of persisted settings, applied to ``Settings``.

PostgreSQL is the source of truth. Async request/task loaders read the store
through a unit of work, decrypt secrets, validate values through the complete
``Settings`` model's validators and apply the overlay to the module
``settings`` singleton (and optionally a passed ``Settings`` instance). Sync
loaders (tools, storage factories, training) read the same tables through
``app.core.settings_sync``.

Precedence is explicit init kwargs > persisted PostgreSQL values > defaults.
The effective model is reconstructed through normal Settings validation so
model-path defaults rebase on ``models_dir`` and clearing restores defaults.
Nothing here logs secret values, ciphertexts or key material.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import SecretStr, ValidationError

from app.config import (
    BOOTSTRAP_ONLY_FIELDS,
    MODEL_PATH_FIELDS,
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
    updated_at: datetime | None = None
    updated_by: str | None = None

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


def _validation_fields(exc: ValidationError) -> dict[str, str]:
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
    return fields


def _build_settings(
    persisted_values: Mapping[str, Any],
    *,
    template: Settings,
    explicit_fields: frozenset[str],
    secrets: Mapping[str, str] | None,
) -> Settings:
    kwargs: dict[str, Any] = {}
    for name in sorted(BOOTSTRAP_ONLY_FIELDS):
        kwargs[name] = getattr(template, name)
    for name in sorted(PERSISTED_FIELDS):
        if name in explicit_fields:
            kwargs[name] = getattr(template, name)
        elif name in persisted_values:
            kwargs[name] = persisted_values[name]
    for name in sorted(PERSISTED_SECRET_FIELDS):
        if name in explicit_fields:
            kwargs[name] = getattr(template, name)
        elif secrets is not None and name in secrets:
            value = secrets[name]
            kwargs[name] = value if isinstance(value, SecretStr) else SecretStr(value)
    return Settings(_env_file=None, **kwargs)


def build_effective_settings(
    persisted_values: Mapping[str, Any],
    *,
    base: Settings | None = None,
    secrets: Mapping[str, str] | None = None,
) -> Settings:
    """Reconstruct a complete validated Settings from a persisted overlay.

    Explicit init fields on ``base`` win over persisted values; omitted model
    path fields are rebased by the normal ``Settings`` model validator.
    """

    template = base if base is not None else settings
    explicit = frozenset(getattr(template, "_explicit_init_fields", frozenset()))
    try:
        return _build_settings(
            persisted_values,
            template=template,
            explicit_fields=explicit,
            secrets=secrets,
        )
    except ValidationError as exc:
        raise SettingsValidationError(_validation_fields(exc)) from None


def _validated_subset(
    values: Mapping[str, Any],
    *,
    base_values: Mapping[str, Any] | None,
    base: Settings | None,
) -> dict[str, Any]:
    if not isinstance(values, Mapping):
        raise SettingsValidationError({"_settings": "must be a mapping"})
    unknown = sorted(set(values) - PERSISTED_FIELDS)
    if unknown:
        raise SettingsValidationError({name: "unknown setting" for name in unknown})
    if not values:
        return {}
    merged: dict[str, Any] = {}
    if base_values:
        for name in PERSISTED_FIELDS:
            if name in base_values:
                merged[name] = base_values[name]
    for name, value in values.items():
        merged[name] = value
    template = base if base is not None else settings
    try:
        validated = _build_settings(
            merged,
            template=template,
            explicit_fields=frozenset(),
            secrets=None,
        )
    except ValidationError as exc:
        raise SettingsValidationError(_validation_fields(exc)) from None
    normalized: dict[str, Any] = {}
    for name in sorted(values):
        value = getattr(validated, name)
        if isinstance(value, list):
            value = list(value)
        normalized[name] = value
    return normalized


def validate_persisted_values(
    values: Mapping[str, Any],
    *,
    base_values: Mapping[str, Any] | None = None,
    base: Settings | None = None,
) -> dict[str, Any]:
    """Validate proposed persisted values against the merged effective state.

    ``base_values`` is the current stored persisted mapping (JSON/raw or
    runtime values); the complete model (stored + proposed + defaults) is
    validated so cross-field constraints are checked on the effective state.
    Unknown keys and invalid values are rejected before any write, with
    field-keyed errors that never carry the submitted value. Returns the
    normalized proposed subset only.
    """

    return _validated_subset(values, base_values=base_values, base=base)


def filter_valid_legacy_values(
    candidates: Mapping[str, Any],
    *,
    base_values: Mapping[str, Any] | None = None,
    base: Settings | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Progressively select valid legacy candidates against merged state.

    Valid pairs (e.g. lock_ttl_ms + lock_heartbeat_s) are accepted together;
    invalid fields/combinations are dropped and reported by setting name only
    (never by value). Returns (normalized accepted subset, skipped field names).
    """

    remaining = {name: candidates[name] for name in sorted(candidates) if name in PERSISTED_FIELDS}
    skipped: list[str] = []
    while remaining:
        try:
            accepted = validate_persisted_values(remaining, base_values=base_values, base=base)
            return accepted, skipped
        except SettingsValidationError as exc:
            removable = sorted(name for name in exc.fields if name in remaining)
            if not removable:
                skipped.extend(sorted(remaining))
                return {}, skipped
            for name in removable:
                remaining.pop(name, None)
                skipped.append(name)
    return {}, skipped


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
    """Apply the persisted overlay onto ``target`` (default module singleton).

    The complete effective Settings model is reconstructed through normal
    validation (so model validators run and model paths rebase on models_dir),
    then only persisted/previously-overlaid fields are copied onto the live
    singleton (plus model-path defaults whenever models_dir is involved).
    Explicit init fields always win over persisted values.
    """

    destination = target if target is not None else settings
    with _cache_lock:
        explicit = frozenset(getattr(destination, "_explicit_init_fields", frozenset()))
        try:
            validated = _build_settings(
                snapshot.values,
                template=destination,
                explicit_fields=explicit,
                secrets=snapshot.secrets,
            )
        except ValidationError as exc:
            raise SettingsValidationError(_validation_fields(exc)) from None

        previous_applied = set(destination._persisted_applied_fields)
        applied: set[str] = set(previous_applied)
        models_dir_touched = "models_dir" in snapshot.values or "models_dir" in previous_applied

        for name in sorted(PERSISTED_FIELDS):
            if name in explicit:
                continue
            if name in snapshot.values:
                value = getattr(validated, name)
                if isinstance(value, list):
                    value = list(value)
                setattr(destination, name, value)
                applied.add(name)
            elif name in previous_applied or (name in MODEL_PATH_FIELDS and models_dir_touched):
                setattr(destination, name, getattr(validated, name))
                applied.discard(name)

        for name in sorted(PERSISTED_SECRET_FIELDS):
            if name in explicit:
                continue
            if name in snapshot.secrets:
                setattr(destination, name, SecretStr(snapshot.secrets[name]))
                applied.add(name)
            elif name in snapshot.secret_errors:
                # Fail closed: never leave a stale/plaintext value in memory.
                setattr(destination, name, SecretStr(""))
                applied.add(name)
            elif name in previous_applied:
                setattr(destination, name, SecretStr(""))
                applied.discard(name)

        destination._persisted_applied_fields = applied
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
        apply_snapshot_to_settings(PersistedSnapshot(), settings)
        settings._persisted_applied_fields.clear()
        _cached_snapshot = None
        _cached_identity = None
        _legacy_import_attempted = False


__all__ = [
    "PersistedSnapshot",
    "apply_snapshot_to_settings",
    "build_effective_settings",
    "cache_identity",
    "cache_is_initialized_for",
    "cached_snapshot_for",
    "filter_valid_legacy_values",
    "legacy_import_attempted",
    "mark_legacy_import_attempted",
    "remember_snapshot",
    "reset_runtime_settings_state",
    "serialize_persisted_values",
    "validate_persisted_values",
]
