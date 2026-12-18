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
from datetime import UTC, datetime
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
from app.core.settings_crypto import decrypt_secret
from app.core.settings_errors import SettingsStoreError, SettingsValidationError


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


@dataclass(frozen=True, slots=True)
class StoredSecret:
    """One resolved persisted secret: live text, stored presence, coded error."""

    value: str = ""
    present: bool = False
    error: str | None = None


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


def coerce_marker(value: Any) -> datetime | None:
    """Tolerant read-side marker parser: UTC datetime, or ``None`` when unusable.

    Accepts ``datetime`` instances and ISO-8601 strings (``Z`` or offset,
    naive means UTC); absent, blank, malformed or non-string values normalize
    to ``None`` (treated as not set) instead of leaking a raw stored value.
    """

    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str) and value.strip():
        try:
            parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def require_marker(value: Any) -> datetime:
    """Strict write-side marker parser: raises a field-keyed validation error."""

    marker = coerce_marker(value)
    if marker is None:
        raise SettingsValidationError({"setup_completed_at": "invalid value"})
    return marker


def resolve_stored_secret(
    config: Settings,
    name: str,
    *,
    explicit: frozenset[str] | None = None,
    secret_keys: frozenset[str] | None = None,
    secret_errors: Mapping[str, str] | None = None,
) -> StoredSecret:
    """Resolve one stored secret without I/O, logging or raising.

    ``secret_keys``/``secret_errors`` default to the live persisted snapshot's
    private markers on ``config`` (callers may pass a snapshot's instead).
    Explicit init fields, when considered, always win: a live value is present
    and never carries a stored error. A persisted key marks presence even when
    its plaintext is blank (fail closed), and its coded error is surfaced so
    callers can map it; unknown keys never carry an error.
    """

    raw = getattr(config, name, None)
    getter = getattr(raw, "get_secret_value", None)
    if callable(getter):
        value = str(getter()).strip()
    elif raw is None:
        value = ""
    else:
        value = str(raw).strip()
    keys: frozenset[str] = (
        secret_keys
        if secret_keys is not None
        else frozenset(getattr(config, "_persisted_secret_keys", frozenset()))
    )
    errors: Mapping[str, str] = (
        secret_errors
        if secret_errors is not None
        else (getattr(config, "_persisted_secret_errors", {}) or {})
    )
    if explicit is not None and name in explicit:
        return StoredSecret(value=value, present=bool(value), error=None)
    return StoredSecret(
        value=value,
        present=bool(value) or name in keys,
        error=errors.get(name) if name in keys else None,
    )


def assemble_snapshot(
    config: Settings,
    *,
    values: Mapping[str, Any],
    secrets: Mapping[str, str],
    revision: int = 0,
    setup_completed_at: Any = None,
    legacy_imported_at: Any = None,
    updated_at: Any = None,
    updated_by: str | None = None,
) -> PersistedSnapshot:
    """Build one validated snapshot from raw store rows (sync and async readers).

    Values are filtered to persisted fields and normalized through the complete
    ``Settings`` model; known secrets are decrypted and their failures coded
    (a secret key is recorded even when unreadable, never its material);
    unknown secret keys are ignored. Read markers are parsed tolerantly so a
    malformed stored marker reads as not set instead of leaking through raw.
    """

    filtered = {name: value for name, value in values.items() if name in PERSISTED_FIELDS}
    normalized = validate_persisted_values(filtered, base=config)
    secret_keys: set[str] = set()
    plaintexts: dict[str, str] = {}
    secret_errors: dict[str, str] = {}
    for key, ciphertext in secrets.items():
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
        plaintexts[key] = plaintext
    return PersistedSnapshot(
        revision=int(revision),
        values=normalized,
        secrets=plaintexts,
        secret_keys=frozenset(secret_keys),
        secret_errors=secret_errors,
        setup_completed_at=coerce_marker(setup_completed_at),
        legacy_imported_at=coerce_marker(legacy_imported_at),
        updated_at=coerce_marker(updated_at),
        updated_by=updated_by,
    )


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
    "StoredSecret",
    "apply_snapshot_to_settings",
    "assemble_snapshot",
    "coerce_marker",
    "build_effective_settings",
    "cache_identity",
    "cache_is_initialized_for",
    "cached_snapshot_for",
    "filter_valid_legacy_values",
    "legacy_import_attempted",
    "mark_legacy_import_attempted",
    "remember_snapshot",
    "require_marker",
    "reset_runtime_settings_state",
    "resolve_stored_secret",
    "serialize_persisted_values",
    "validate_persisted_values",
]
