"""Settings overrides for unit tests that construct services directly.

Request-path tests persist through ``SettingsStoreService`` (the ``uow``
fixture) so the request reads its own RuntimeSettings snapshot. Tests of
services, backends and pure helpers have no request scope; they apply one
validated snapshot through the same applier the request/task loader uses
instead of monkeypatching fields on the live singleton.

Bootstrap-only fields (env, config_dir, settings_key, editor_token_secret,
queue_name, ...) cannot be part of a persisted snapshot: those stay on
``monkeypatch`` and are counted by the settings-monkeypatch ratchet in
``tests/test_runtime_settings.py``.
"""

from __future__ import annotations

from typing import Any

import pytest

# Per-test accumulated overrides. ``monkeypatch.setitem`` restores the key at
# teardown, so nothing leaks between tests.
_TEST_OVERRIDES: dict[str, dict[str, Any]] = {}


def apply_settings(monkeypatch: pytest.MonkeyPatch, **values: Any) -> None:
    """Apply test settings through the app's overlay applier.

    Persisted values and secrets go through ``apply_snapshot_to_settings``
    exactly like a request/task load; bootstrap-only fields stay on
    ``monkeypatch`` because they are process configuration, not store state.
    Later calls merge with the values this test already applied, so a test
    that tunes several fields keeps one consistent snapshot.
    """

    from app.config import (
        BOOTSTRAP_ONLY_FIELDS,
        MODEL_PATH_FIELDS,
        PERSISTED_SECRET_FIELDS,
        settings,
    )
    from app.core.settings_runtime import (
        PersistedSnapshot,
        apply_snapshot_to_settings,
        cached_snapshot_for,
    )

    for name, value in values.items():
        if name in BOOTSTRAP_ONLY_FIELDS:
            monkeypatch.setattr(settings, name, value)

    if "values" not in _TEST_OVERRIDES:
        monkeypatch.setitem(_TEST_OVERRIDES, "values", {})
    overrides = _TEST_OVERRIDES["values"]
    overrides.update(values)

    persisted = {
        name: value
        for name, value in overrides.items()
        if name not in BOOTSTRAP_ONLY_FIELDS and name not in PERSISTED_SECRET_FIELDS
    }
    secrets = {
        name: _secret_text(value)
        for name, value in overrides.items()
        if name in PERSISTED_SECRET_FIELDS and value is not None
    }
    if not persisted and not secrets:
        return

    cached = cached_snapshot_for(settings)
    # Keep whatever the app already applied (a request may have refreshed the
    # store) and layer the test's overrides on top, so nothing is reset.
    values_now = {name: getattr(settings, name) for name in settings._persisted_applied_fields}
    values_now.update(persisted)
    secret_keys = frozenset(settings._persisted_secret_keys) | frozenset(secrets)
    secret_errors = {
        name: error
        for name, error in settings._persisted_secret_errors.items()
        if name not in secrets
    }
    stored_secrets = {
        name: _secret_text(getattr(settings, name))
        for name in secret_keys
        if name not in secret_errors and getattr(settings, name, None) is not None
    }
    # Let monkeypatch own restoration: record each field the applier may change
    # before applying, so teardown puts the previous values back (the autouse
    # reset cannot, because the applied-fields bookkeeping is restored below).
    touched = set(values_now) | set(secrets) | set(secret_keys)
    for name in sorted(touched):
        monkeypatch.setattr(settings, name, getattr(settings, name))
    if "models_dir" in values_now:
        for name in MODEL_PATH_FIELDS:
            monkeypatch.setattr(settings, name, getattr(settings, name))
    applied_before = set(settings._persisted_applied_fields)
    apply_snapshot_to_settings(
        PersistedSnapshot(
            revision=cached.revision if cached is not None else 0,
            values=values_now,
            secrets={**stored_secrets, **secrets},
            secret_keys=secret_keys,
            secret_errors=secret_errors,
            setup_completed_at=settings._persisted_setup_completed_at,
            legacy_imported_at=cached.legacy_imported_at if cached is not None else None,
        )
    )
    # The applier records its fields for later resets; a test override is not
    # store state, so restore that bookkeeping and let the middleware refresh
    # leave the overridden values alone.
    settings._persisted_applied_fields = applied_before


async def store_settings(uow: Any, **values: Any) -> None:
    """Persist settings through the store so request-path code sees them.

    The request middleware publishes its own RuntimeSettings snapshot from
    PostgreSQL, so a request-path test must write the store (the shared
    ``uow`` fixture) instead of patching the live singleton.
    """

    from app.services.settings_store import SettingsStoreService

    await SettingsStoreService(uow).update_settings(values=values, actor="test")


def _secret_text(value: Any) -> str:
    getter = getattr(value, "get_secret_value", None)
    return str(getter()) if callable(getter) else str(value)
