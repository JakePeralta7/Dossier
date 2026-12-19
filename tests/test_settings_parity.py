"""Settings parity: registry keys == persisted partition <= Settings fields.

XAPP-07 parity for Dossier: the UI settings registry, the PostgreSQL persisted
partition and the Pydantic ``Settings`` model must describe exactly the same
fields, every registry key must resolve to a declared default, and a fresh
store (no rows) must read back the code defaults unchanged. DB-free (runs with
``--noconftest``); the revision round trip through the real store is covered by
the settings API tests.
"""

from __future__ import annotations

from typing import Any

from app.config import (
    BOOTSTRAP_ONLY_FIELDS,
    PERSISTED_ALL_FIELDS,
    PERSISTED_FIELDS,
    PERSISTED_SECRET_FIELDS,
    Settings,
)
from app.core.settings_registry import SETTING_FIELDS
from app.core.settings_runtime import (
    assemble_snapshot,
    bootstrap_settings,
    build_effective_settings,
    serialize_persisted_values,
    validate_persisted_values,
)


def _fresh() -> Settings:
    return Settings(_env_file=None)


def test_registry_keys_are_the_persisted_partition_and_settings_fields() -> None:
    assert set(SETTING_FIELDS) == PERSISTED_ALL_FIELDS
    assert set(SETTING_FIELDS) <= set(Settings.model_fields)
    assert set(Settings.model_fields) == PERSISTED_ALL_FIELDS | BOOTSTRAP_ONLY_FIELDS
    assert PERSISTED_ALL_FIELDS.isdisjoint(BOOTSTRAP_ONLY_FIELDS)
    assert PERSISTED_FIELDS.isdisjoint(PERSISTED_SECRET_FIELDS)


def test_registry_metadata_matches_the_persisted_partition() -> None:
    for key, spec in SETTING_FIELDS.items():
        assert spec.key == key
        assert spec.secret is (key in PERSISTED_SECRET_FIELDS)
        assert spec.label and spec.description
        assert spec.section and spec.group
        if spec.secret:
            assert spec.type == "secret"


def test_every_registry_key_has_a_settings_default_that_round_trips() -> None:
    cfg = _fresh()
    defaults: dict[str, Any] = {name: getattr(cfg, name) for name in sorted(PERSISTED_FIELDS)}
    for name in defaults:
        assert Settings.model_fields[name].is_required() is False, name

    validated = validate_persisted_values(defaults)

    assert validated == defaults
    assert validate_persisted_values(serialize_persisted_values(validated)) == defaults


def test_empty_store_reads_back_exactly_the_code_defaults() -> None:
    cfg = _fresh()
    snapshot = assemble_snapshot(cfg, values={}, secrets={})

    assert snapshot.revision == 0
    assert snapshot.values == {}
    assert snapshot.secrets == {}
    assert snapshot.secret_keys == frozenset()
    assert snapshot.setup_complete is False

    effective = build_effective_settings(
        snapshot.values,
        base=bootstrap_settings(cfg),
        secrets=snapshot.secrets,
    )
    for name in sorted(PERSISTED_ALL_FIELDS):
        assert getattr(effective, name) == getattr(cfg, name), name
