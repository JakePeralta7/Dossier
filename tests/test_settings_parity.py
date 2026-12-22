"""Settings parity: registry keys == persisted partition <= Settings fields.

XAPP-07 parity for Dossier: the UI settings registry, the PostgreSQL persisted
partition and the Pydantic ``Settings`` model must describe exactly the same
fields, every registry key must resolve to a declared default, and a fresh
store (no rows) must read back the code defaults unchanged. DB-free (runs with
``--noconftest``); the revision round trip through the real store is covered by
the settings API tests.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from app.config import (
    BOOTSTRAP_ONLY_FIELDS,
    PERSISTED_ALL_FIELDS,
    PERSISTED_FIELDS,
    PERSISTED_SECRET_FIELDS,
    Settings,
)
from app.core import settings_registry as registry
from app.core.settings_registry import SETTING_FIELDS, SETTINGS_SECTIONS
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


def test_registry_exposes_stable_unique_section_and_group_anchors() -> None:
    section_anchors = [section.anchor for section in SETTINGS_SECTIONS]
    group_anchors = [group.anchor for section in SETTINGS_SECTIONS for group in section.groups]
    assert len(section_anchors) == len(set(section_anchors))
    assert len(group_anchors) == len(set(group_anchors))
    assert all(anchors for anchors in (*section_anchors, *group_anchors))
    for section in SETTINGS_SECTIONS:
        assert section.anchor == f"settings-{section.id}"
        assert section.groups
        for group in section.groups:
            assert group.anchor == f"settings-{section.id}-{group.id}"
            assert group.fields
            for field in group.fields:
                assert field.section == section.id
                assert field.group == group.id


def test_registry_defaults_match_the_settings_model_without_secret_values() -> None:
    for key, spec in SETTING_FIELDS.items():
        expected = Settings.model_fields[key].get_default(call_default_factory=True)
        if spec.secret:
            # A secret default is never exposed as a value.
            assert spec.default is None
        elif isinstance(expected, Path):
            # POSIX form on every host, never a Windows backslash path.
            assert spec.default == expected.as_posix()
        elif isinstance(expected, (list, tuple)):
            assert spec.default == list(expected)
        else:
            assert spec.default == expected


def test_advanced_groups_hide_only_safe_fields_and_conditions_stay_visible() -> None:
    groups = [group for section in SETTINGS_SECTIONS for group in section.groups]
    advanced = [group for group in groups if group.advanced]
    assert advanced, "expected at least one advanced group"
    for group in advanced:
        for field in group.fields:
            assert not field.secret, f"advanced group {group.id} hides secret {field.key}"
            assert Settings.model_fields[field.key].is_required() is False

    conditional = [group for group in groups if group.visible_when]
    assert conditional, "expected at least one conditional group"
    for group in conditional:
        group_keys = {field.key for field in group.fields}
        for key, value in group.visible_when:
            assert key in SETTING_FIELDS
            # The mode selector must stay visible outside the collapsed group.
            assert key not in group_keys
            annotation = Settings.model_fields[key].annotation
            if annotation is bool:
                assert value in {"true", "false"}
            elif SETTING_FIELDS[key].options:
                assert value in SETTING_FIELDS[key].options
            else:
                assert value


def test_field_default_is_none_for_registry_secret_keys_regardless_of_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The registry's secret set, not the runtime value type, decides redaction:
    # a non-secret field forced into the set must still yield no default.
    assert registry._field_default("match_floor") is not None
    monkeypatch.setattr(
        registry, "PERSISTED_SECRET_FIELDS", registry.PERSISTED_SECRET_FIELDS | {"match_floor"}
    )
    assert registry._field_default("match_floor") is None


def test_condition_values_are_validated_at_import(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(registry._GROUP_CONDITIONS, "oidc_provider", (("oidc_enabled", "yes"),))
    with pytest.raises(RuntimeError, match="impossible value"):
        registry._build_sections()


def test_condition_on_a_secret_field_is_rejected_at_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(registry._GROUP_CONDITIONS, "oidc_provider", (("s3_access_key", "x"),))
    with pytest.raises(RuntimeError, match="secret field"):
        registry._build_sections()


def test_condition_on_a_non_persisted_field_is_rejected_at_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(registry._GROUP_CONDITIONS, "oidc_provider", (("db_pool_size", "5"),))
    with pytest.raises(RuntimeError, match="non-persisted"):
        registry._build_sections()


def test_condition_cycles_are_rejected_at_import(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(registry._GROUP_CONDITIONS, "oidc", (("oidc_issuer_url", "x"),))
    monkeypatch.setitem(registry._GROUP_CONDITIONS, "oidc_provider", (("oidc_enabled", "true"),))
    with pytest.raises(RuntimeError, match="cycle"):
        registry._build_sections()
