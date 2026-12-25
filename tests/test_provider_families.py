"""Structural and parity tests for the single ProviderFamily descriptor.

DB-free by design: these checks only read the descriptor tuple, the pure
derivation helpers, the module source and composed catalog metadata, so this
module overrides conftest's autouse Postgres migration (same pattern as
tests/test_track_resolution_deps.py).
"""

from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from app.composition import (
    _CATALOG_NAMES,
    _VOICE_FRONTENDS,
    PROVIDER_BACKEND_SETTINGS,
    PROVIDER_FAMILIES,
    VOICE_EMBEDDER_FRONTENDS,
    ProviderFamily,
    _backend_settings,
    _catalog_names,
    _families_by_name,
    _provider_factory_for,
    _provider_family_errors,
    _provider_registry,
    build_catalogs,
    provider_factory_class,
)

MODULE_PATH = Path(__file__).resolve().parents[1] / "app" / "composition.py"

LEGACY_ORDER = (
    "face-detectors",
    "diarizers",
    "asd-backends",
    "voice-embedders",
    "face-embedders",
    "transcribers",
    "vad-backends",
)


@pytest.fixture(scope="session", autouse=True)
def migrated_database() -> None:
    """These checks are pure descriptor/source/catalog reads; skip PG migration."""


def test_families_are_unique_and_in_legacy_order() -> None:
    assert len(PROVIDER_FAMILIES) == 7
    names = tuple(family.catalog_name for family in PROVIDER_FAMILIES)
    settings = tuple(family.settings_field for family in PROVIDER_FAMILIES)

    assert names == LEGACY_ORDER
    assert len(set(names)) == len(names)
    assert len(set(settings)) == len(settings)


def test_module_tables_are_derived_from_the_tuple() -> None:
    voice = _families_by_name(PROVIDER_FAMILIES)["voice-embedders"]

    assert _backend_settings(PROVIDER_FAMILIES) == PROVIDER_BACKEND_SETTINGS
    assert _catalog_names(PROVIDER_FAMILIES) == _CATALOG_NAMES
    assert dict(voice.frontends) == VOICE_EMBEDDER_FRONTENDS
    assert frozenset(VOICE_EMBEDDER_FRONTENDS.values()) == _VOICE_FRONTENDS


def test_registry_getters_are_live() -> None:
    from app.asr.base import TRANSCRIBERS
    from app.detect.registry import ASD_BACKENDS, DIARIZERS, FACE_DETECTORS
    from app.embed.registry import FACE_EMBEDDERS, VOICE_EMBEDDERS
    from app.media.vad import VAD_BACKENDS

    expected = {
        "face-detectors": FACE_DETECTORS,
        "diarizers": DIARIZERS,
        "asd-backends": ASD_BACKENDS,
        "voice-embedders": VOICE_EMBEDDERS,
        "face-embedders": FACE_EMBEDDERS,
        "transcribers": TRANSCRIBERS,
        "vad-backends": VAD_BACKENDS,
    }
    for family in PROVIDER_FAMILIES:
        assert _provider_registry(family.catalog_name) is expected[family.catalog_name]
    with pytest.raises(KeyError, match="unknown provider catalog 'nope'"):
        _provider_registry("nope")


def test_factory_dispatch_is_family_owned() -> None:
    for family in PROVIDER_FAMILIES:
        entries = list(family.registry().items())
        assert entries, family.catalog_name
        key, kind = entries[0]
        factory = _provider_factory_for(family.catalog_name, key, kind)
        assert provider_factory_class(factory) is kind
    with pytest.raises(KeyError, match="unknown provider catalog 'nope'"):
        _provider_factory_for("nope", "x", None)


def test_built_catalog_metadata_derives_from_family() -> None:
    from app.checks import expected_embedding_dimension

    catalogs = build_catalogs()
    for family in PROVIDER_FAMILIES:
        catalog = catalogs[family.catalog_name]
        assert list(catalog.keys()), family.catalog_name
        expected_dimension = None
        if family.embedder_kind is not None:
            expected_dimension = expected_embedding_dimension(family.embedder_kind)
        frontends = dict(family.frontends)
        for key, spec in catalog.items():
            assert spec.settings_fields == (family.settings_field,)
            assert spec.provenance.backend_setting == family.settings_field
            assert spec.category == family.category
            assert spec.capabilities == (family.capability,)
            assert spec.provenance.output_dimension == expected_dimension
            assert spec.provenance.frontend == frontends.get(key)


def _provider_family_calls(node: ast.AST) -> list[ast.Call]:
    return [
        child
        for child in ast.walk(node)
        if isinstance(child, ast.Call)
        and isinstance(child.func, ast.Name)
        and child.func.id == "ProviderFamily"
    ]


def test_composition_source_has_one_family_tuple_and_no_parallel_tables() -> None:
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))

    catalog_equals = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Compare)
        and isinstance(node.left, ast.Name)
        and node.left.id == "catalog_name"
        and any(
            isinstance(comparator, ast.Constant) and isinstance(comparator.value, str)
            for comparator in node.comparators
        )
    ]
    assert catalog_equals == []

    assigned_names = {
        target.id
        for node in ast.walk(tree)
        if isinstance(node, (ast.Assign, ast.AnnAssign))
        for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
        if isinstance(target, ast.Name)
    }
    assert "provider_specs" not in assigned_names
    assert "registries" not in assigned_names

    assert len(_provider_family_calls(tree)) == 7
    family_tuples = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Tuple) and len(_provider_family_calls(node)) == 7
    ]
    assert len(family_tuples) == 1

    provider_names = {family.catalog_name for family in PROVIDER_FAMILIES}
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            keys = {
                key.value
                for key in node.keys
                if isinstance(key, ast.Constant) and isinstance(key.value, str)
            }
            assert not provider_names <= keys


def test_adding_a_family_is_one_place() -> None:
    def fake_registry() -> dict[str, object]:
        return {}

    def fake_builder(kind: Any, _key: str) -> Any:
        return lambda: kind

    fake = ProviderFamily(
        catalog_name="fake-family",
        settings_field="fake_backend",
        category="provider",
        capability="fake_capability",
        registry=fake_registry,
        factory_builder=fake_builder,
    )
    extended = (*PROVIDER_FAMILIES, fake)

    assert _catalog_names(extended) == (*_CATALOG_NAMES, "fake-family")
    assert _backend_settings(extended) == {
        **PROVIDER_BACKEND_SETTINGS,
        "fake-family": "fake_backend",
    }
    by_name = _families_by_name(extended)
    assert by_name["fake-family"] is fake
    assert list(by_name) == [*LEGACY_ORDER, "fake-family"]


def test_family_consistency_check_accepts_real_tuple_and_flags_drift() -> None:
    assert _provider_family_errors(PROVIDER_FAMILIES) == []

    duplicate = (*PROVIDER_FAMILIES, PROVIDER_FAMILIES[0])
    assert any("duplicate" in error for error in _provider_family_errors(duplicate))

    shared_setting = (
        *PROVIDER_FAMILIES,
        replace(PROVIDER_FAMILIES[0], catalog_name="extra-family"),
    )
    assert any("face_backend" in error for error in _provider_family_errors(shared_setting))

    bad_kind = replace(PROVIDER_FAMILIES[0], embedder_kind="bogus")
    assert any("embedder kind" in error for error in _provider_family_errors((bad_kind,)))

    voice = _families_by_name(PROVIDER_FAMILIES)["voice-embedders"]
    no_frontends = replace(voice, frontends=())
    assert any("frontend" in error for error in _provider_family_errors((no_frontends,)))

    empty_category = replace(PROVIDER_FAMILIES[0], category="")
    assert any("category" in error for error in _provider_family_errors((empty_category,)))
