"""DB-free tests for the explicit composition catalog reset/rebuild seam.

The catalogs are a first-build-wins process snapshot; reset_catalogs() is the
documented test/rebuild seam that drops the snapshot (not the live
registries). These tests pin both the preserved production semantics and the
seam, and ratchet that production code never calls it.
"""

from __future__ import annotations

import ast
from pathlib import Path

import app.composition as composition
from app.composition import (
    build_catalogs,
    freeze_catalogs,
    reset_catalogs,
    validate_catalogs,
)
from app.queue.registry import TASK_REGISTRY, TaskSpec

_FAKE_KIND = "catalog_reset_probe"
_REPO_ROOT = Path(__file__).resolve().parents[1]


async def _probe() -> None:
    pass


def _register_fake() -> None:
    with TASK_REGISTRY.thawed():
        TASK_REGISTRY.add(_FAKE_KIND, TaskSpec(func=_probe, queue="edit"))


def _drop_fake() -> None:
    TASK_REGISTRY._items.pop(_FAKE_KIND, None)  # noqa: SLF001 - test cleanup
    reset_catalogs()


def test_reset_before_build_is_a_noop() -> None:
    assert reset_catalogs() is None
    built = build_catalogs()
    expected = {"tasks", *(family.catalog_name for family in composition.PROVIDER_FAMILIES)}
    assert set(built) == expected


def test_first_build_wins_without_reset() -> None:
    build_catalogs()
    _register_fake()
    try:
        assert build_catalogs()["tasks"].try_get(_FAKE_KIND) is None
    finally:
        _drop_fake()


def test_reset_rebuilds_from_live_registries() -> None:
    build_catalogs()
    _register_fake()
    try:
        reset_catalogs()
        assert build_catalogs()["tasks"].try_get(_FAKE_KIND) is not None
        assert validate_catalogs() == []
    finally:
        _drop_fake()


def test_reset_yields_fresh_unfrozen_snapshot() -> None:
    built = build_catalogs()
    freeze_catalogs()
    old_tasks = built["tasks"]
    assert old_tasks.frozen is True
    try:
        reset_catalogs()
        rebuilt = build_catalogs()
        assert rebuilt["tasks"] is not old_tasks
        assert rebuilt["tasks"].frozen is False
    finally:
        _drop_fake()


def test_reset_leaves_registries_untouched() -> None:
    _register_fake()
    try:
        build_catalogs()
        reset_catalogs()
        assert TASK_REGISTRY.try_get(_FAKE_KIND) is not None
    finally:
        _drop_fake()


def test_reset_is_exported() -> None:
    assert "reset_catalogs" in composition.__all__
    assert callable(composition.reset_catalogs)


def test_reset_catalogs_is_defined_once_and_never_called_in_production() -> None:
    definitions: list[Path] = []
    calls: list[Path] = []
    for path in sorted((_REPO_ROOT / "app").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "reset_catalogs":
                definitions.append(path)
            elif isinstance(node, ast.Call):
                func = node.func
                name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
                if name == "reset_catalogs":
                    calls.append(path)
    assert definitions == [_REPO_ROOT / "app" / "composition.py"]
    assert calls == []
