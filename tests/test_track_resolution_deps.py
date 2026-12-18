"""Dependency ratchets for TrackResolution: explicit collaborators, no TrackService host.

DB-free by design: these checks only read the constructor signature, the module
source and a fake-backed construction, so this module overrides conftest's
autouse Postgres migration (same pattern as tests/test_ci_integrity.py).
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from typing import cast

import pytest

from app.repositories.unit_of_work import UnitOfWork
from app.services.track_reads import TrackReads
from app.services.track_resolution import TrackResolution
from tests.fakes import FakeObjectStore

MODULE_PATH = Path(__file__).resolve().parents[1] / "app" / "services" / "track_resolution.py"


@pytest.fixture(scope="session", autouse=True)
def migrated_database() -> None:
    """These checks are pure signature/source reads; skip conftest's PG migration."""


def _self_host_lines(tree: ast.AST) -> list[int]:
    """Line numbers of every ``self._host`` access in the parsed module."""

    return [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and node.attr == "_host"
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
    ]


def test_constructor_takes_real_dependencies_not_a_track_service_host() -> None:
    params = inspect.signature(TrackResolution.__init__).parameters

    assert "host" not in params
    assert "uow" in params
    assert params["reads"].kind is inspect.Parameter.KEYWORD_ONLY
    assert params["store"].kind is inspect.Parameter.KEYWORD_ONLY


def test_module_has_no_host_reaches_or_tracks_import() -> None:
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))

    assert _self_host_lines(tree) == []
    assert not any(
        isinstance(node, ast.ImportFrom) and node.module == "app.services.tracks"
        for node in ast.walk(tree)
    )


def test_constructs_with_fake_reads_and_store_without_a_track_service() -> None:
    store = FakeObjectStore()
    reads = TrackReads(cast(UnitOfWork, object()), store=store)

    resolution = TrackResolution(cast(UnitOfWork, object()), reads=reads, store=store)

    assert resolution._reads is reads
    assert resolution._store is store
