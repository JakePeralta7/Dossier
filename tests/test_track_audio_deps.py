"""Dependency ratchets for TrackAudio: explicit collaborators, no TrackService host.

DB-free by design: these checks only read the constructor signature, the module
source and a fake-backed construction, so this module overrides conftest's
autouse Postgres migration (same pattern as tests/test_track_resolution_deps.py).
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest

from app.services.track_audio import TrackAudio
from app.storage.cache import WorkingSetCache
from tests.fakes import FakeObjectStore

SERVICES_DIR = Path(__file__).resolve().parents[1] / "app" / "services"
MODULE_PATH = SERVICES_DIR / "track_audio.py"
HOST_PATH = SERVICES_DIR / "tracks.py"


@pytest.fixture(scope="session", autouse=True)
def migrated_database() -> None:
    """These checks are pure signature/source reads; skip conftest's PG migration."""


def _self_attribute_names(tree: ast.AST) -> list[str]:
    """Every attribute name accessed off ``self`` in the parsed module."""

    return [
        node.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
    ]


def _track_audio_calls(tree: ast.AST) -> list[ast.Call]:
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "TrackAudio"
    ]


def test_constructor_takes_real_dependencies_not_a_track_service_host() -> None:
    params = inspect.signature(TrackAudio.__init__).parameters

    assert "host" not in params
    assert "uow" not in params
    assert "datasets_dir" not in params
    assert params["store"].kind is inspect.Parameter.KEYWORD_ONLY
    assert params["cache"].kind is inspect.Parameter.KEYWORD_ONLY


def test_module_has_no_host_reaches_or_tracks_import() -> None:
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))

    attributes = _self_attribute_names(tree)
    assert "_host" not in attributes
    assert "_uow" not in attributes
    assert "_datasets_dir" not in attributes
    assert not any(
        isinstance(node, ast.ImportFrom) and node.module == "app.services.tracks"
        for node in ast.walk(tree)
    )


def test_constructs_with_fake_store_and_cache_without_a_track_service(tmp_path: Path) -> None:
    store = FakeObjectStore()
    cache = WorkingSetCache(tmp_path / "cache", max_bytes=1 << 20)

    audio = TrackAudio(store=store, cache=cache)

    assert audio._store is store
    assert audio._cache is cache


def test_host_wires_store_and_cache_as_keywords() -> None:
    tree = ast.parse(HOST_PATH.read_text(encoding="utf-8"))

    calls = _track_audio_calls(tree)
    assert len(calls) == 1
    call = calls[0]
    assert call.args == []
    keywords = {keyword.arg: keyword.value for keyword in call.keywords}
    assert set(keywords) == {"store", "cache"}
    for name in ("store", "cache"):
        value = keywords[name]
        assert isinstance(value, ast.Attribute)
        assert value.attr == f"_{name}"
        assert isinstance(value.value, ast.Name)
        assert value.value.id == "self"
