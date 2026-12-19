"""Contract tests for the shared ``SourceSnapshot`` value object.

DB-free: this pins the one-class invariant, the field contract, the ``of``
mapping and the two ast ratchets so a removed field or a resurrected private
copy fails loudly.
"""

from __future__ import annotations

import ast
from dataclasses import MISSING, FrozenInstanceError, fields
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.services import edit_sessions, track_refs

_ROOT = Path(__file__).resolve().parents[1]
_TRACK_REFS = _ROOT / "app" / "services" / "track_refs.py"
_EDIT_SESSIONS = _ROOT / "app" / "services" / "edit_sessions.py"
# Every other surface that used to own a private source copy: the shared
# snapshot is the only projection, so none of these may define one again.
_CONSOLIDATED = (
    _ROOT / "app" / "services" / "edit_build.py",
    _ROOT / "app" / "services" / "edit_exports.py",
    _ROOT / "app" / "services" / "transcribe.py",
)

# name -> default, in declaration order. MISSING marks a required field.
_FIELD_CONTRACT: tuple[tuple[str, object], ...] = (
    ("id", MISSING),
    ("key", MISSING),
    ("kind", MISSING),
    ("role", ""),
    ("path", ""),
    ("stream_index", None),
    ("sample_rate", None),
    ("sha256", ""),
    ("master_type", ""),
    ("stored_path", ""),
    ("bucket_key", None),
    ("canonical_paths", ()),
)


def _tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _class_names(tree: ast.Module) -> list[str]:
    return [node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]


def test_one_shared_class() -> None:
    assert track_refs.SourceSnapshot is edit_sessions.SourceSnapshot
    assert track_refs._SourceRef is track_refs.SourceSnapshot


def test_field_contract() -> None:
    actual = [
        (field.name, field.default if field.default is not MISSING else MISSING)
        for field in fields(track_refs.SourceSnapshot)
    ]
    assert actual == list(_FIELD_CONTRACT)


def test_of_maps_common_fields_and_leaves_extensions_default() -> None:
    source = SimpleNamespace(
        id=uuid4(),
        key="master-1",
        kind="video",
        role="angle",
        path="shows/1/master.mp4",
        stream_index=2,
        sample_rate=48000,
        sha256=None,
    )
    snapshot = track_refs.SourceSnapshot.of(source)
    assert snapshot == track_refs.SourceSnapshot(
        id=source.id,
        key="master-1",
        kind="video",
        role="angle",
        path="shows/1/master.mp4",
        stream_index=2,
        sample_rate=48000,
        sha256="",
    )
    assert snapshot.sha256 == ""
    assert snapshot.master_type == ""
    assert snapshot.stored_path == ""
    assert snapshot.bucket_key is None
    assert snapshot.canonical_paths == ()


def test_value_semantics() -> None:
    first = track_refs.SourceSnapshot(id=uuid4(), key="a", kind="audio")
    second = track_refs.SourceSnapshot(id=first.id, key="a", kind="audio")
    assert first == second
    assert hash(first) == hash(second)
    assert not hasattr(first, "__dict__")
    with pytest.raises(FrozenInstanceError):
        first.key = "b"


def test_minimal_construction_uses_trailing_defaults() -> None:
    snapshot = track_refs.SourceSnapshot(id=uuid4(), key="k", kind="audio")
    assert snapshot.role == ""
    assert snapshot.path == ""
    assert snapshot.stream_index is None
    assert snapshot.sample_rate is None
    assert snapshot.sha256 == ""
    assert snapshot.master_type == ""
    assert snapshot.stored_path == ""
    assert snapshot.bucket_key is None
    assert snapshot.canonical_paths == ()


def test_editor_projection_round_trips() -> None:
    snapshot = track_refs.SourceSnapshot(
        id=uuid4(),
        kind="video",
        key="angle-1",
        master_type="video/mp4",
        stored_path="shows/1/master.mp4",
        bucket_key="datasets/shows/1/master.mp4",
        canonical_paths=("/cache/master.mp4", "/datasets/shows/1/master.mp4"),
    )
    assert snapshot.master_type == "video/mp4"
    assert snapshot.stored_path == "shows/1/master.mp4"
    assert snapshot.bucket_key == "datasets/shows/1/master.mp4"
    assert snapshot.canonical_paths == (
        "/cache/master.mp4",
        "/datasets/shows/1/master.mp4",
    )


def test_track_refs_defines_exactly_one_source_snapshot() -> None:
    names = _class_names(_tree(_TRACK_REFS))
    assert names.count("SourceSnapshot") == 1
    assert "_SourceRef" not in names


def test_edit_sessions_has_no_private_source_copy() -> None:
    tree = _tree(_EDIT_SESSIONS)
    names = _class_names(tree)
    assert "_SourceRef" not in names
    assert "SourceSnapshot" not in names


@pytest.mark.parametrize("path", _CONSOLIDATED, ids=lambda path: path.stem)
def test_consolidated_surfaces_reuse_the_shared_snapshot(path: Path) -> None:
    tree = _tree(path)
    assert "_SourceRef" not in _class_names(tree)
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "app.services.track_refs"
        for alias in node.names
    }
    assert "SourceSnapshot" in imported


def test_no_private_source_copy_survives_anywhere_in_app() -> None:
    for path in sorted((_ROOT / "app").rglob("*.py")):
        assert "_SourceRef" not in _class_names(_tree(path)), path


def test_import_and_alias_ratchet() -> None:
    edit_tree = _tree(_EDIT_SESSIONS)
    imported = {
        alias.name
        for node in ast.walk(edit_tree)
        if isinstance(node, ast.ImportFrom) and node.module == "app.services.track_refs"
        for alias in node.names
    }
    assert "SourceSnapshot" in imported

    track_tree = _tree(_TRACK_REFS)
    aliases = [
        node
        for node in ast.walk(track_tree)
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "_SourceRef"
        and isinstance(node.value, ast.Name)
        and node.value.id == "SourceSnapshot"
    ]
    assert len(aliases) == 1
