"""Contract tests for the shared ``SourceSnapshot`` value object.

DB-free: this pins the one-class invariant, the field contract, the ``of``
mapping, the downstream manifest/digest behavior and the ast ratchets so a
removed field, a dropped mapping or a resurrected private copy fails loudly.
"""

from __future__ import annotations

import ast
from dataclasses import MISSING, fields, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest

from app.core.enums import SourceKind
from app.models.source import Source
from app.services import edit_build, edit_sessions, track_refs, workcache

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


def _source(**overrides: Any) -> Source:
    values: dict[str, Any] = {
        "id": uuid4(),
        "episode_id": uuid4(),
        "kind": SourceKind.ANGLE,
        "key": "program",
        "path": "shows/ep/angles/program.mp4",
        "role": "program",
        "stream_index": 2,
        "sample_rate": 48000,
        "sha256": "a" * 64,
    }
    values.update(overrides)
    return Source(**values)


def test_of_snapshots_source_and_stays_detached_from_later_mutation() -> None:
    source = _source()
    snapshot = track_refs.SourceSnapshot.of(source)
    assert snapshot == track_refs.SourceSnapshot(
        id=source.id,
        key="program",
        kind="angle",
        role="program",
        path="shows/ep/angles/program.mp4",
        stream_index=2,
        sample_rate=48000,
        sha256="a" * 64,
    )
    # The snapshot must outlive the read phase: later ORM attribute changes
    # never leak back into the detached projection.
    source.key = "renamed"
    source.path = "shows/ep/angles/other.mp4"
    source.role = "angle"
    source.stream_index = 0
    source.sample_rate = 44100
    source.sha256 = "b" * 64
    assert snapshot.key == "program"
    assert snapshot.path == "shows/ep/angles/program.mp4"
    assert snapshot.role == "program"
    assert snapshot.stream_index == 2
    assert snapshot.sample_rate == 48000
    assert snapshot.sha256 == "a" * 64


def test_of_normalizes_missing_digest_and_drops_editor_extensions() -> None:
    source = SimpleNamespace(
        id=uuid4(),
        key="mic-1",
        kind="mic",
        role="",
        path="shows/ep/mics/mic1.wav",
        stream_index=None,
        sample_rate=None,
        sha256=None,
        master_type="audio/wav",
        stored_path="shows/ep/mics/mic1.wav",
        bucket_key="datasets/shows/ep/mics/mic1.wav",
        canonical_paths=("/cache/mic1.wav",),
    )
    snapshot = track_refs.SourceSnapshot.of(source)
    assert snapshot.sha256 == ""
    assert snapshot.master_type == ""
    assert snapshot.stored_path == ""
    assert snapshot.bucket_key is None
    assert snapshot.canonical_paths == ()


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


def test_generated_snapshots_drive_manifest_and_sibling_digest_map() -> None:
    source = _source()
    sibling = _source(
        id=uuid4(),
        kind=SourceKind.MIC,
        key="program-mic",
        role="",
        stream_index=1,
        sample_rate=None,
        sha256="",
    )
    other = _source(
        id=uuid4(),
        key="angle-2",
        path="shows/ep/angles/angle-2.mp4",
        sha256="c" * 64,
    )
    snapshots = [track_refs.SourceSnapshot.of(item) for item in (source, sibling, other)]

    assert edit_build._manifest_record(snapshots[0]) == {
        "id": str(source.id),
        "kind": "angle",
        "key": "program",
        "path": "shows/ep/angles/program.mp4",
        "sha256": "a" * 64,
    }
    # Sibling rows share one master file and the stream row carries no digest:
    # the map must pick the non-empty sibling digest regardless of row order.
    assert workcache._sha_by_path([snapshots[1], snapshots[0], snapshots[2]]) == {
        "shows/ep/angles/program.mp4": "a" * 64,
        "shows/ep/angles/angle-2.mp4": "c" * 64,
    }


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("key", "other-key"),
        ("kind", SourceKind.MIC),
        ("role", "angle"),
        ("path", "shows/ep/angles/other.mp4"),
        ("stream_index", None),
        ("sample_rate", 44100),
        ("sha256", "b" * 64),
    ],
)
def test_snapshot_diff_detects_changed_source_field(field: str, value: object) -> None:
    source = _source()
    changed = _source(id=source.id, **{field: value})
    assert track_refs.SourceSnapshot.of(changed) != track_refs.SourceSnapshot.of(source)


def test_snapshot_diff_detects_changed_id() -> None:
    source = _source()
    changed = _source(id=uuid4())
    assert track_refs.SourceSnapshot.of(changed) != track_refs.SourceSnapshot.of(source)


def test_snapshot_diff_detects_changed_editor_extensions() -> None:
    snapshot = track_refs.SourceSnapshot(
        id=uuid4(),
        kind="video",
        key="angle-1",
        master_type="video/mp4",
        stored_path="shows/1/master.mp4",
        bucket_key="datasets/shows/1/master.mp4",
        canonical_paths=("/cache/master.mp4", "/datasets/shows/1/master.mp4"),
    )
    for change in (
        {"master_type": "video/webm"},
        {"stored_path": "shows/1/other.mp4"},
        {"bucket_key": "datasets/shows/1/other.mp4"},
        {"canonical_paths": ("/cache/other.mp4",)},
    ):
        assert replace(snapshot, **change) != snapshot


def test_break_probe_dropped_digest_is_detected_by_manifest_and_digest_map() -> None:
    """Negative probe: a snapshot that loses its digest must change behavior.

    Proves the generation assertions above are not shape-only: dropping the
    digest changes both the manifest record and the cache digest map.
    """

    source = _source()
    good = track_refs.SourceSnapshot.of(source)
    broken = replace(good, sha256="")
    assert edit_build._manifest_record(good)["sha256"] == "a" * 64
    assert edit_build._manifest_record(broken)["sha256"] != "a" * 64
    assert workcache._sha_by_path([good]) == {"shows/ep/angles/program.mp4": "a" * 64}
    assert workcache._sha_by_path([broken]) == {}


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
