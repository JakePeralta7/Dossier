"""DB-free AST ratchets for the dead snapshot helpers in track_refs.

Pins dossier-code-reuse F10 (dead leftovers from refactors look live):
``_write_json`` and ``_read_text`` had zero references, and removing them
cascades to the private ``_write_text`` they called. The tests parse source
instead of importing app, so they run with ``--noconftest`` and never touch
the database.
"""

from __future__ import annotations

import ast
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_TRACK_REFS = _ROOT / "app" / "services" / "track_refs.py"
_APP = _ROOT / "app"

_DEAD_HELPERS = frozenset({"_write_json", "_read_text", "_write_text"})
_REMOVED_IMPORTS = (
    ("json", None),
    ("anyio", None),
    ("functools", "partial"),
    ("pathlib", "Path"),
    ("app.services.paths", "analysis_file"),
)


def _tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _app_trees() -> list[tuple[Path, ast.Module]]:
    return [(path, _tree(path)) for path in sorted(_APP.rglob("*.py"))]


def _function_names(tree: ast.Module) -> set[str]:
    return {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _loaded_names(tree: ast.Module) -> set[str]:
    """Every name read anywhere: plain loads plus attribute reads."""
    names = {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }
    names.update(
        node.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load)
    )
    return names


def _imported_names(tree: ast.Module) -> set[tuple[str, str | None]]:
    """(module, imported name) pairs; a plain import has name None."""
    pairs: set[tuple[str, str | None]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            pairs.update((alias.name, None) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            pairs.update((module, alias.name) for alias in node.names)
    return pairs


def _class_defs(tree: ast.Module) -> dict[str, ast.ClassDef]:
    return {node.name: node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}


def test_dead_helpers_are_removed_from_track_refs() -> None:
    names = _function_names(_tree(_TRACK_REFS))
    assert names & _DEAD_HELPERS == set()


def test_write_text_cascade_is_gone_everywhere() -> None:
    assert "_write_text" not in _function_names(_tree(_TRACK_REFS))
    for path, tree in _app_trees():
        assert "_write_text" not in _loaded_names(tree), path


def test_dead_helper_imports_are_removed() -> None:
    imported = _imported_names(_tree(_TRACK_REFS))
    for pair in _REMOVED_IMPORTS:
        assert pair not in imported, pair


def test_no_consumers_anywhere_in_app() -> None:
    for path, tree in _app_trees():
        loaded = _loaded_names(tree)
        assert "_write_json" not in loaded, path
        assert "_read_text" not in loaded, path


def test_surviving_surface_is_intact() -> None:
    tree = _tree(_TRACK_REFS)
    names = _function_names(tree)
    assert {"_noop_progress", "_is_number"} <= names
    classes = _class_defs(tree)
    assert "_TrackDraft" in classes
    assert "SourceSnapshot" in classes
    decorators = [ast.unparse(decorator) for decorator in classes["SourceSnapshot"].decorator_list]
    assert any(
        decorator == "dataclass" or decorator.startswith("dataclass(") for decorator in decorators
    )
    imported = _imported_names(tree)
    assert ("typing", "Any") in imported
    assert ("numpy", None) in imported


def test_track_refs_module_compiles() -> None:
    source = _TRACK_REFS.read_text(encoding="utf-8")
    compile(source, str(_TRACK_REFS), "exec")
