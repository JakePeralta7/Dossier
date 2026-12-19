"""DB-free ratchets for dead private helpers left behind by refactors.

AST/source only: these tests never import the application package, so they
run under ``pytest --noconftest`` without a database. They pin both the
deletions in ``app.services.pensieve_seed`` (``_cleanup_stale``, its
``STALE_EXPORT_AGE_S`` constant and the ``shutil``/``time`` imports only it
used) and the surviving Pensieve seed surface.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PENSIEVE_SEED = ROOT / "app" / "services" / "pensieve_seed.py"
IDENTITY = ROOT / "app" / "services" / "identity.py"
LABELS = ROOT / "app" / "services" / "labels.py"


def _module() -> ast.Module:
    return _module_of(PENSIEVE_SEED)


def _module_of(source: Path) -> ast.Module:
    return ast.parse(source.read_text(encoding="utf-8"))


def _defined_functions(tree: ast.Module) -> set[str]:
    return {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _assigned_names(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
    return names


def test_dead_cleanup_helper_is_removed() -> None:
    assert "_cleanup_stale" not in _defined_functions(_module())


def test_dead_stale_age_constant_is_removed() -> None:
    tree = _module()
    loaded = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert "STALE_EXPORT_AGE_S" not in loaded
    assert "STALE_EXPORT_AGE_S" not in _assigned_names(tree)


def test_unused_imports_are_removed() -> None:
    tree = _module()
    imported = {
        alias.name.split(".")[0]
        for node in tree.body
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert "shutil" not in imported
    assert "time" not in imported


def test_surviving_seed_surface_stays() -> None:
    tree = _module()
    assert "_noop_progress" in _defined_functions(tree)
    assigned = _assigned_names(tree)
    for name in ("SHOW_V1", "PENSIEVE_APPLICATION_ID", "PENSIEVE_SHOW_SCHEMA_VERSION"):
        assert name in assigned, name


def test_dead_identity_alias_is_removed() -> None:
    names = _defined_functions(_module_of(IDENTITY))
    assert "_face_provenance_accepted" not in names
    assert "face_provenance_accepted" in names


def test_dead_label_writers_are_removed() -> None:
    names = _defined_functions(_module_of(LABELS))
    assert "_write_files" not in names
    assert "_write_if_changed" not in names
    assert "_noop_progress" in names


def test_dead_label_writer_imports_are_removed() -> None:
    tree = _module_of(LABELS)
    plain = {
        alias.name.split(".")[0]
        for node in tree.body
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert "shutil" not in plain
    from_names = {
        alias.name for node in tree.body if isinstance(node, ast.ImportFrom) for alias in node.names
    }
    assert {"Path", "file_digest", "publish_directory"}.isdisjoint(from_names)


def test_no_dead_helper_consumer_is_left() -> None:
    sources = {
        path: path.read_text(encoding="utf-8")
        for path in sorted((ROOT / "app").rglob("*.py"))
        if ".git" not in path.parts
    }
    for needle in ("_face_provenance_accepted", "_write_files", "_write_if_changed"):
        consumers = [
            str(path.relative_to(ROOT)) for path, text in sources.items() if needle in text
        ]
        assert consumers == [], f"{needle} still referenced by {consumers}"


def test_no_production_consumer_is_left() -> None:
    sources = {
        path: path.read_text(encoding="utf-8")
        for path in sorted((ROOT / "app").rglob("*.py"))
        if ".git" not in path.parts
    }
    for needle in ("_cleanup_stale", "STALE_EXPORT_AGE_S"):
        consumers = [
            str(path.relative_to(ROOT)) for path, text in sources.items() if needle in text
        ]
        assert consumers == [], f"{needle} still referenced by {consumers}"
