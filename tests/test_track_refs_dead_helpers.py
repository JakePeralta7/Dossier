"""DB-free AST ratchet for the dead snapshot helpers in track_refs.

Pins dossier-code-reuse F10 (dead leftovers from refactors look live): the
removed helpers must stay unreferenced anywhere in ``app/``. Parses source
instead of importing app, so it runs with ``--noconftest`` and never touches
the database.
"""

from __future__ import annotations

import ast
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_APP = _ROOT / "app"

_DEAD_HELPERS = ("_write_json", "_read_text", "_write_text")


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


def _function_names(tree: ast.Module) -> set[str]:
    return {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def test_no_consumers_or_definitions_anywhere_in_app() -> None:
    for path in sorted(_APP.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        loaded = _loaded_names(tree)
        defined = _function_names(tree)
        for needle in _DEAD_HELPERS:
            assert needle not in loaded, (path, needle, "consumer")
            # A re-added definition with no caller would otherwise slip past a
            # loaded-name-only scan; dead leftovers look live simply by existing.
            assert needle not in defined, (path, needle, "definition")
