"""DB-free consumer scans for dead private helpers left behind by refactors.

AST/source only: these tests never import the application package, so they
run under ``pytest --noconftest`` without a database. They keep the durable
invariant that removed helpers stay unreferenced anywhere in ``app/``.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _app_sources() -> dict[Path, str]:
    return {
        path: path.read_text(encoding="utf-8")
        for path in sorted((ROOT / "app").rglob("*.py"))
        if ".git" not in path.parts
    }


def test_no_dead_helper_consumer_is_left() -> None:
    sources = _app_sources()
    for needle in ("_face_provenance_accepted", "_write_files", "_write_if_changed"):
        consumers = [
            str(path.relative_to(ROOT)) for path, text in sources.items() if needle in text
        ]
        assert consumers == [], f"{needle} still referenced by {consumers}"


def test_no_production_consumer_is_left() -> None:
    sources = _app_sources()
    for needle in ("_cleanup_stale", "STALE_EXPORT_AGE_S"):
        consumers = [
            str(path.relative_to(ROOT)) for path, text in sources.items() if needle in text
        ]
        assert consumers == [], f"{needle} still referenced by {consumers}"
