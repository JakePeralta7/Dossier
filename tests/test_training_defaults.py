"""EAB-7: one canonical database-URL default for the train profile.

Training is a separate environment that must never import ``app/``, so the
default DSN lives once in ``dossier_training/defaults.py`` and every other
training module imports it. The scans read sources with ``ast`` instead of
importing the package, so they stay DB-free (and run under ``--noconftest``).
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "training" / "dossier_training"
DEFAULTS = TRAINING / "defaults.py"


def _canonical_default() -> str:
    """The single DEFAULT_DATABASE_URL assignment in the canonical module."""

    tree = ast.parse(DEFAULTS.read_text(encoding="utf-8"))
    values = [
        node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Constant)
        and any(
            isinstance(target, ast.Name) and target.id == "DEFAULT_DATABASE_URL"
            for target in node.targets
        )
    ]
    assert len(values) == 1, f"expected one DEFAULT_DATABASE_URL in {DEFAULTS}, got {values}"
    return values[0]


def test_database_url_literal_has_one_owner() -> None:
    canonical = _canonical_default()
    offenders = [
        f"{path.relative_to(ROOT)}:{node.lineno}"
        for path in sorted(TRAINING.rglob("*.py"))
        if path != DEFAULTS and "vendor" not in path.parts
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Constant) and node.value == canonical
    ]
    assert offenders == [], f"duplicate DEFAULT_DATABASE_URL literal at {offenders}"


def test_every_former_owner_imports_the_canonical_default() -> None:
    importers = {
        "storage.py": "from .defaults import DEFAULT_DATABASE_URL",
        "worker.py": "from .defaults import DEFAULT_DATABASE_URL",
        "asd/export.py": "from ..defaults import DEFAULT_DATABASE_URL",
        "voice/ecapa.py": "from ..defaults import DEFAULT_DATABASE_URL",
        "voice/export.py": "from ..defaults import DEFAULT_DATABASE_URL",
    }
    for relative, statement in importers.items():
        text = (TRAINING / relative).read_text(encoding="utf-8")
        assert statement in text, f"{relative} no longer imports the canonical default"


def test_train_worker_and_storage_share_the_canonical_default() -> None:
    pytest.importorskip("dossier_training")
    from dossier_training import defaults, storage, worker

    assert worker.DEFAULT_DATABASE_URL == defaults.DEFAULT_DATABASE_URL
    assert storage.DEFAULT_DATABASE_URL == defaults.DEFAULT_DATABASE_URL
