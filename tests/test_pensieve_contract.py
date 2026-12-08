"""Contract test: Dossier's frozen Pensieve schema matches a real checkout.

Dossier deliberately does not depend on Pensieve, so this test is opt-in:
set ``PENSIEVE_SRC`` to a Pensieve checkout (its root or ``src`` directory)
and it imports the store modules from that checkout and compares them to the
frozen copy in :mod:`app.services.pensieve`. Without the variable it skips.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path

import pytest

from app.services.pensieve import (
    PENSIEVE_APPLICATION_ID,
    PENSIEVE_SHOW_SCHEMA_VERSION,
    SHOW_V1,
)


def _store_dir() -> Path:
    variable = os.environ.get("PENSIEVE_SRC")
    if not variable:
        pytest.skip(
            "PENSIEVE_SRC is not set; point it at a Pensieve checkout to run "
            "the schema contract test"
        )
    root = Path(variable)
    candidates = [root / "pensieve" / "store", root / "src" / "pensieve" / "store"]
    for candidate in candidates:
        if (candidate / "schema.py").is_file() and (candidate / "db.py").is_file():
            return candidate
    pytest.fail(
        f"PENSIEVE_SRC={variable!r} does not contain a pensieve/store "
        "with schema.py and db.py"
    )


def _load(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _normalise(ddl: str) -> str:
    """Ignore comments and layout; compare the statements that actually run."""

    lines = []
    for line in ddl.splitlines():
        code = line.split("--", 1)[0].strip()
        if code:
            lines.append(code)
    return " ".join(" ".join(lines).split())


def test_frozen_schema_matches_the_pensieve_checkout() -> None:
    store = _store_dir()
    package_name = "_dossier_pensieve_contract"
    package = types.ModuleType(package_name)
    package.__path__ = [str(store)]
    sys.modules[package_name] = package
    try:
        db = _load(f"{package_name}.db", store / "db.py")
        schema = _load(f"{package_name}.schema", store / "schema.py")
    finally:
        for name in (
            f"{package_name}.schema",
            f"{package_name}.db",
            package_name,
        ):
            sys.modules.pop(name, None)

    assert db.APPLICATION_ID == PENSIEVE_APPLICATION_ID
    assert schema.SHOW_SCHEMA_VERSION == PENSIEVE_SHOW_SCHEMA_VERSION
    assert _normalise(schema.SHOW_V1) == _normalise(SHOW_V1)
