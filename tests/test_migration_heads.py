"""Single-head guard over the Alembic revision tree (DT9).

Mirrors the fleet pattern (Gateway ``test_migration_heads`` / Dispatch
T58): exactly one head may exist, and the guard must provably fail on
a two-head tree. The two-head fixture is built only under ``tmp_path``
-- the committed ``migrations/versions/`` tree is never touched.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from alembic.config import Config
from alembic.script import ScriptDirectory

ROOT = Path(__file__).resolve().parents[1]
MIGRATIONS_DIR = ROOT / "migrations"

_FIXTURE_REVISION = '''"""DT9 two-head fixture (tmp_path only, never committed)."""

revision = "9999"
down_revision = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
'''


def _assert_single_head(script_location: Path) -> list[str]:
    """Return the heads of the tree at *script_location*, requiring one."""
    config = Config()
    config.set_main_option("script_location", str(script_location))
    heads = ScriptDirectory.from_config(config).get_heads()
    assert len(heads) == 1, f"expected exactly one migration head, found {heads}"
    return heads


def test_migration_history_has_single_head() -> None:
    heads = _assert_single_head(MIGRATIONS_DIR)
    assert heads  # the helper already required exactly one


def test_single_head_guard_fails_on_a_two_head_tree(tmp_path: Path) -> None:
    copied = tmp_path / "migrations"
    shutil.copytree(MIGRATIONS_DIR, copied, ignore=shutil.ignore_patterns("__pycache__"))
    (copied / "versions" / "9999_dt9_two_head_fixture.py").write_text(
        _FIXTURE_REVISION, encoding="utf-8"
    )
    config = Config()
    config.set_main_option("script_location", str(copied))
    assert len(ScriptDirectory.from_config(config).get_heads()) == 2
    with pytest.raises(AssertionError, match="exactly one migration head"):
        _assert_single_head(copied)
