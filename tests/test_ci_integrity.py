"""CI integrity guards.

Ported from Ampy3's ``tests/test_ci_integrity.py``, trimmed to the guards
that apply to Dossier's single ``ci.yml``: the top-level ``permissions``
restriction must stay read-only, every job must carry a timeout, and the
concurrency group must stay present so superseded runs cancel. The
lockfile and pinned-audit guards keep the Wave 0 CI gates from drifting.
"""

from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session", autouse=True)
def migrated_database() -> None:
    """These checks are pure file reads; skip conftest's PG migration.

    Module-local override of the autouse session fixture in
    ``tests/conftest.py`` so this file also runs without Postgres. Other
    test modules still resolve to the real migrated-database fixture.
    """


def _ci() -> dict:
    return yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text())


def _ci_text() -> str:
    return (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")


def test_ci_top_level_permissions_are_read_only():
    assert _ci()["permissions"] == {"contents": "read"}


def test_ci_every_job_has_a_timeout():
    for name, job in _ci()["jobs"].items():
        assert "timeout-minutes" in job, f"job {name} has no timeout-minutes"


def test_ci_concurrency_present():
    concurrency = _ci()["concurrency"]
    assert concurrency["group"]
    assert concurrency["cancel-in-progress"] is True


def test_ci_backend_checks_lockfile_before_install():
    ci_text = _ci_text()
    assert "uv lock --check" in ci_text
    assert ci_text.index("uv lock --check") < ci_text.index("uv sync --frozen")


def test_ci_dependency_audit_is_pinned():
    assert "dependency-audit" in _ci()["jobs"]
    assert "pip-audit==2.10.1" in _ci_text()
