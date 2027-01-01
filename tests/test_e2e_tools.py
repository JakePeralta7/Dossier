"""Fail-closed database guard tests for the real-backend E2E tooling."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
SEED = ROOT / "tools" / "e2e" / "seed.py"
RUNNER = ROOT / "tools" / "e2e" / "run_real_journey.py"
NON_TEST_URL = "postgresql+psycopg://dossier:e2e-secret-pw@127.0.0.1:59999/dossier"


@pytest.fixture(scope="session", autouse=True)
def migrated_database() -> None:
    """These checks are pure subprocess/module reads; skip conftest's PG migration."""


def _load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _clean_env(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    monkeypatch.delenv("DOSSIER_TEST_ALLOW_DESTRUCTIVE", raising=False)
    env = os.environ.copy()
    env.pop("DOSSIER_TEST_ALLOW_DESTRUCTIVE", None)
    return env


@pytest.mark.parametrize(("path", "name"), [(SEED, "e2e_seed"), (RUNNER, "e2e_runner")])
def test_guard_rejects_non_disposable_database_without_echoing_credentials(
    path: Path, name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clean_env(monkeypatch)
    module = _load(path, name)
    with pytest.raises(ValueError) as excinfo:
        module.require_e2e_database_url(NON_TEST_URL)
    message = str(excinfo.value)
    assert "_test" in message
    assert "e2e-secret-pw" not in message


def test_guard_allows_explicit_destructive_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOSSIER_TEST_ALLOW_DESTRUCTIVE", "1")
    module = _load(SEED, "e2e_seed_override")
    assert module.require_e2e_database_url(NON_TEST_URL) == NON_TEST_URL
    monkeypatch.delenv("DOSSIER_TEST_ALLOW_DESTRUCTIVE", raising=False)
    with pytest.raises(ValueError):
        module.require_e2e_database_url(NON_TEST_URL)


def _run(script: Path, args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    typed_args: list[Any] = [sys.executable, str(script), *args]
    return subprocess.run(
        typed_args,
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_seed_cli_rejects_non_test_database_before_migrations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _clean_env(monkeypatch)
    result = _run(
        SEED,
        [
            "--database-url",
            NON_TEST_URL,
            "--issuer",
            "http://127.0.0.1:41901",
            "--client-id",
            "dossier-e2e",
            "--redirect-uri",
            "http://127.0.0.1:4188/api/auth/oidc/callback",
            "--config-dir",
            str(tmp_path / "config"),
        ],
        env,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 2
    assert "_test" in output
    assert "e2e-secret-pw" not in output
    assert "Context impl PostgresqlImpl" not in output


def test_runner_rejects_non_test_database_before_web_or_provider_checks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _clean_env(monkeypatch)
    result = _run(RUNNER, ["--database-url", NON_TEST_URL], env)
    output = result.stdout + result.stderr
    assert result.returncode == 2
    assert "_test" in output
    assert "e2e-secret-pw" not in output
    assert "web/dist is missing" not in output
