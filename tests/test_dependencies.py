"""Runtime dependency guard: OIDC provider libraries must stay in [project].dependencies.

Textual assertions (mirroring Dispatch's test_version_trains guard): httpx
and joserfc serve runtime OIDC provider calls, so shipped --no-dev images
need them; moving either back to the dev-only extra fails here.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT_PATH = ROOT / "pyproject.toml"


@pytest.fixture(scope="session", autouse=True)
def migrated_database() -> None:
    """These checks are pure file reads; skip conftest's PG migration."""


def _pyproject() -> dict[str, Any]:
    return tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))


def _dependency_name(requirement: str) -> str:
    name = re.split(r"[\[<>=!~;\s]", requirement, maxsplit=1)[0]
    return re.sub(r"[-_.]+", "-", name).lower()


def _runtime_dependencies() -> list[str]:
    return [str(item) for item in _pyproject()["project"].get("dependencies", [])]


def _runtime_requirement(name: str) -> str | None:
    for requirement in _runtime_dependencies():
        if _dependency_name(requirement) == name:
            return requirement
    return None


def test_httpx_is_a_runtime_dependency_and_not_dev_only() -> None:
    runtime = _runtime_dependencies()
    matching = [item for item in runtime if _dependency_name(item) == "httpx"]
    assert len(matching) == 1, f"expected one runtime httpx requirement, got {matching!r}"
    assert matching[0] == "httpx>=0.28"
    dev = _pyproject()["project"]["optional-dependencies"]["dev"]
    assert all(_dependency_name(str(item)) != "httpx" for item in dev)


def test_authlib_is_an_exact_runtime_dependency_and_not_dev_only() -> None:
    runtime = _runtime_dependencies()
    matching = [item for item in runtime if _dependency_name(item) == "authlib"]
    assert len(matching) == 1, f"expected one runtime authlib requirement, got {matching!r}"
    assert matching[0] == "authlib==1.9.12"
    dev = _pyproject()["project"]["optional-dependencies"]["dev"]
    assert all(_dependency_name(str(item)) != "authlib" for item in dev)


def test_joserfc_is_a_pinned_runtime_dependency_and_not_dev_only() -> None:
    runtime = _runtime_dependencies()
    matching = [item for item in runtime if _dependency_name(item) == "joserfc"]
    assert len(matching) == 1, f"expected one runtime joserfc requirement, got {matching!r}"
    assert matching[0] == "joserfc>=1.8.0,<2"
    dev = _pyproject()["project"]["optional-dependencies"]["dev"]
    assert all(_dependency_name(str(item)) != "joserfc" for item in dev)
