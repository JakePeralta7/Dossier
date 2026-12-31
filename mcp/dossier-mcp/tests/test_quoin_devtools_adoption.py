"""Adoption contract for shared ``quoin-devtools`` dev/CI tooling in dossier-mcp.

``mcp/dossier-mcp`` is its own uv project with its own manifest and lockfile, so
the exact dev-group pin lives here rather than in the root Dossier project.
Generic workflow/job/step parsing and required-gate comparison come from
``quoin_devtools.ci_parity``; the MCP test keeps its host-specific job,
working-directory, action-pin and Dependabot checks.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYPROJECT_PATH = PROJECT_ROOT / "pyproject.toml"
LOCK_PATH = PROJECT_ROOT / "uv.lock"
CI_PARITY_TEST = PROJECT_ROOT / "tests" / "test_ci_parity.py"


def _dependency_name(requirement: str) -> str:
    name = re.split(r"[\[<>=!~;\s]", requirement, maxsplit=1)[0]
    return re.sub(r"[-_.]+", "-", name).lower()


def test_quoin_devtools_is_an_exact_dev_pin_in_the_mcp_project() -> None:
    project = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    runtime = [str(item) for item in project["project"].get("dependencies", [])]
    assert all(_dependency_name(item) != "quoin-devtools" for item in runtime)
    dev = project["dependency-groups"]["dev"]
    matching = [str(item) for item in dev if _dependency_name(str(item)) == "quoin-devtools"]
    assert matching == ["quoin-devtools==0.1.0"]
    assert "quoin-devtools" not in project.get("tool", {}).get("uv", {}).get("sources", {})


def test_mcp_lockfile_pins_the_published_quoin_devtools_artifact() -> None:
    lock_text = LOCK_PATH.read_text(encoding="utf-8")
    assert "quoin_devtools-0.1.0-py3-none-any.whl" in lock_text
    lock = tomllib.loads(lock_text)
    packages = [entry for entry in lock["package"] if entry["name"] == "quoin-devtools"]
    assert len(packages) == 1
    package = packages[0]
    assert package["version"] == "0.1.0"
    assert package["source"] == {"registry": "https://pypi.org/simple"}
    assert package.get("dependencies", []) == []
    assert package["wheels"], "uv.lock carries no hashed wheel for quoin-devtools"
    assert package["sdist"], "uv.lock carries no hashed sdist for quoin-devtools"

    mcp = next(entry for entry in lock["package"] if entry["name"] == "dossier-mcp")
    assert {"name": "quoin-devtools"} in mcp["dev-dependencies"]["dev"]
    assert [
        requirement
        for requirement in mcp["metadata"]["requires-dev"]["dev"]
        if requirement["name"] == "quoin-devtools"
    ] == [{"name": "quoin-devtools", "specifier": "==0.1.0"}]


def test_ci_parity_tests_delegate_generic_parsing_to_package() -> None:
    source = CI_PARITY_TEST.read_text(encoding="utf-8")
    assert "from quoin_devtools.ci_parity import" in source
    for symbol in ("missing_required", "normalize_command", "parse_workflow_steps"):
        assert symbol in source, symbol
    for duplicate in (
        "def _parse_workflow",
        "def _block_scalar",
        "def _run_commands",
        "_RUN_LINE =",
        '["defaults"]',
    ):
        assert duplicate not in source, duplicate
