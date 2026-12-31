"""CI and Dependabot parity for the MCP project.

Workflow job/step parsing and required-gate comparison come from the
exact-pinned ``quoin_devtools.ci_parity`` package. This file keeps the MCP
host invariants: the dedicated CI job and working directory, its documented
gates, full-SHA action pins and Dependabot coverage.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from quoin_devtools.ci_parity import (
    missing_required,
    normalize_command,
    parse_workflow_steps,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parents[1]
CI = REPO_ROOT / ".github" / "workflows" / "ci.yml"
DEPENDABOT = REPO_ROOT / ".github" / "dependabot.yml"

EXPECTED_GATES = (
    "uv lock --check",
    "uv sync --frozen --group dev",
    "uv run ruff check .",
    "uv run ruff format --check .",
    "uv run mypy src",
    "uv run pytest -q",
    "uv build",
)


def _ci_text() -> str:
    return CI.read_text(encoding="utf-8")


def _mcp_steps():
    return [step for step in parse_workflow_steps(_ci_text()) if step.job == "dossier-mcp"]


def _ci() -> dict:
    return yaml.safe_load(_ci_text())


def test_ci_has_the_mcp_job_in_the_right_directory() -> None:
    steps = _mcp_steps()
    assert steps, "parsed no run steps for the dossier-mcp job"
    assert {step.cwd for step in steps} == {"mcp/dossier-mcp"}


def test_ci_runs_every_documented_gate() -> None:
    commands = [normalize_command(step.command) for step in _mcp_steps()]
    assert commands
    assert missing_required(commands, EXPECTED_GATES) == []


def test_ci_actions_are_pinned_by_full_sha() -> None:
    # Action references are outside ci_parity's run-step scope, so this host
    # check keeps the YAML traversal for `uses`.
    for job in _ci()["jobs"].values():
        for step in job.get("steps", []):
            reference = step.get("uses")
            if not reference:
                continue
            assert "@" in reference, reference
            sha = reference.rsplit("@", 1)[1]
            assert len(sha) == 40, reference


def test_dependabot_covers_the_mcp_project() -> None:
    config = yaml.safe_load(DEPENDABOT.read_text(encoding="utf-8"))
    entries = {(entry["package-ecosystem"], entry["directory"]) for entry in config["updates"]}
    assert ("uv", "/mcp/dossier-mcp") in entries
    # The MCP Dockerfile lives in the shared root-context docker/ directory.
    assert ("docker", "/docker") in entries
