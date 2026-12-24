"""CI and Dependabot parity for the MCP project."""

from __future__ import annotations

from pathlib import Path

import yaml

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


def _ci() -> dict:
    return yaml.safe_load(CI.read_text(encoding="utf-8"))


def test_ci_has_the_mcp_job_in_the_right_directory() -> None:
    job = _ci()["jobs"]["dossier-mcp"]
    assert job["defaults"]["run"]["working-directory"] == "mcp/dossier-mcp"


def test_ci_runs_every_documented_gate() -> None:
    job = _ci()["jobs"]["dossier-mcp"]
    commands = "\n".join(step.get("run", "") for step in job["steps"])
    for gate in EXPECTED_GATES:
        assert gate in commands, gate


def test_ci_actions_are_pinned_by_full_sha() -> None:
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
