"""Static checks for the operator-gated GHCR workflow (it is never run here)."""

from __future__ import annotations

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parents[1]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "publish-dossier-mcp.yml"


def _workflow() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _triggers(workflow: dict) -> dict:
    # PyYAML resolves the YAML 1.1 boolean key `on` to True.
    return workflow.get("on") or workflow.get(True) or {}


def test_tag_gated() -> None:
    assert _triggers(_workflow()) == {"push": {"tags": ["dossier-mcp-v*"]}}


def test_operator_environment_gates_the_push() -> None:
    publish = _workflow()["jobs"]["publish"]
    assert publish["environment"]["name"] == "ghcr-dossier-mcp"


def test_packages_write_is_scoped_to_the_publish_job() -> None:
    workflow = _workflow()
    assert workflow["permissions"] == {"contents": "read"}
    publish = workflow["jobs"]["publish"]
    assert publish["permissions"] == {"contents": "read", "packages": "write"}


def test_no_floating_latest_tag() -> None:
    assert ":latest" not in WORKFLOW.read_text(encoding="utf-8")


def test_uses_the_mcp_dockerfile_and_repo_root_context() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "docker/dossier-mcp.Dockerfile" in text
    assert "docker build" in text


def test_version_check_covers_both_version_sources() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "pyproject.toml" in text
    assert "src/dossier_mcp/_version.py" in text
    assert 'test "$tag" = "$pyproject"' in text
    assert 'test "$tag" = "$packaged"' in text


def test_workflow_file_ends_with_a_newline() -> None:
    assert WORKFLOW.read_bytes().endswith(b"\n")


def test_actions_are_pinned_by_full_sha() -> None:
    for line in WORKFLOW.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped.startswith("- uses:") and not stripped.startswith("uses:"):
            continue
        reference = stripped.split("uses:", 1)[1].split("#")[0].strip()
        assert "@" in reference, reference
        sha = reference.rsplit("@", 1)[1]
        assert len(sha) == 40 and all(char in "0123456789abcdef" for char in sha), reference
