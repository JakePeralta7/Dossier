"""Static Dockerfile checks (Docker is not used in this task)."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parents[1]
DOCKERFILE = PROJECT_ROOT / "Dockerfile"


def _text() -> str:
    return DOCKERFILE.read_text(encoding="utf-8")


def test_base_images_are_digest_pinned() -> None:
    froms = [line for line in _text().splitlines() if line.startswith("FROM ")]
    assert len(froms) >= 2
    for line in froms:
        assert "@sha256:" in line, line
        assert ":latest" not in line, line


def test_python_floor_matches_the_repo() -> None:
    assert "python:3.14-slim@" in _text()


def test_builder_copies_the_path_source_client() -> None:
    text = _text()
    assert "COPY clients/python/pyproject.toml" in text
    assert "COPY clients/python/src" in text


def test_build_context_is_the_repo_root() -> None:
    assert "docker build -f mcp/dossier-mcp/Dockerfile" in _text()


def test_runs_as_non_root() -> None:
    users = [line for line in _text().splitlines() if line.startswith("USER ")]
    assert users
    assert users[-1].split()[1] != "root"


def test_entrypoint_runs_the_stdio_server() -> None:
    assert 'ENTRYPOINT ["python", "-m", "dossier_mcp"]' in _text()


def test_no_env_file_or_secret_is_copied() -> None:
    text = _text()
    assert ".env" not in text
    assert "secrets/" not in text


def test_root_dockerignore_keeps_the_mcp_and_client_contexts() -> None:
    entries = {
        line.strip()
        for line in (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    assert "mcp" not in entries
    assert "mcp/" not in entries
    assert "clients" not in entries
    assert "clients/" not in entries
