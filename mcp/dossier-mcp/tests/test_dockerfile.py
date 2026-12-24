"""Static Dockerfile checks (Docker is not used in this task)."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parents[1]
DOCKERFILE = REPO_ROOT / "docker" / "dossier-mcp.Dockerfile"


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
    assert "docker build -f docker/dossier-mcp.Dockerfile" in _text()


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


def _ignore_entries(path: Path) -> set[str]:
    return {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }


def test_root_dockerignore_keeps_the_mcp_and_client_contexts() -> None:
    entries = _ignore_entries(REPO_ROOT / ".dockerignore")
    assert "mcp" not in entries
    assert "mcp/" not in entries
    assert "clients" not in entries
    assert "clients/" not in entries


def test_root_dockerignore_excludes_mcp_local_build_output() -> None:
    entries = _ignore_entries(REPO_ROOT / ".dockerignore")
    assert "mcp/dossier-mcp/.venv" in entries
    assert "mcp/dossier-mcp/dist" in entries


def test_only_an_effective_dockerignore_exists() -> None:
    # BuildKit reads docker/dossier-mcp.Dockerfile.dockerignore for this
    # Dockerfile (falling back to the repo-root .dockerignore), never
    # mcp/dossier-mcp/.dockerignore. A stale one there is misleading and once
    # excluded uv.lock, which the Dockerfile copies.
    assert not (PROJECT_ROOT / ".dockerignore").exists()
    assert not (DOCKERFILE.parent / "Dockerfile.dockerignore").exists()
    dockerfile_ignore = DOCKERFILE.with_name(DOCKERFILE.name + ".dockerignore")
    assert dockerfile_ignore.is_file()
    entries = _ignore_entries(dockerfile_ignore)
    assert "uv.lock" not in entries
    assert "mcp/dossier-mcp/uv.lock" not in entries
    assert "clients/python" not in entries
    assert "mcp/dossier-mcp" not in entries
