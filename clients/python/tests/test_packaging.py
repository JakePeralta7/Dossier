"""Packaging shape: metadata, wheel contents, CI and the publish gate."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

import pytest
from quoin_devtools import client as shared_client

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_DIR.parents[1]
PYPROJECT = tomllib.loads((PROJECT_DIR / "pyproject.toml").read_text(encoding="utf-8"))


def load_script(name: str):
    path = PROJECT_DIR / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_project_metadata() -> None:
    project = PYPROJECT["project"]
    assert project["name"] == "dossier-client"
    assert project["version"] == "0.1.0"
    assert project["requires-python"] == ">=3.14"
    dependencies = project["dependencies"]
    joined = " ".join(dependencies)
    assert "httpx" in joined
    assert "pydantic" in joined
    assert "quoin-client==0.1.0" in dependencies
    assert dependencies.count("quoin-client==0.1.0") == 1
    assert not any(
        dep.startswith("quoin-client @") or "/quoin-client" in dep for dep in dependencies
    )
    assert not any("file://" in dep for dep in dependencies)


def test_project_is_not_a_uv_workspace() -> None:
    assert "workspace" not in PYPROJECT.get("tool", {}).get("uv", {})
    assert PYPROJECT["build-system"]["build-backend"] == "uv_build"
    assert PYPROJECT["tool"]["uv"]["build-backend"]["module-name"] == "dossier_client"


def test_quoin_client_adoption_is_exact_pinned_and_shared() -> None:
    project = PYPROJECT["project"]
    dependencies = project["dependencies"]
    assert dependencies.count("quoin-client==0.1.0") == 1
    assert not any(
        dep.startswith("quoin-client @") or "/quoin-client" in dep for dep in dependencies
    )

    # Genuine shared usage: transport/testing primitives come from quoin-client.
    from quoin_client.testing import FakeTransport as QuoinFakeTransport
    from quoin_client.transport import HttpxAsyncTransport as QuoinHttpxAsyncTransport
    from quoin_client.transport import HttpxSyncTransport as QuoinHttpxSyncTransport

    from dossier_client.testing import FakeTransport
    from dossier_client.transport import HttpxAsyncTransport, HttpxSyncTransport

    assert FakeTransport is QuoinFakeTransport
    assert issubclass(HttpxSyncTransport, QuoinHttpxSyncTransport)
    assert issubclass(HttpxAsyncTransport, QuoinHttpxAsyncTransport)

    # Redaction primitive is shared.
    from quoin_client.redaction import Redactor

    from dossier_client.plugins.builtin import RedactionPlugin

    plugin = RedactionPlugin(secrets=["dos_secretvalue123"])
    assert isinstance(plugin._redactor, Redactor)
    assert "[REDACTED]" in plugin.redact("token dos_secretvalue123")


def test_import_does_not_pull_in_the_server() -> None:
    code = "import dossier_client, sys; assert 'app' not in sys.modules, 'server imported'"
    completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr


def test_ci_runs_the_client_gates() -> None:
    ci = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "clients/python" in ci
    for gate in (
        "generate_models.py --check",
        "check_openapi_contract.py",
        "dossier_client.registry --check",
        "check_wheel.py",
    ):
        assert gate in ci, gate


def test_dependabot_tracks_the_client_project() -> None:
    dependabot = (REPO_ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8")
    assert "directory: /clients/python" in dependabot


def test_root_pytest_discovery_stays_out_of_the_client_tree() -> None:
    root = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    options = root["tool"]["pytest"]["ini_options"]
    # The backend job runs plain `pytest` from the repository root: testpaths
    # must keep it inside the server suite, never the independent client.
    assert options["testpaths"] == ["tests"]
    assert all(not str(entry).startswith("clients") for entry in options["testpaths"])


# -- wheel inspection -------------------------------------------------------


def metadata(
    *,
    name: str = "dossier-client",
    version: str = "0.1.0",
    python: str = ">=3.14",
    dependencies: tuple[str, ...] = (
        "httpx>=0.28.1,<1",
        "pydantic>=2.14.4,<3",
        "quoin-client==0.1.0",
    ),
) -> str:
    lines = [
        "Metadata-Version: 2.4",
        f"Name: {name}",
        f"Version: {version}",
        f"Requires-Python: {python}",
        *(f"Requires-Dist: {dependency}" for dependency in dependencies),
    ]
    return "\n".join(lines) + "\n"


def build_wheel(
    path: Path,
    *,
    extra: tuple[str, ...] = (),
    meta: str | None = None,
    missing: tuple[str, ...] = (),
) -> Path:
    checker = load_script("check_wheel")
    wheel = path / "dossier_client-0.1.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name in sorted(checker.REQUIRED_FILES - set(missing)):
            archive.writestr(name, "")
        for name in extra:
            archive.writestr(name, "")
        archive.writestr("dossier_client-0.1.0.dist-info/METADATA", meta or metadata())
        archive.writestr("dossier_client-0.1.0.dist-info/RECORD", "")
    return wheel


def test_a_clean_wheel_passes(tmp_path: Path) -> None:
    checker = load_script("check_wheel")
    assert checker.check_wheel(build_wheel(tmp_path)) == []


def test_forbidden_entries_are_reported(tmp_path: Path) -> None:
    checker = load_script("check_wheel")
    wheel = build_wheel(
        tmp_path,
        extra=(
            "tests/test_client.py",
            "dossier_client/__pycache__/client.cpython-314.pyc",
            "dossier_client/.env",
            "uv.lock",
        ),
    )
    problems = checker.check_wheel(wheel)
    assert any("tests/test_client.py" in problem for problem in problems)
    assert any("__pycache__" in problem for problem in problems)
    assert any(".env" in problem for problem in problems)
    assert any("uv.lock" in problem for problem in problems)


@pytest.mark.parametrize(
    "missing",
    ["dossier_client/py.typed", "dossier_client/resources/catalog.py"],
)
def test_missing_files_are_reported(tmp_path: Path, missing: str) -> None:
    checker = load_script("check_wheel")
    problems = checker.check_wheel(build_wheel(tmp_path, missing=(missing,)))
    assert any("missing wheel entries" in problem for problem in problems)


def test_unexpected_package_files_are_reported(tmp_path: Path) -> None:
    checker = load_script("check_wheel")
    problems = checker.check_wheel(build_wheel(tmp_path, extra=("dossier_client/stray.py",)))
    assert any("unexpected package files" in problem for problem in problems)


def test_metadata_drift_is_reported(tmp_path: Path) -> None:
    checker = load_script("check_wheel")
    wheel = build_wheel(
        tmp_path,
        meta=metadata(name="other", version="9.9.9", python=">=3.12", dependencies=()),
    )
    problems = checker.check_wheel(wheel)
    assert any("Name" in problem for problem in problems)
    assert any("Version" in problem for problem in problems)
    assert any("Requires-Python" in problem for problem in problems)
    assert any("httpx" in problem for problem in problems)


def test_a_wrong_wheel_name_is_reported(tmp_path: Path) -> None:
    checker = load_script("check_wheel")
    wheel = build_wheel(tmp_path)
    renamed = wheel.with_name("dossier_client-9.9.9-py3-none-any.whl")
    wheel.rename(renamed)
    assert any("wheel name" in problem for problem in checker.check_wheel(renamed))


def test_cli_without_a_wheel_fails(tmp_path: Path, monkeypatch, capsys) -> None:  # noqa: ANN001
    checker = load_script("check_wheel")
    monkeypatch.setattr(checker, "DIST_DIR", tmp_path)
    assert checker.main([]) == 1
    assert "no wheel found" in capsys.readouterr().err


def test_script_delegates_distribution_checks_to_shared_package() -> None:
    checker = load_script("check_wheel")
    source = (PROJECT_DIR / "scripts" / "check_wheel.py").read_text(encoding="utf-8")
    assert checker.shared_check_wheel is shared_client.check_wheel
    assert checker.spec_from_pyproject is shared_client.spec_from_pyproject
    spec = checker.distribution_spec()
    assert spec.distribution == "dossier-client"
    assert spec.version == "0.1.0"
    assert spec.package == "dossier_client"
    assert spec.expected_python == ">=3.14"
    assert spec.required_dependencies == ("httpx", "pydantic", "quoin-client")
    assert spec.require_py_typed is True
    assert spec.check_sdist is False
    entries = spec.wheel_entries()
    assert "dossier_client/__init__.py" in entries
    assert "dossier_client/py.typed" in entries
    assert "dossier_client/resources/catalog.py" in entries
    for duplicate in (
        "def _check_metadata",
        "def project_version",
        "tomllib",
        "FORBIDDEN_PARTS =",
        "FORBIDDEN_NAMES =",
        "FORBIDDEN_SUFFIXES =",
    ):
        assert duplicate not in source, duplicate


# -- publish workflow -------------------------------------------------------


def test_publish_workflow_is_tag_gated_and_operator_gated() -> None:
    workflow = (REPO_ROOT / ".github" / "workflows" / "publish-dossier-client.yml").read_text(
        encoding="utf-8"
    )
    assert 'tags: ["dossier-client-v*"]' in workflow
    assert "GITHUB_REF_NAME#dossier-client-v" in workflow
    assert "name: pypi-dossier-client" in workflow
    assert "id-token: write" in workflow
    assert "pypa/gh-action-pypi-publish@7245906fb61fa33a13554f9d5fb856fe61758086" in workflow
    assert "check_wheel.py" in workflow
    assert "uv build --no-sources" in workflow
    # No long-lived credential, no write scope, no source checkout in publish.
    for forbidden in ("password:", "PYPI_API_TOKEN", "secrets.", "contents: write"):
        assert forbidden not in workflow, forbidden
