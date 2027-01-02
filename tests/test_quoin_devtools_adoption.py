"""Adoption contract for shared ``quoin-devtools`` OpenAPI/dev tooling.

Root tooling pins ``quoin-devtools==0.1.0`` in the dev extra (PyPI, zero core
dependencies). Deterministic OpenAPI JSON rendering/freshness, path selection,
unreferenced-schema pruning and operation-ID/security validation come from
``quoin_devtools.openapi``; the test harness delegates test-database URL
normalization and the fail-closed destructive-name guard to
``quoin_devtools.pytest_helpers``. The independent ``clients/python`` project
exact-pins the same package for generic model-codegen, contract-check and
wheel-check mechanics via ``quoin_devtools.client``/``openapi``. Dossier keeps
its app import bootstrap, public allowlist/path-family/JSON-media policy,
runtime security decoration, job-kind catalog projection, client generator
options/registry/contract/wheel policies, test fixtures, migration seed and
savepoint isolation. The committed artifacts must stay byte-identical.
"""

from __future__ import annotations

import copy
import inspect
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest
from quoin_devtools import pytest_helpers as shared_pytest_helpers
from quoin_devtools import testing as shared_testing
from tools import export_job_kinds, export_openapi, export_public_api

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT_PATH = ROOT / "pyproject.toml"
CONFTEST_PATH = ROOT / "tests" / "conftest.py"
MIGRATIONS_TEST_PATH = ROOT / "tests" / "test_migrations.py"
CLIENT_DIR = ROOT / "clients" / "python"
CLIENT_PYPROJECT = CLIENT_DIR / "pyproject.toml"
CLIENT_LOCK = CLIENT_DIR / "uv.lock"
GENERATE_MODELS_SCRIPT = CLIENT_DIR / "scripts" / "generate_models.py"
CONTRACT_SCRIPT = CLIENT_DIR / "scripts" / "check_openapi_contract.py"
WHEEL_SCRIPT = CLIENT_DIR / "scripts" / "check_wheel.py"
QUOIN_DEVTOOLS_WHEEL_HASH = (
    "sha256:2475df95a42c1e2f793225ce7522ed4ff9b7e78955f7f11a63e53da558aa5e44"
)


@pytest.fixture(scope="session", autouse=True)
def migrated_database() -> None:
    """These checks are pure/unit; skip conftest's Postgres migration."""


@pytest.fixture(scope="session")
def valid_contract() -> dict[str, Any]:
    return json.loads(export_public_api.render_contract())


def _pyproject() -> dict[str, Any]:
    return tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))


def _dependency_name(requirement: str) -> str:
    name = re.split(r"[\[<>=!~;\s]", requirement, maxsplit=1)[0]
    return re.sub(r"[-_.]+", "-", name).lower()


def test_quoin_devtools_is_an_exact_dev_pin_and_not_runtime() -> None:
    project = _pyproject()
    runtime = [str(item) for item in project["project"].get("dependencies", [])]
    assert all(_dependency_name(item) != "quoin-devtools" for item in runtime)
    dev = project["project"]["optional-dependencies"]["dev"]
    matching = [str(item) for item in dev if _dependency_name(str(item)) == "quoin-devtools"]
    assert matching == ["quoin-devtools==0.1.0"]
    assert "quoin-devtools" not in project.get("tool", {}).get("uv", {}).get("sources", {})


def test_lockfile_pins_the_published_quoin_devtools_artifact() -> None:
    lock_text = (ROOT / "uv.lock").read_text(encoding="utf-8")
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

    dossier = next(entry for entry in lock["package"] if entry["name"] == "dossier")
    assert {"name": "quoin-devtools"} in dossier["optional-dependencies"]["dev"]
    assert [
        requirement
        for requirement in dossier["metadata"]["requires-dist"]
        if requirement["name"] == "quoin-devtools"
    ] == [
        {
            "name": "quoin-devtools",
            "marker": "extra == 'dev'",
            "specifier": "==0.1.0",
        }
    ]


def test_export_tools_delegate_generic_openapi_helpers_without_local_duplicates() -> None:
    openapi_source = inspect.getsource(export_openapi)
    assert "from quoin_devtools.openapi import" in openapi_source
    for symbol in ("build_openapi", "export_openapi", "render_json"):
        assert symbol in openapi_source, symbol
    assert "import json" not in openapi_source
    assert "json.dumps" not in openapi_source
    # Host-owned app bootstrap and TypeScript codegen remain local.
    assert "def _load_app" in openapi_source
    assert "def check_types" in openapi_source

    public_source = inspect.getsource(export_public_api)
    assert "from quoin_devtools.openapi import" in public_source
    for symbol in (
        "HTTP_METHOD_SET",
        "build_openapi",
        "export_openapi",
        "prune_unreferenced_schemas",
        "render_json",
        "select_paths",
        "validate_openapi",
    ):
        assert symbol in public_source, symbol
    for duplicate in (
        "def _collect_refs",
        "def _prune_schemas",
        "_METHODS =",
        "json.dumps",
    ):
        assert duplicate not in public_source, duplicate
    # Host-owned allowlist/path/JSON policy stays explicit.
    for symbol in (
        "def _expected_operation_ids",
        "def _validate",
        "is_editor_capability_path",
        "is_token_forbidden_path",
    ):
        assert symbol in public_source, symbol

    job_kinds_source = inspect.getsource(export_job_kinds)
    assert "from quoin_devtools.openapi import" in job_kinds_source
    for symbol in ("check_rendered", "write_rendered"):
        assert symbol in job_kinds_source, symbol
    assert ".read_text(" not in job_kinds_source
    assert ".write_text(" not in job_kinds_source
    assert "def render_job_kinds" in job_kinds_source


def test_security_decoration_remains_host_owned_runtime_code() -> None:
    from app.api import openapi as api_openapi

    source = inspect.getsource(api_openapi)
    assert "def _decorate" in source
    assert "def install_openapi" in source
    # Dev-only quoin-devtools is absent from the --no-dev runtime image.
    assert "quoin_devtools" not in source


def test_openapi_tool_roundtrips_and_checks_exact_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "openapi.json"
    monkeypatch.setattr(export_openapi, "OUTPUT", target)
    committed = ROOT / "web" / "src" / "api" / "openapi.json"

    assert export_openapi.main(["--check"]) == 1
    assert export_openapi.main([]) == 0
    written = target.read_text(encoding="utf-8")
    assert written == committed.read_text(encoding="utf-8")
    assert export_openapi.main(["--check"]) == 0

    target.write_text(written.replace('"openapi"', '"openapi" ', 1), encoding="utf-8")
    assert export_openapi.main(["--check"]) == 1


def test_public_contract_tool_roundtrips_and_checks_exact_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "openapi-v1.json"
    monkeypatch.setattr(export_public_api, "OUTPUT", target)
    committed = ROOT / "contracts" / "openapi-v1.json"

    assert export_public_api.main(["--check"]) == 1
    assert export_public_api.main([]) == 0
    written = target.read_text(encoding="utf-8")
    assert written == committed.read_text(encoding="utf-8")
    assert export_public_api.main(["--check"]) == 0

    target.write_text(
        written.replace('"title": "Dossier Public API"', '"title": "stale"'),
        encoding="utf-8",
    )
    assert export_public_api.main(["--check"]) == 1


def test_job_kinds_tool_roundtrips_and_checks_exact_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "jobKinds.generated.ts"
    monkeypatch.setattr(export_job_kinds, "OUTPUT", target)
    committed = ROOT / "web" / "src" / "core" / "jobKinds.generated.ts"

    assert export_job_kinds.main(["--check"]) == 1
    assert export_job_kinds.main([]) == 0
    written = target.read_text(encoding="utf-8")
    assert written == committed.read_text(encoding="utf-8")
    assert export_job_kinds.main(["--check"]) == 0

    target.write_text(written + "// drift\n", encoding="utf-8")
    assert export_job_kinds.main(["--check"]) == 1


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_operation_id",
        "unknown_operation_id",
        "duplicate_operation_id",
        "empty_security",
        "cookie_only_security",
        "unknown_security_scheme",
        "non_json_request_body",
        "non_json_success_response",
    ],
)
def test_public_contract_validator_rejects_invalid_operations(
    valid_contract: dict[str, Any], mutation: str
) -> None:
    contract = copy.deepcopy(valid_contract)
    operation = contract["paths"]["/api/v1/shows"]["get"]
    other = contract["paths"]["/api/v1/shows"]["post"]
    if mutation == "missing_operation_id":
        operation.pop("operationId")
    elif mutation == "unknown_operation_id":
        operation["operationId"] = "not_in_allowlist"
    elif mutation == "duplicate_operation_id":
        other["operationId"] = operation["operationId"]
    elif mutation == "empty_security":
        operation["security"] = []
    elif mutation == "cookie_only_security":
        operation["security"] = [{"cookieAuth": []}]
    elif mutation == "unknown_security_scheme":
        operation["security"] = [{"adminAuth": []}]
    elif mutation == "non_json_request_body":
        operation["requestBody"] = {"content": {"text/plain": {}}}
    elif mutation == "non_json_success_response":
        status = next(key for key in operation["responses"] if str(key).startswith("2"))
        operation["responses"][status]["content"] = {"text/plain": {}}
    else:  # pragma: no cover - guards the parametrization list
        raise AssertionError(mutation)

    with pytest.raises(SystemExit):
        export_public_api._validate(contract)


def test_conftest_delegates_database_guard_and_url_normalization_to_package() -> None:
    source = CONFTEST_PATH.read_text(encoding="utf-8")
    assert "from quoin_devtools.pytest_helpers import require_destructive_database_url" in source
    assert "require_destructive_database_url(" in source
    for duplicate in (
        "from urllib.parse import",
        "urlparse(",
        "urlsplit(",
        "def _destructive_database",
        "database name must end in _test",
        "database name must contain _test",
    ):
        assert duplicate not in source, duplicate
    assert shared_pytest_helpers.__name__ == "quoin_devtools.pytest_helpers"
    assert shared_testing.__name__ == "quoin_devtools.testing"

    migrations_source = MIGRATIONS_TEST_PATH.read_text(encoding="utf-8")
    assert "from quoin_devtools.testing import quote_identifier" in migrations_source
    assert "CREATE DATABASE {quote_identifier(name)}" in migrations_source
    assert "sql.Identifier" not in migrations_source


def test_test_modules_use_the_conftest_guarded_database_url() -> None:
    offenders: list[str] = []
    self_path = Path(__file__).resolve()
    for path in sorted((ROOT / "tests").glob("*.py")):
        if path.resolve() in {CONFTEST_PATH, self_path}:
            continue
        source = path.read_text(encoding="utf-8")
        if (
            'os.environ.get("DOSSIER_TEST_DATABASE_URL"' in source
            or 'os.environ["DOSSIER_TEST_DATABASE_URL"]' in source
            or 'environ.get("DOSSIER_TEST_DATABASE_URL"' in source
        ):
            offenders.append(str(path.relative_to(ROOT)))
    assert offenders == []


def test_conftest_keeps_dossier_fixtures_defaults_and_savepoint_isolation() -> None:
    source = CONFTEST_PATH.read_text(encoding="utf-8")
    for host_owned in (
        'TEST_DATABASE_URL_ENV = "DOSSIER_TEST_DATABASE_URL"',
        'DESTRUCTIVE_OVERRIDE_ENV = "DOSSIER_TEST_ALLOW_DESTRUCTIVE"',
        'match="contains"',
        '"postgresql+psycopg://dossier:devpassword@postgres:5432/dossier_test"',
        'os.environ["DOSSIER_DATABASE_URL"] = TEST_DATABASE_URL',
        'os.environ["DOSSIER_MIGRATION_DATABASE_URL"] = TEST_DATABASE_URL',
        "def alembic_config(",
        "def _seed_baseline_settings_row(",
        "def migrated_database(",
        "def _isolated_data_roots(",
        "def session(",
        'join_transaction_mode="create_savepoint"',
        "def client(",
    ):
        assert host_owned in source, host_owned


_CONFTEST_ENV_KEYS = frozenset(
    {
        "DOSSIER_TEST_DATABASE_URL",
        "DOSSIER_TEST_ALLOW_DESTRUCTIVE",
        "DOSSIER_DATABASE_URL",
        "DOSSIER_MIGRATION_DATABASE_URL",
        "DOSSIER_ENV",
        "DOSSIER_SETTINGS_KEY",
        "DOSSIER_CONFIG_DIR",
        "DOSSIER_RUNS_DIR",
        "DOSSIER_TRAINING_SCRATCH_DIR",
    }
)
_CONFTEST_TARGET_SCRIPT = (
    "from urllib.parse import urlsplit\n"
    "import tests.conftest as conftest\n"
    "parts = urlsplit(conftest.TEST_DATABASE_URL)\n"
    "print(parts.scheme, parts.path.lstrip('/'))\n"
)


def _import_conftest_with(
    url: str | None,
    *,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = {key: value for key, value in os.environ.items() if key not in _CONFTEST_ENV_KEYS}
    if url is not None:
        env["DOSSIER_TEST_DATABASE_URL"] = url
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-c", _CONFTEST_TARGET_SCRIPT],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def _guarded_target(
    url: str | None,
    *,
    extra_env: dict[str, str] | None = None,
) -> str:
    result = _import_conftest_with(url, extra_env=extra_env)
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (None, "postgresql+psycopg dossier_test"),
        (
            "postgresql+psycopg://guard@127.0.0.1:5432/dossier_test",
            "postgresql+psycopg dossier_test",
        ),
        ("postgres://guard@127.0.0.1:5432/dossier_test", "postgresql dossier_test"),
        (" postgresql://guard@127.0.0.1:5432/dossier_test ", "postgresql dossier_test"),
        # The migration suite derives dossier_test_migrations; marker is "contains".
        (
            "postgresql+psycopg://guard@127.0.0.1:5432/dossier_test_migrations",
            "postgresql+psycopg dossier_test_migrations",
        ),
    ],
)
@pytest.mark.slow
def test_conftest_guard_normalizes_and_accepts_disposable_urls(
    url: str | None, expected: str
) -> None:
    assert _guarded_target(url) == expected


@pytest.mark.parametrize("url", ["", "   "])
def test_conftest_guard_fails_closed_on_empty_test_database_url(url: str) -> None:
    result = _import_conftest_with(url)
    assert result.returncode != 0
    combined = result.stdout + result.stderr
    assert "DOSSIER_TEST_DATABASE_URL is not set" in combined
    assert "Cannot run tests" in combined


@pytest.mark.parametrize("name", ["dossier", "dossier_prod", "production"])
def test_conftest_guard_rejects_non_disposable_database(name: str) -> None:
    result = _import_conftest_with(
        f"postgresql://guard:super-secret-password@127.0.0.1:5432/{name}"
    )
    assert result.returncode != 0
    combined = result.stdout + result.stderr
    assert "Refusing destructive test fixtures" in combined
    assert name in combined
    assert "contains '_test'" in combined
    assert "DOSSIER_TEST_ALLOW_DESTRUCTIVE=1" in combined
    assert "super-secret-password" not in combined
    assert "guard:" not in combined


def test_conftest_guard_requires_exact_override_acknowledgement() -> None:
    url = "postgresql://guard@127.0.0.1:5432/dossier_custom"
    for value in ("", "0", "true", "yes", "2"):
        result = _import_conftest_with(url, extra_env={"DOSSIER_TEST_ALLOW_DESTRUCTIVE": value})
        assert result.returncode != 0, value
        combined = result.stdout + result.stderr
        assert "Refusing destructive test fixtures" in combined

    overridden = _import_conftest_with(url, extra_env={"DOSSIER_TEST_ALLOW_DESTRUCTIVE": "1"})
    assert overridden.returncode == 0, overridden.stderr
    assert overridden.stdout.strip() == "postgresql dossier_custom"


@pytest.mark.parametrize(
    ("url", "message"),
    [
        (
            "mysql://guard:super-secret-password@127.0.0.1:3306/dossier_test",
            "must be a PostgreSQL URL",
        ),
        ("not-a-postgres-url-super-secret-password", "is not a PostgreSQL URL"),
    ],
)
@pytest.mark.slow
def test_conftest_guard_rejects_non_postgres_urls_without_echoing_credentials(
    url: str, message: str
) -> None:
    for extra_env in ({}, {"DOSSIER_TEST_ALLOW_DESTRUCTIVE": "1"}):
        result = _import_conftest_with(url, extra_env=extra_env)
        assert result.returncode != 0
        combined = result.stdout + result.stderr
        assert message in combined
        assert "super-secret-password" not in combined
        assert "guard:" not in combined


def test_client_project_exact_pins_quoin_devtools_from_pypi() -> None:
    project = tomllib.loads(CLIENT_PYPROJECT.read_text(encoding="utf-8"))
    runtime = [str(item) for item in project["project"]["dependencies"]]
    assert all(_dependency_name(item) != "quoin-devtools" for item in runtime)
    dev = project["dependency-groups"]["dev"]
    matching = [str(item) for item in dev if _dependency_name(str(item)) == "quoin-devtools"]
    assert matching == ["quoin-devtools==0.1.0"]
    assert "quoin-devtools" not in project.get("tool", {}).get("uv", {}).get("sources", {})

    lock = tomllib.loads(CLIENT_LOCK.read_text(encoding="utf-8"))
    packages = [entry for entry in lock["package"] if entry["name"] == "quoin-devtools"]
    assert len(packages) == 1
    package = packages[0]
    assert package["version"] == "0.1.0"
    assert package["source"] == {"registry": "https://pypi.org/simple"}
    assert package.get("dependencies", []) == []
    artifacts = [package["sdist"], *package["wheels"]]
    assert artifacts
    assert all(
        artifact["url"].startswith("https://files.pythonhosted.org/") for artifact in artifacts
    )
    assert package["wheels"][0]["hash"] == QUOIN_DEVTOOLS_WHEEL_HASH

    client = next(entry for entry in lock["package"] if entry["name"] == "dossier-client")
    assert {"name": "quoin-devtools"} in client["dev-dependencies"]["dev"]
    assert [
        requirement
        for requirement in client["metadata"]["requires-dev"]["dev"]
        if requirement["name"] == "quoin-devtools"
    ] == [{"name": "quoin-devtools", "specifier": "==0.1.0"}]


def test_generate_models_script_delegates_generic_codegen_to_package() -> None:
    source = GENERATE_MODELS_SCRIPT.read_text(encoding="utf-8")
    assert "from quoin_devtools.client import" in source
    for symbol in (
        "CodegenConfig",
        "build_generator_command",
        "codegen_main",
        "render_generated",
    ):
        assert symbol in source, symbol
    for duplicate in (
        "def _ruff",
        "def _append_all",
        "def _model_names",
        "import argparse",
        "import ast",
        "import subprocess",
        "import tempfile",
        "datamodel_code_generator",
    ):
        assert duplicate not in source, duplicate
    assert "ROOT = Path(__file__).resolve().parents[3]" in source
    assert 'OPENAPI_PATH = ROOT / "contracts" / "openapi-v1.json"' in source
    assert "GENERATOR_OPTIONS = (" in source
    assert '"--allow-extra-fields"' in source
    assert "CODEGEN_CONFIG = CodegenConfig(" in source
    assert 'ruff_ignore=("E501",)' in source


def test_contract_script_delegates_generic_checks_to_package() -> None:
    source = CONTRACT_SCRIPT.read_text(encoding="utf-8")
    assert "from quoin_devtools.client import" in source
    for symbol in (
        "ContractReport",
        "check_generated_model",
        "check_operation_path_parameters",
        "normalize_schema_name",
        "request_schema",
        "resolve_ref",
        "schema_index",
        "success_schema",
    ):
        assert symbol in source, symbol
    assert "from quoin_devtools.openapi import iter_operations" in source
    for duplicate in (
        "def _check_path_parameters",
        "def _declared_path_parameters",
        "def _resolve_ref",
        "def _request_schema(",
        "def _success_schema",
        "def _normalize",
        "def _schema_index",
        "HTTP_METHODS =",
        "from pydantic import RootModel",
        "import re",
    ):
        assert duplicate not in source, duplicate
    assert "ROOT = Path(__file__).resolve().parents[3]" in source
    assert 'OPENAPI_PATH = ROOT / "contracts" / "openapi-v1.json"' in source
    assert "default_registry()" in source
    assert "registry.validate()" in source
    assert "def format_report(report: ContractReport) -> str:" in source
    assert '"--openapi"' in source


def test_check_wheel_script_delegates_distribution_checks_to_package() -> None:
    source = WHEEL_SCRIPT.read_text(encoding="utf-8")
    assert "from quoin_devtools.client import" in source
    for symbol in (
        "DistributionSpec",
        "check_wheel",
        "normalize_distribution_name",
        "spec_from_pyproject",
    ):
        assert symbol in source, symbol
    for duplicate in (
        "def _check_metadata",
        "def project_version",
        "import tomllib",
        "import gzip",
        "import tarfile",
        "import zlib",
        "FORBIDDEN_PARTS =",
    ):
        assert duplicate not in source, duplicate
    assert "PROJECT_DIR = Path(__file__).resolve().parents[1]" in source
    assert 'DIST_DIR = PROJECT_DIR / "dist"' in source
    assert 'PACKAGE = "dossier_client"' in source
    assert "REQUIRED_FILES = _source_files()" in source
    assert "FORBIDDEN_WHEEL = re.compile(" in source
    assert "def distribution_spec() -> DistributionSpec:" in source
    assert "wheel has unexpected package files" in source
    assert "wheel contains duplicate entries" in source
    assert "wheel has no RECORD" in source
    assert "def main(argv: list[str] | None = None) -> int:" in source
    assert "no wheel found in" in source
