"""Adoption contract for shared ``quoin-devtools`` OpenAPI/dev tooling.

Root tooling pins ``quoin-devtools==0.1.0`` in the dev extra (PyPI, zero core
dependencies). Deterministic OpenAPI JSON rendering/freshness, path selection,
unreferenced-schema pruning and operation-ID/security validation come from
``quoin_devtools.openapi``; Dossier keeps its app import bootstrap, public
allowlist/path-family/JSON-media policy, runtime security decoration and
job-kind catalog projection. The committed artifacts must stay byte-identical.
"""

from __future__ import annotations

import copy
import inspect
import json
import re
import tomllib
from pathlib import Path
from typing import Any

import pytest
from tools import export_job_kinds, export_openapi, export_public_api

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT_PATH = ROOT / "pyproject.toml"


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
