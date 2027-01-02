"""The public-contract cross-check: coverage, exclusions and drift failures."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

from quoin_devtools import client as shared_client
from quoin_devtools import openapi as shared_openapi

from dossier_client.operations import default_registry
from dossier_client.registry import OperationRegistry, ResponseKind

PROJECT_DIR = Path(__file__).resolve().parents[1]
CONTRACT_PATH = PROJECT_DIR.parents[1] / "contracts" / "openapi-v1.json"


def load_script(name: str):
    path = PROJECT_DIR / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


contract_check = load_script("check_openapi_contract")
SNAPSHOT = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))


def without(operation_id: str) -> OperationRegistry:
    return OperationRegistry(op for op in default_registry() if op.id != operation_id)


def test_default_registry_fully_covers_the_public_contract() -> None:
    report = contract_check.check_contract(default_registry(), SNAPSHOT)
    assert report.ok, report.failures
    assert report.registered == 64
    assert report.excluded == 0
    assert report.typed == frozenset(default_registry().ids())
    assert "execute()-only: none" in report.info[0]


def test_a_registered_route_missing_from_the_contract_fails() -> None:
    operations = [
        replace(op, path="/not-in-the-contract") if op.id == "shows_list" else op
        for op in default_registry()
    ]
    report = contract_check.check_contract(OperationRegistry(operations), SNAPSHOT)
    assert any("missing from the public contract" in failure for failure in report.failures)


def test_an_unregistered_contract_operation_fails() -> None:
    report = contract_check.check_contract(without("shows_list"), SNAPSHOT)
    assert any(
        "shows_list" in failure and "neither registered nor explicitly excluded" in failure
        for failure in report.failures
    )


def test_an_explicit_exclusion_with_a_reason_is_accepted() -> None:
    report = contract_check.check_contract(
        without("shows_list"), SNAPSHOT, excluded={"shows_list": "covered by execute() only"}
    )
    assert report.ok, report.failures
    assert report.excluded == 1


def test_an_exclusion_without_a_reason_fails() -> None:
    report = contract_check.check_contract(
        without("shows_list"), SNAPSHOT, excluded={"shows_list": "  "}
    )
    assert any("has no reason" in failure for failure in report.failures)


def test_an_operation_cannot_be_registered_and_excluded() -> None:
    report = contract_check.check_contract(
        default_registry(), SNAPSHOT, excluded={"shows_list": "contradiction"}
    )
    assert any("registered and excluded at the same time" in f for f in report.failures)


def test_an_exclusion_outside_the_contract_fails() -> None:
    report = contract_check.check_contract(
        default_registry(), SNAPSHOT, excluded={"not_an_operation": "stale"}
    )
    assert any("not in the public contract" in failure for failure in report.failures)


def test_query_parameter_drift_fails() -> None:
    operations = [
        replace(op, query_params=()) if op.id == "shows_list" else op for op in default_registry()
    ]
    report = contract_check.check_contract(OperationRegistry(operations), SNAPSHOT)
    assert any("query parameters" in failure for failure in report.failures)


def test_path_parameter_drift_fails() -> None:
    operations = [
        replace(op, path_params=()) if op.id == "shows_get" else op for op in default_registry()
    ]
    report = contract_check.check_contract(OperationRegistry(operations), SNAPSHOT)
    assert any(
        "shows_get" in failure and "contract path parameter 'show_id'" in failure
        for failure in report.failures
    )


def test_path_item_level_parameter_declaration_is_accepted() -> None:
    snapshot = copy.deepcopy(SNAPSHOT)
    path_item = snapshot["paths"]["/api/v1/shows/{show_id}"]
    parameter = path_item["get"].pop("parameters")[0]
    path_item["parameters"] = [parameter]
    report = contract_check.check_contract(default_registry(), snapshot)
    assert report.ok, report.failures


def test_scope_drift_fails() -> None:
    from dossier_client.registry import Scope

    operations = [
        replace(op, required_scope=Scope.WRITE) if op.id == "shows_list" else op
        for op in default_registry()
    ]
    report = contract_check.check_contract(OperationRegistry(operations), SNAPSHOT)
    assert any("requires scope read" in failure for failure in report.failures)


def test_response_kind_drift_fails() -> None:
    operations = [
        replace(op, response_kind=ResponseKind.MODEL) if op.id == "shows_list" else op
        for op in default_registry()
    ]
    report = contract_check.check_contract(OperationRegistry(operations), SNAPSHOT)
    assert any("response kind" in failure for failure in report.failures)


def test_request_model_identity_drift_fails() -> None:
    from dossier_client.models import EpisodeIngest

    operations = [
        replace(op, request_model=EpisodeIngest) if op.id == "exports_show_roster_bundle" else op
        for op in default_registry()
    ]
    report = contract_check.check_contract(OperationRegistry(operations), SNAPSHOT)
    assert any(
        "exports_show_roster_bundle" in failure and "request model" in failure
        for failure in report.failures
    )


def test_operation_id_drift_fails() -> None:
    operations = [
        replace(op, id="renamed_operation") if op.id == "shows_list" else op
        for op in default_registry()
    ]
    report = contract_check.check_contract(OperationRegistry(operations), SNAPSHOT)
    assert any("differs from the contract operation id" in f for f in report.failures)


def test_format_report_lists_counts_and_failures() -> None:
    report = contract_check.check_contract(without("shows_list"), SNAPSHOT)
    text = contract_check.format_report(report)
    assert text.startswith("dossier-client public contract check")
    assert "info: registered: 63" in text
    assert "failure:" in text


def test_cli_returns_zero_for_the_committed_contract(capsys) -> None:  # noqa: ANN001
    assert contract_check.main(["--openapi", str(CONTRACT_PATH)]) == 0
    assert "0 failure(s)" in capsys.readouterr().out


def test_script_delegates_generic_contract_helpers_to_shared_package() -> None:
    source = (PROJECT_DIR / "scripts" / "check_openapi_contract.py").read_text(encoding="utf-8")
    assert issubclass(contract_check.ContractReport, shared_client.ContractReport)
    for symbol in (
        "check_generated_model",
        "check_operation_path_parameters",
        "normalize_schema_name",
        "request_schema",
        "resolve_ref",
        "schema_index",
        "success_schema",
    ):
        assert getattr(contract_check, symbol) is getattr(shared_client, symbol), symbol
    assert contract_check.iter_operations is shared_openapi.iter_operations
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
