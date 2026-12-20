"""The public-contract cross-check: coverage, exclusions and drift failures."""

from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

from dossier_client.operations import default_registry
from dossier_client.registry import OperationRegistry, ResponseKind

PROJECT_DIR = Path(__file__).resolve().parents[1]
CONTRACT_PATH = PROJECT_DIR.parents[1] / "docs" / "api" / "public-v1.openapi.json"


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
    assert any("path parameters" in failure for failure in report.failures)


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
        replace(op, request_model=EpisodeIngest) if op.id == "exports_show_pensieve" else op
        for op in default_registry()
    ]
    report = contract_check.check_contract(OperationRegistry(operations), SNAPSHOT)
    assert any(
        "exports_show_pensieve" in failure and "request model" in failure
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
