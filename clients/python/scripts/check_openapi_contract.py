"""Cross-check the operation registry against the committed public contract.

Reads ``docs/api/public-v1.openapi.json`` from the Dossier repository root
(``ROOT`` is ``parents[3]``, the same anchor as ``generate_models.py``) and
verifies:

- every registered ``(method, path)`` exists in the contract (a **failure**);
- every contract operation is registered or listed in
  ``EXCLUDED_OPERATIONS`` with a reason (a **failure** when unexplained:
  stronger than Dispatch's warning-only default);
- an operation cannot be both registered and excluded;
- the registered operation id equals the contract ``operationId`` exactly
  (stable ids, not framework-derived handler names);
- path and query parameters agree exactly with the contract;
- the registry scope agrees with the method's safety (read for safe methods,
  write for unsafe ones);
- the response kind (model/page/array/no content) and pagination agree with the
  contract's success response;
- every request/response model the registry references is a generated wire
  model that exists in the contract's schemas;
- the generated model's required fields are a subset of the contract schema's
  required fields (full schema equality is deliberately not asserted: Dossier
  may add optional fields without breaking the client).

Exit code 0 when there are no failures, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dossier_client.models import _generated
from dossier_client.operations import default_registry
from dossier_client.registry import (
    Operation,
    OperationRegistry,
    PaginationKind,
    ResponseKind,
    Scope,
    path_placeholders,
)
from dossier_client.resources import typed_operation_ids

ROOT = Path(__file__).resolve().parents[3]
OPENAPI_PATH = ROOT / "docs" / "api" / "public-v1.openapi.json"
API_PREFIX = "/api/v1"
HTTP_METHODS = frozenset({"get", "post", "put", "patch", "delete", "head", "options", "trace"})

#: Contract operations deliberately not registered. The public contract is
#: JSON-only and already excludes binary/multipart/editor-capability routes, so
#: every declared operation is registered; a future exclusion must be reviewed
#: and explained here.
EXCLUDED_OPERATIONS: Mapping[str, str] = {}


@dataclass(slots=True)
class ContractReport:
    """Failures block the client; info lines are the coverage summary."""

    registered: int = 0
    typed: frozenset[str] = frozenset()
    excluded: int = 0
    failures: list[str] = field(default_factory=list)
    info: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failures


def check_contract(
    registry: OperationRegistry,
    snapshot: Mapping[str, Any],
    *,
    excluded: Mapping[str, str] | None = None,
) -> ContractReport:
    """Run every contract check for ``registry`` against ``snapshot``."""
    exclusions = EXCLUDED_OPERATIONS if excluded is None else excluded
    report = ContractReport(
        registered=len(registry), typed=typed_operation_ids(), excluded=len(exclusions)
    )
    for operation_id, reason in exclusions.items():
        if not reason.strip():
            report.failures.append(f"exclusion for {operation_id} has no reason")
    paths = snapshot.get("paths") or {}
    schemas = (snapshot.get("components") or {}).get("schemas") or {}
    schema_index = _schema_index(schemas)
    registered_routes: set[tuple[str, str]] = set()
    contract_ids: set[str] = set()

    for path in sorted(paths):
        for method in sorted(m for m in paths[path] if m.lower() in HTTP_METHODS):
            document = paths[path][method]
            operation_id = document.get("operationId")
            if not isinstance(operation_id, str) or not operation_id:
                report.failures.append(f"{method.upper()} {path} has no explicit operation id")
                continue
            contract_ids.add(operation_id)
            registered_routes.add((method.lower(), path))

    for operation in registry:
        key = f"{API_PREFIX}{operation.path}"
        method = operation.method.lower()
        document = (paths.get(key) or {}).get(method)
        if document is None:
            report.failures.append(
                f"{operation.id}: {operation.method} {key} is missing from the public contract"
            )
            continue
        contract_id = document.get("operationId")
        if operation.id != contract_id:
            report.failures.append(
                f"{operation.id}: registry id differs from the contract operation id"
                f" {contract_id!r}"
            )
        if operation.id in exclusions:
            report.failures.append(f"{operation.id}: registered and excluded at the same time")
        _check_method_scope(operation, report)
        _check_path_parameters(operation, key, document, snapshot, report)
        _check_query_parameters(operation, document, snapshot, report)
        _check_response(operation, document, schema_index, report)
        _check_model(operation.id, "request", operation.request_model, schema_index, report)
        _check_model(operation.id, "response", operation.response_model, schema_index, report)
        request_ref = _request_schema_ref(document)
        if operation.request_model is None and request_ref is not None:
            report.failures.append(
                f"{operation.id}: the contract declares a request body but the operation"
                " declares no request model"
            )
        elif operation.request_model is not None and request_ref is None:
            report.failures.append(
                f"{operation.id}: the operation declares request model"
                f" {operation.request_model.__name__} but the contract has no JSON request body"
            )
        elif operation.request_model is not None and request_ref is not None:
            # Presence alone is not enough: a swapped request model keeps the
            # same generated-model shape but sends the wrong payload.
            if _normalize(operation.request_model.__name__) != _normalize(request_ref):
                report.failures.append(
                    f"{operation.id}: request model {operation.request_model.__name__} does not"
                    f" match the contract schema {request_ref}"
                )

    for operation_id in sorted(contract_ids - set(registry.ids()) - set(exclusions)):
        report.failures.append(
            f"{operation_id}: contract operation is neither registered nor explicitly excluded"
        )
    for operation_id in sorted(set(exclusions) - contract_ids):
        report.failures.append(f"{operation_id}: excluded operation is not in the public contract")

    execute_only = sorted({op.id for op in registry} - report.typed)
    report.info.append(
        f"registered: {report.registered}; typed resource methods: {len(report.typed)};"
        f" execute()-only: {', '.join(execute_only) or 'none'}; excluded: {report.excluded}"
    )
    return report


def format_report(report: ContractReport) -> str:
    """Render the report as the operator-facing coverage summary."""
    lines = ["dossier-client public contract check"]
    lines.extend(f"info: {entry}" for entry in report.info)
    lines.extend(f"failure: {failure}" for failure in report.failures)
    lines.append(f"{len(report.failures)} failure(s)")
    return "\n".join(lines)


def _check_method_scope(operation: Operation, report: ContractReport) -> None:
    safe = operation.method in {"GET", "HEAD", "OPTIONS", "TRACE"}
    expected = Scope.READ if safe else Scope.WRITE
    if operation.required_scope is not expected:
        report.failures.append(
            f"{operation.id}: {operation.method} requires scope {expected.value},"
            f" registry declares {operation.required_scope.value}"
        )


def _check_path_parameters(
    operation: Operation,
    key: str,
    document: Mapping[str, Any],
    snapshot: Mapping[str, Any],
    report: ContractReport,
) -> None:
    placeholders = path_placeholders(key)
    declared_in_snapshot = _declared_parameters(document, snapshot, "path")
    if set(placeholders) != set(operation.path_params):
        report.failures.append(
            f"{operation.id}: path parameters {operation.path_params} do not match the"
            f" contract path {sorted(placeholders)}"
        )
    for name in placeholders:
        if name not in declared_in_snapshot:
            report.failures.append(
                f"{operation.id}: path parameter {name!r} is not declared in the contract operation"
            )


def _check_query_parameters(
    operation: Operation,
    document: Mapping[str, Any],
    snapshot: Mapping[str, Any],
    report: ContractReport,
) -> None:
    declared = _declared_parameters(document, snapshot, "query")
    if declared != set(operation.query_params):
        report.failures.append(
            f"{operation.id}: query parameters {sorted(operation.query_params)} do not match"
            f" the contract {sorted(declared)}"
        )


def _check_response(
    operation: Operation,
    document: Mapping[str, Any],
    schema_index: Mapping[str, Mapping[str, Any]],
    report: ContractReport,
) -> None:
    success = [
        (status, response)
        for status, response in (document.get("responses") or {}).items()
        if str(status).startswith("2")
    ]
    if len(success) != 1:
        report.failures.append(
            f"{operation.id}: expected exactly one 2xx response, found {len(success)}"
        )
        return
    _status, response = success[0]
    schema = ((response or {}).get("content") or {}).get("application/json", {}).get("schema")
    if schema is None:
        expected_kind = ResponseKind.NO_CONTENT
        expected_model = None
        expected_pagination = PaginationKind.NONE
    elif schema.get("type") == "array":
        expected_kind = ResponseKind.ARRAY
        expected_model = _ref_name(schema.get("items") or {})
        expected_pagination = PaginationKind.NONE
    else:
        expected_model = _ref_name(schema)
        if expected_model and expected_model.startswith("Page_"):
            expected_kind = ResponseKind.PAGE
            expected_pagination = PaginationKind.PAGE
        else:
            expected_kind = ResponseKind.MODEL
            expected_pagination = PaginationKind.NONE
    if operation.response_kind is not expected_kind:
        report.failures.append(
            f"{operation.id}: response kind {operation.response_kind.value} does not match the"
            f" contract ({expected_kind.value})"
        )
    if operation.pagination is not expected_pagination:
        report.failures.append(
            f"{operation.id}: pagination {operation.pagination.value} does not match the"
            f" contract ({expected_pagination.value})"
        )
    if expected_model is not None:
        model = operation.response_model
        if model is None:
            report.failures.append(f"{operation.id}: contract response has no registry model")
        elif _normalize(model.__name__) != _normalize(expected_model):
            report.failures.append(
                f"{operation.id}: response model {model.__name__} does not match the"
                f" contract schema {expected_model}"
            )


def _check_model(
    operation_id: str,
    role: str,
    model: type | None,
    schema_index: Mapping[str, Mapping[str, Any]],
    report: ContractReport,
) -> None:
    if model is None:
        return
    name = model.__name__
    if getattr(_generated, name, None) is not model:
        report.failures.append(f"{operation_id}: {role} model {name} is not a generated wire model")
        return
    schema = schema_index.get(_normalize(name))
    if schema is None:
        report.failures.append(
            f"{operation_id}: {role} model {name} has no schema in the public contract"
        )
        return
    generated_required = {
        field_name for field_name, info in model.model_fields.items() if info.is_required()
    }
    snapshot_required = set(schema.get("required") or ())
    extra = sorted(generated_required - snapshot_required)
    if extra:
        report.failures.append(
            f"{operation_id}: {role} model {name} requires {extra} but the contract schema does not"
        )


def _request_schema_ref(document: Mapping[str, Any]) -> str | None:
    schema = (
        ((document.get("requestBody") or {}).get("content") or {}).get("application/json") or {}
    ).get("schema")
    if schema is None:
        return None
    return _ref_name(schema)


def _ref_name(schema: Mapping[str, Any]) -> str | None:
    ref = schema.get("$ref")
    if isinstance(ref, str):
        return ref.rsplit("/", 1)[-1]
    for option in schema.get("anyOf") or ():
        if isinstance(option, Mapping) and option.get("$ref"):
            return str(option["$ref"]).rsplit("/", 1)[-1]
    return None


def _declared_parameters(
    document: Mapping[str, Any], snapshot: Mapping[str, Any], location: str
) -> set[str]:
    names: set[str] = set()
    for parameter in document.get("parameters") or ():
        resolved = _resolve_ref(parameter, snapshot)
        if resolved.get("in") == location and resolved.get("name"):
            names.add(resolved["name"])
    return names


def _resolve_ref(value: Any, snapshot: Mapping[str, Any]) -> Any:
    ref = value.get("$ref") if isinstance(value, Mapping) else None
    if not ref:
        return value
    target: Any = snapshot
    for part in ref.lstrip("#/").split("/"):
        target = target[part]
    return target


def _normalize(name: str) -> str:
    return re.sub(r"[^0-9A-Za-z]", "", name)


def _schema_index(schemas: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    index: dict[str, Mapping[str, Any]] = {}
    for name, schema in schemas.items():
        if isinstance(schema, Mapping):
            index.setdefault(_normalize(name), schema)
    return index


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--openapi",
        type=Path,
        default=OPENAPI_PATH,
        help="public OpenAPI contract to check (default: docs/api/public-v1.openapi.json)",
    )
    args = parser.parse_args(argv)
    snapshot = json.loads(args.openapi.read_text(encoding="utf-8"))
    registry = default_registry()
    registry.validate()
    report = check_contract(registry, snapshot)
    print(format_report(report))
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
