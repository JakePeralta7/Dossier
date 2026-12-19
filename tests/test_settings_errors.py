"""Settings-store errors own their HTTP mapping; the API layer only renders it.

DB-free by design (runs with ``--noconftest``): the rendered-envelope checks
build a bare Starlette request, and the ratchets parse the two modules with
``ast`` so the mapping cannot drift back into the transport layer or pick up a
framework dependency.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import pytest
from starlette.requests import Request

from app.api.settings import _settings_error_response
from app.core.settings_errors import (
    SettingsConflictError,
    SettingsKeyInvalidError,
    SettingsKeyMissingError,
    SettingsSecretUnavailableError,
    SettingsStoreError,
    SettingsStoreUnavailableError,
    SettingsValidationError,
)

ROOT = Path(__file__).resolve().parents[1]
API_SETTINGS = ROOT / "app" / "api" / "settings.py"
ERRORS_MODULE = ROOT / "app" / "core" / "settings_errors.py"
SECRET_CODES = frozenset(
    {"settings_secret_unreadable", "settings_key_missing", "settings_key_invalid"}
)


def _request(path: str = "/api/settings") -> Request:
    return Request(
        {
            "type": "http",
            "method": "GET",
            "path": path,
            "headers": [],
            "query_string": b"",
        }
    )


def _function_node(path: Path, name: str) -> ast.FunctionDef:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} not found in {path}")


def _subclasses(cls: type) -> list[type]:
    found: list[type] = []
    for child in cls.__subclasses__():
        found.append(child)
        found.extend(_subclasses(child))
    return found


# (error, status, api code, detail) - the golden table, one instance per class.
GOLDEN = [
    (SettingsConflictError(), 409, "settings_conflict", "settings revision conflict"),
    (
        SettingsValidationError({"title": "required"}),
        422,
        "ValidationError",
        "settings validation failed",
    ),
    (
        SettingsKeyMissingError(),
        503,
        "settings_key_missing",
        "settings encryption key is not configured",
    ),
    (
        SettingsKeyInvalidError(),
        503,
        "settings_key_invalid",
        "settings encryption key is not configured",
    ),
    (
        SettingsSecretUnavailableError(),
        503,
        "settings_secret_unreadable",
        "stored secret cannot be decrypted",
    ),
    (
        SettingsStoreUnavailableError(),
        503,
        "settings_store_unavailable",
        "settings store is unavailable",
    ),
    (SettingsStoreError("boom"), 503, "settings_store_error", "settings store is unavailable"),
]


@pytest.mark.parametrize(("error", "status", "code", "detail"), GOLDEN)
def test_golden_mapping(error: SettingsStoreError, status: int, code: str, detail: str) -> None:
    assert (error.status_code, error.api_code, error.detail) == (status, code, detail)


@pytest.mark.parametrize("code", sorted(SECRET_CODES))
def test_base_class_maps_ad_hoc_secret_codes(code: str) -> None:
    error = SettingsStoreError("stored secret cannot be decrypted", code=code)
    assert error.status_code == 503
    assert error.api_code == code
    assert error.detail == "stored secret cannot be decrypted"
    assert error.api_fields is None


def test_base_class_unknown_code_falls_back_to_unavailable() -> None:
    error = SettingsStoreError("boom", code="settings_unknown")
    assert error.status_code == 503
    assert error.api_code == "settings_unknown"
    assert error.detail == "settings store is unavailable"
    assert error.api_fields is None


class _CodedSubclass(SettingsStoreError):
    """A subclass with its own fixed mapping, constructed with an ad-hoc code."""

    status_code = 503
    detail = "subclass detail"


def test_subclass_keeps_its_fixed_detail_for_an_explicit_code() -> None:
    error = _CodedSubclass("boom", code="settings_key_missing")
    assert error.api_code == "settings_key_missing"
    assert error.detail == "subclass detail"


def test_subclass_detail_ignores_an_instance_code() -> None:
    error = SettingsKeyInvalidError()
    error.code = "settings_key_missing"
    assert error.detail == "settings encryption key is not configured"


def test_validation_owns_the_fields_mapping() -> None:
    fields = {"title": "required"}
    error = SettingsValidationError(fields)
    assert error.api_fields is error.fields
    assert error.api_fields == fields


@pytest.mark.parametrize(("error", "status", "code", "detail"), GOLDEN)
def test_only_validation_exposes_fields(
    error: SettingsStoreError, status: int, code: str, detail: str
) -> None:
    del status, code, detail
    if isinstance(error, SettingsValidationError):
        assert error.api_fields == error.fields
    else:
        assert error.api_fields is None


@pytest.mark.parametrize(("error", "status", "code", "detail"), GOLDEN)
def test_rendered_envelope(error: SettingsStoreError, status: int, code: str, detail: str) -> None:
    response = _settings_error_response(_request(), error)
    assert response.status_code == status
    assert response.headers["content-type"].startswith("application/problem+json")
    body = json.loads(response.body)
    assert body["status"] == status
    assert body["code"] == code
    assert body["detail"] == detail
    assert "fields" not in body
    if isinstance(error, SettingsValidationError):
        assert {item["field"]: item["detail"] for item in body["errors"]} == error.fields
    else:
        assert "errors" not in body


def test_validation_fields_are_normalized_for_the_envelope() -> None:
    error = SettingsValidationError(
        {"s3_access_key.list.0": "bad access key", "unknown.list.0": "also bad"}
    )
    body = json.loads(_settings_error_response(_request(), error).body)
    assert {item["field"]: item["detail"] for item in body["errors"]} == {
        "s3_access_key": "bad access key",
        "unknown.list.0": "also bad",
    }
    assert {item["code"] for item in body["errors"]} == {"ValidationError"}


def test_handler_is_one_generic_problem_response() -> None:
    handler = _function_node(API_SETTINGS, "_settings_error_response")
    calls = [node for node in ast.walk(handler) if isinstance(node, ast.Call)]
    assert [
        call for call in calls if isinstance(call.func, ast.Name) and call.func.id == "isinstance"
    ] == []
    literals = {
        node.value
        for node in ast.walk(handler)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    assert literals.isdisjoint(SECRET_CODES)
    problem_calls = [
        call
        for call in calls
        if isinstance(call.func, ast.Name) and call.func.id == "problem_response"
    ]
    assert len(problem_calls) == 1


def test_error_module_imports_stdlib_only() -> None:
    tree = ast.parse(ERRORS_MODULE.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.module is not None
            imported.add(node.module.split(".")[0])
    assert imported <= set(sys.stdlib_module_names)


@pytest.mark.parametrize(
    "cls", [SettingsStoreError, *_subclasses(SettingsStoreError)], ids=lambda cls: cls.__name__
)
def test_every_error_class_declares_status_and_detail(cls: type[SettingsStoreError]) -> None:
    assert cls.status_code in {409, 422, 503}
    assert isinstance(cls.detail, str)
    assert cls.detail
