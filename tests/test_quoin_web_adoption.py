"""Adoption contract for shared ``quoin-web`` logging, redaction and errors.

Dossier keeps its host wire contract (the OpenAPI ``ErrorOut``/``FieldErrorOut``
models and ``errors(...)`` builder, error codes/statuses, ``HTTPError``
normalization, request-id carrier, validation fallbacks, safe 500 and local
redaction policy/installation wiring). The RFC 9457 envelope, validation
flattening, FastAPI response helper, JSON formatter, redaction policy/filter,
request-id contextvar/filter/middleware and raw-ASGI helpers come from the
exact-pinned package.
"""

from __future__ import annotations

import inspect
import json
import logging
import re
import tomllib
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
import quoin_web
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.testclient import TestClient
from pydantic import Field, field_validator
from quoin_web.fastapi import ProblemDetail, ProblemFieldError
from quoin_web.logging_config import JsonFormatter as SharedJsonFormatter
from quoin_web.redaction import (
    LogExemption,
    RedactionPolicy,
)
from quoin_web.redaction import RedactionFilter as SharedRedactionFilter
from quoin_web.request_id import RequestIdFilter as SharedRequestIdFilter
from quoin_web.request_id import RequestIdMiddleware as SharedRequestIdMiddleware
from quoin_web.request_id import request_id_var as shared_request_id_var

from app.api import errors as api_errors
from app.api import middleware as api_middleware
from app.api.schemas import errors as error_schemas
from app.api.schemas.common import APIModel
from app.api.schemas.errors import ErrorOut, FieldErrorOut
from app.core import log_redaction
from app.core import logging as host_logging
from app.core.exceptions import ConflictError
from app.core.logging import RequestIdFilter, request_id_var
from app.core.registry import UnknownRegistration

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT_PATH = ROOT / "pyproject.toml"


@pytest.fixture(scope="session", autouse=True)
def migrated_database() -> None:
    """These checks are pure/unit; skip conftest's Postgres migration."""


def _pyproject() -> dict[str, Any]:
    return tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))


def _dependency_name(requirement: str) -> str:
    name = re.split(r"[\[<>=!~;\s]", requirement, maxsplit=1)[0]
    return re.sub(r"[-_.]+", "-", name).lower()


def test_quoin_web_is_exactly_pinned_with_fastapi_extra_and_runtime_only() -> None:
    project = _pyproject()["project"]
    runtime = [str(item) for item in project.get("dependencies", [])]
    matching = [item for item in runtime if _dependency_name(item) == "quoin-web"]
    assert matching == ["quoin-web[fastapi]==0.1.0"]
    dev = project["optional-dependencies"]["dev"]
    assert all(_dependency_name(str(item)) != "quoin-web" for item in dev)


def test_lockfile_pins_the_published_quoin_web_artifact() -> None:
    lock_text = (ROOT / "uv.lock").read_text(encoding="utf-8")
    assert "quoin_web-0.1.0-py3-none-any.whl" in lock_text
    lock = tomllib.loads(lock_text)
    quoin_web_packages = [entry for entry in lock["package"] if entry["name"] == "quoin-web"]
    assert len(quoin_web_packages) == 1
    package = quoin_web_packages[0]
    assert package["version"] == "0.1.0"
    assert package["source"] == {"registry": "https://pypi.org/simple"}
    assert package["wheels"], "uv.lock carries no hashed wheel for quoin-web"
    assert package["sdist"], "uv.lock carries no hashed sdist for quoin-web"
    assert package["optional-dependencies"] == {"fastapi": [{"name": "fastapi"}]}

    dossier = next(entry for entry in lock["package"] if entry["name"] == "dossier")
    assert {"name": "quoin-web", "extra": ["fastapi"]} in dossier["dependencies"]
    assert [
        requirement
        for requirement in dossier["metadata"]["requires-dist"]
        if requirement["name"] == "quoin-web"
    ] == [{"name": "quoin-web", "extras": ["fastapi"], "specifier": "==0.1.0"}]


def test_errors_module_uses_shared_helpers_without_local_duplicates() -> None:
    source = inspect.getsource(api_errors)
    assert "from quoin_web.fastapi import" in source
    assert "from quoin_web.problems import" in source
    for symbol in (
        "FastAPIProblemConfig",
        "shared_problem_payload",
        "shared_problem_response",
        "flatten_validation_error",
    ):
        assert symbol in source, symbol
    assert api_errors.PROBLEM_MEDIA_TYPE is quoin_web.PROBLEM_MEDIA_TYPE
    # The envelope construction/title/status helpers are the package's.
    assert "HTTPStatus" not in source
    assert '"type": "about:blank"' not in source
    assert "def _title" not in source


def test_schema_module_keeps_host_models_and_uses_shared_wire_constants() -> None:
    source = inspect.getsource(error_schemas)
    assert "from quoin_web.problems import DEFAULT_PROBLEM_TYPE, PROBLEM_MEDIA_TYPE" in source
    assert "class FieldErrorOut(APIModel)" in source
    assert "class ErrorOut(APIModel)" in source
    assert "def errors(" in source
    assert ErrorOut is not ProblemDetail
    assert FieldErrorOut is not ProblemFieldError
    assert error_schemas.COMMON_ERRORS[404]["model"] is ErrorOut
    assert error_schemas.COMMON_ERRORS[404]["content"] == {
        api_errors.PROBLEM_MEDIA_TYPE: {"schema": {"$ref": "#/components/schemas/ErrorOut"}}
    }
    assert error_schemas.errors(404, 422) == {
        404: error_schemas.COMMON_ERRORS[404],
        422: error_schemas.COMMON_ERRORS[422],
    }


def test_host_openapi_error_schema_is_preserved() -> None:
    from app.main import app

    schema = app.openapi()
    schemas = schema["components"]["schemas"]
    assert "ErrorOut" in schemas
    assert "FieldErrorOut" in schemas
    assert "ProblemDetail" not in schemas
    assert "ProblemFieldError" not in schemas
    assert schemas["ErrorOut"]["properties"]["type"]["default"] == "about:blank"
    assert schemas["ErrorOut"]["additionalProperties"] is False


def test_logging_redaction_and_request_id_use_shared_helpers_with_thin_wrappers() -> None:
    # The shared package owns the formatter, filter, contextvar and middleware
    # implementations; host modules keep only thin policy/interface wrappers.
    assert issubclass(host_logging.JsonFormatter, SharedJsonFormatter)
    assert issubclass(log_redaction.RedactionFilter, SharedRedactionFilter)
    assert issubclass(host_logging.RequestIdFilter, SharedRequestIdFilter)
    assert issubclass(api_middleware.RequestIdMiddleware, SharedRequestIdMiddleware)
    assert request_id_var is shared_request_id_var

    logging_source = inspect.getsource(host_logging)
    assert "from quoin_web.logging_config import" in logging_source
    assert "from quoin_web.redaction import" in logging_source
    assert "from quoin_web.request_id import" in logging_source
    assert "def _rfc3339_utc" not in logging_source
    assert "ContextVar(" not in logging_source
    assert "class JsonFormatter(logging.Formatter)" not in logging_source
    assert "request_id_var = " not in logging_source

    redaction_source = inspect.getsource(log_redaction)
    assert "from quoin_web.redaction import" in redaction_source
    assert "RedactionPolicy(" in redaction_source
    assert "LogExemption(" in redaction_source
    assert "RedactionRule(" in redaction_source
    for shared_rule in (
        "_URL_USERINFO",
        "_SENSITIVE_KEY",
        "_SENSITIVE_VALUE",
        "_QUOTED",
        "_redact_quoted",
    ):
        assert shared_rule not in redaction_source

    middleware_source = inspect.getsource(api_middleware)
    assert "from quoin_web.request_id import" in middleware_source
    assert "class RequestIdMiddleware:" not in middleware_source
    assert "normalize_request_id(" in middleware_source
    # Errors still resolve the id through the host helper (reading quoin-web).
    errors_source = inspect.getsource(api_errors)
    assert "from app.core.logging import get_current_request_id" in errors_source

    # Host policy extends the shared policy with Dossier's token shape/query
    # rule and its one exact setup-token exemption.
    assert isinstance(log_redaction.REDACTION_POLICY, RedactionPolicy)
    assert log_redaction.REDACTION_POLICY.exemptions == (
        LogExemption(logger_name="dossier.setup", message_template="setup_token=%s"),
    )
    assert len(log_redaction.REDACTION_POLICY.extra_rules) == 2


def test_request_id_context_comes_from_shared_quoin_web_contextvar() -> None:
    assert request_id_var is shared_request_id_var
    token = shared_request_id_var.set("corr-shared")
    try:
        payload = api_errors.problem_payload(
            status=404,
            code="NotFoundError",
            detail="missing",
            instance="/api/shows/1",
        )
        assert payload["request_id"] == "corr-shared"
        assert host_logging.get_current_request_id() == "corr-shared"
        record = logging.LogRecord(
            "dossier.test",
            logging.INFO,
            __file__,
            1,
            "hello",
            (),
            None,
        )
        assert RequestIdFilter().filter(record) is True
        assert record.request_id == "corr-shared"  # type: ignore[attr-defined]
        request = Request(
            {
                "type": "http",
                "method": "GET",
                "path": "/api/shows/1",
                "headers": [],
                "query_string": b"",
                "scheme": "http",
                "server": ("testserver", 80),
            }
        )
        response = api_errors.problem_response(
            request,
            status=404,
            code="NotFoundError",
            detail="missing",
        )
        assert json.loads(response.body)["request_id"] == "corr-shared"
    finally:
        shared_request_id_var.reset(token)

    assert host_logging.get_current_request_id() == ""
    payload = api_errors.problem_payload(
        status=404,
        code="NotFoundError",
        detail="missing",
        instance="/api/shows/1",
    )
    assert "request_id" not in payload
    request = Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/api/shows/1",
            "headers": [],
            "query_string": b"",
            "scheme": "http",
            "server": ("testserver", 80),
        }
    )
    response = api_errors.problem_response(
        request,
        status=404,
        code="NotFoundError",
        detail="missing",
    )
    response_body = json.loads(response.body)
    assert response_body["instance"] == "/api/shows/1"
    assert "request_id" not in response_body


def test_problem_payload_and_response_match_host_wire_contract() -> None:
    errors = [{"field": "name", "code": "missing", "detail": "Field required"}]
    token = shared_request_id_var.set("corr-wire")
    try:
        payload = api_errors.problem_payload(
            status=422,
            code="ValidationError",
            detail="request validation failed",
            instance="/api/shows",
            errors=errors,
        )
        request = Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/api/shows",
                "headers": [],
                "query_string": b"",
                "scheme": "http",
                "server": ("testserver", 80),
            }
        )
        response = api_errors.problem_response(
            request,
            status=422,
            code="ValidationError",
            detail="request validation failed",
            errors=errors,
        )
    finally:
        shared_request_id_var.reset(token)

    expected = {
        "type": "about:blank",
        "title": "Unprocessable Content",
        "status": 422,
        "detail": "request validation failed",
        "instance": "/api/shows",
        "code": "ValidationError",
        "request_id": "corr-wire",
        "errors": errors,
    }
    assert payload == expected
    assert response.headers["content-type"] == "application/problem+json"
    assert json.loads(response.body) == expected
    # Empty errors/instance are omitted, matching the historical envelope.
    minimal = api_errors.problem_payload(
        status=400, code="InvalidHost", detail="untrusted host header", instance="", errors=[]
    )
    assert minimal == {
        "type": "about:blank",
        "title": "Bad Request",
        "status": 400,
        "detail": "untrusted host header",
        "code": "InvalidHost",
    }


class _StrictBody(APIModel):
    name: str = Field(min_length=1)
    count: int
    labels: dict[str, int] = Field(default_factory=dict)
    pet_id: UUID | None = None


class _CustomValidatedBody(APIModel):
    name: str

    @field_validator("name")
    @classmethod
    def _reject_with_input(cls, value: str) -> str:
        raise ValueError(f"invalid name {value} password=validator-secret")


def _make_error_client() -> TestClient:
    app = FastAPI()
    api_errors.install_error_handlers(app)

    @app.get("/domain")
    def domain() -> None:
        raise ConflictError("duplicate name")

    @app.get("/unknown")
    def unknown() -> None:
        raise UnknownRegistration("tasks: unknown key 'typo'")

    @app.get("/http")
    def http() -> None:
        raise HTTPException(
            status_code=418,
            detail={"b": 1, "a": 2},
            headers={"X-Host-Header": "kept"},
        )

    @app.post("/strict")
    def strict(body: _StrictBody) -> dict[str, bool]:
        _ = body
        return {"ok": True}

    @app.post("/custom")
    def custom(body: _CustomValidatedBody) -> dict[str, bool]:
        _ = body
        return {"ok": True}

    @app.get("/boom")
    def boom() -> None:
        raise RuntimeError("secret detail")

    return TestClient(app, raise_server_exceptions=False)


def test_host_handlers_keep_codes_status_headers_and_safe_500() -> None:
    client = _make_error_client()

    domain = client.get("/domain")
    assert domain.status_code == 409
    assert domain.json()["code"] == "ConflictError"
    assert domain.json()["detail"] == "duplicate name"

    unknown = client.get("/unknown")
    assert unknown.status_code == 422
    assert unknown.json()["code"] == "UnknownRegistration"

    http = client.get("/http")
    assert http.status_code == 418
    assert http.headers["x-host-header"] == "kept"
    assert http.headers["content-type"] == "application/problem+json"
    assert http.json()["code"] == "HTTPError"
    assert http.json()["title"] == "I'm a Teapot"
    assert http.json()["detail"] == '{"a": 2, "b": 1}'

    boom = client.get("/boom")
    assert boom.status_code == 500
    assert boom.headers["content-type"] == "application/problem+json"
    assert boom.json()["code"] == "InternalError"
    assert boom.json()["detail"] == "internal server error"
    assert "secret detail" not in boom.text
    # The traceback still reaches the server log; only the body is fixed.
    assert 'logger.exception("unhandled API error", exc_info=exc)' in inspect.getsource(api_errors)


def test_validation_error_applies_safe_policy_without_echoing_input() -> None:
    response = _make_error_client().post(
        "/strict",
        json={
            "name": "",
            "count": "secret-count-value",
            "labels": {"secret-key": "secret-label-value"},
            "secret-extra-key": "secret-extra-value",
        },
    )

    assert response.status_code == 422
    body = response.json()
    assert body["code"] == "ValidationError"
    assert body["detail"] == "request validation failed"
    errors = {item["field"]: item for item in body["errors"]}
    assert errors["name"] == {
        "field": "name",
        "code": "string_too_short",
        "detail": "String should have at least 1 character",
    }
    assert errors["count"] == {
        "field": "count",
        "code": "int_parsing",
        "detail": "invalid value",
    }
    assert errors["labels.<key>"] == {
        "field": "labels.<key>",
        "code": "int_parsing",
        "detail": "invalid value",
    }
    assert errors["<extra>"] == {
        "field": "<extra>",
        "code": "extra_forbidden",
        "detail": "Extra inputs are not permitted",
    }
    for secret in (
        "secret-count-value",
        "secret-key",
        "secret-label-value",
        "secret-extra-key",
        "secret-extra-value",
    ):
        assert secret not in response.text


def test_custom_validator_and_uuid_parsing_never_echo_submitted_input() -> None:
    client = _make_error_client()

    custom = client.post("/custom", json={"name": "planted-secret-input"})
    assert custom.status_code == 422
    assert custom.json()["errors"] == [
        {"field": "name", "code": "value_error", "detail": "invalid value"}
    ]
    assert "planted-secret-input" not in custom.text
    assert "validator-secret" not in custom.text

    parsed = client.post(
        "/strict",
        json={"name": "ok", "count": 1, "pet_id": "ZZZ-planted-uuid-secret"},
    )
    assert parsed.status_code == 422
    assert parsed.json()["errors"] == [
        {"field": "pet_id", "code": "uuid_parsing", "detail": "invalid value"}
    ]
    assert "planted-uuid-secret" not in parsed.text
    assert "found" not in parsed.text


def test_validation_details_keep_request_fallback_and_redact_allowlisted_text() -> None:
    exc = RequestValidationError(
        [
            {
                "loc": ("body", "token"),
                "type": "string_type",
                "msg": "Invalid token=leak-me",
            },
            {
                "loc": ("body",),
                "type": "dict_type",
                "msg": "Input should be a valid dictionary",
            },
            {
                "loc": ("header", "If-Match"),
                "type": "string_type",
                "msg": "Input should be a valid string",
            },
        ]
    )

    assert api_errors._validation_details(exc) == [
        {"field": "token", "code": "string_type", "detail": "Invalid token=[REDACTED]"},
        {
            "field": "request",
            "code": "dict_type",
            "detail": "Input should be a valid dictionary",
        },
        {
            "field": "<key>",
            "code": "string_type",
            "detail": "Input should be a valid string",
        },
    ]
