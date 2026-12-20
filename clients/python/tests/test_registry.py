"""Registry semantics and every validation rule."""

from __future__ import annotations

import pytest
from fakes import make_operation

from dossier_client import operations
from dossier_client.errors import ConfigurationError
from dossier_client.operations import OPERATIONS, default_registry
from dossier_client.registry import (
    Operation,
    OperationRegistry,
    PaginationKind,
    ResponseKind,
    Scope,
    path_placeholders,
)


def assert_invalid(registry: OperationRegistry, fragment: str) -> None:
    with pytest.raises(ConfigurationError, match=fragment):
        registry.validate()


# -- the default table -------------------------------------------------------


def test_default_registry_is_valid() -> None:
    registry = default_registry()
    registry.validate()
    assert len(registry) == len(OPERATIONS) == 64


def test_default_operation_ids_are_the_contract_ids() -> None:
    contract = __import__("json").loads(
        (
            __import__("pathlib").Path(__file__).resolve().parents[3]
            / "docs"
            / "api"
            / "public-v1.openapi.json"
        ).read_text(encoding="utf-8")
    )
    contract_ids = {
        operation.get("operationId")
        for item in contract["paths"].values()
        for method, operation in item.items()
        if method in {"get", "post", "put", "patch", "delete"}
    }
    assert set(default_registry().ids()) == contract_ids
    assert len(contract_ids) == 64


def test_default_registry_covers_every_resource() -> None:
    resources = {operation.resource for operation in default_registry()}
    assert resources == {
        "shows",
        "stats",
        "episodes",
        "resources",
        "seasons",
        "people",
        "identity",
        "exports",
        "jobs",
        "tracks",
        "turns",
        "transcript",
        "training",
    }


def test_safe_operations_are_retry_safe() -> None:
    for operation in default_registry():
        if operation.method == "GET":
            assert operation.retry_safe is True, operation.id


def test_default_registry_never_exposes_forbidden_families() -> None:
    from dossier_client.paths import is_token_forbidden_path

    for operation in default_registry():
        assert not is_token_forbidden_path(operation.path), operation.id
        assert "captions" not in operation.path, operation.id
        assert "edit" not in operation.path.split("/"), operation.id


# -- registry container ------------------------------------------------------


def test_register_get_and_for_resource() -> None:
    registry = OperationRegistry()
    operation = make_operation()
    registry.register(operation)
    assert registry.get("shows_get") is operation
    assert registry.for_resource("shows") == (operation,)
    assert registry.for_resource("people") == ()
    assert len(registry) == 1
    with pytest.raises(KeyError, match="unknown operation"):
        registry.get("nope")


def test_extend_returns_a_new_registry() -> None:
    original = OperationRegistry((make_operation(),))
    extended = original.extend((make_operation(id="shows_list", path="/shows"),))
    assert original.ids() == ("shows_get",)
    assert extended.ids() == ("shows_get", "shows_list")


def test_operation_normalizes_method_and_path_params() -> None:
    operation = Operation(
        id="shows_get",
        method="get",
        path="/shows/{show_id}",
        resource="shows",
        required_scope=Scope.READ,
        request_model=None,
        response_model=None,
        path_params=["show_id"],  # type: ignore[arg-type]
    )
    assert operation.method == "GET"
    assert operation.path_params == ("show_id",)


def test_path_placeholders() -> None:
    assert path_placeholders("/shows/{show_id}/seasons/{season_id}") == ("show_id", "season_id")
    assert path_placeholders("/jobs") == ()


# -- validate() rules --------------------------------------------------------


def test_validate_fails_on_duplicate_ids() -> None:
    registry = OperationRegistry((make_operation(), make_operation(path="/other/{show_id}")))
    assert_invalid(registry, "duplicate operation id")


def test_validate_fails_on_duplicate_route() -> None:
    registry = OperationRegistry((make_operation(), make_operation(id="shows_other")))
    assert_invalid(registry, "duplicate route")


def test_validate_fails_on_undeclared_placeholder() -> None:
    assert_invalid(OperationRegistry((make_operation(path_params=()),)), "is not declared")


def test_validate_fails_on_declared_param_missing_from_path() -> None:
    registry = OperationRegistry((make_operation(path="/shows", path_params=("show_id",)),))
    assert_invalid(registry, "does not appear")


def test_validate_fails_on_duplicate_path_params() -> None:
    registry = OperationRegistry((make_operation(path_params=("show_id", "show_id")),))
    assert_invalid(registry, "path_params contains duplicates")


def test_validate_fails_on_duplicate_query_params() -> None:
    registry = OperationRegistry((make_operation(query_params=("limit", "limit")),))
    assert_invalid(registry, "query_params contains duplicates")


def test_validate_fails_on_write_scope_for_safe_method() -> None:
    assert_invalid(
        OperationRegistry((make_operation(required_scope=Scope.WRITE),)),
        "write scope on safe method",
    )


def test_validate_fails_on_read_scope_for_unsafe_method() -> None:
    registry = OperationRegistry((make_operation(method="PATCH", required_scope=Scope.READ),))
    assert_invalid(registry, "read scope on unsafe method")


def test_validate_fails_on_unsupported_method() -> None:
    assert_invalid(OperationRegistry((make_operation(method="FETCH"),)), "unsupported HTTP method")


def test_validate_fails_on_no_content_with_a_model() -> None:
    from dossier_client.models import ShowOut

    registry = OperationRegistry(
        (
            make_operation(
                method="DELETE",
                required_scope=Scope.WRITE,
                response_model=ShowOut,
                response_kind=ResponseKind.NO_CONTENT,
            ),
        )
    )
    assert_invalid(registry, "no-content response declares a model")


def test_validate_fails_on_model_response_without_model() -> None:
    assert_invalid(
        OperationRegistry((make_operation(response_model=None),)), "response has no model"
    )


def test_validate_fails_on_page_response_without_page_pagination() -> None:
    from dossier_client.models import PageShowOut

    registry = OperationRegistry(
        (
            make_operation(
                response_model=PageShowOut,
                response_kind=ResponseKind.PAGE,
                query_params=("limit", "offset"),
            ),
        )
    )
    assert_invalid(registry, "must declare PAGE pagination")


def test_validate_fails_on_page_response_without_limit_offset() -> None:
    from dossier_client.models import PageShowOut

    registry = OperationRegistry(
        (
            make_operation(
                response_model=PageShowOut,
                response_kind=ResponseKind.PAGE,
                pagination=PaginationKind.PAGE,
            ),
        )
    )
    assert_invalid(registry, "needs query parameter 'limit'")


def test_validate_fails_on_page_pagination_for_non_page_response() -> None:
    from dossier_client.models import ShowOut

    registry = OperationRegistry(
        (
            make_operation(
                response_model=ShowOut,
                pagination=PaginationKind.PAGE,
                query_params=("limit", "offset"),
            ),
        )
    )
    assert_invalid(registry, "PAGE pagination on a non-page response")


def test_validate_fails_on_request_model_for_get() -> None:
    from dossier_client.models import ShowCreate

    registry = OperationRegistry((make_operation(request_model=ShowCreate),))
    assert_invalid(registry, "request model on bodiless method")


def test_validate_fails_on_request_optional_without_model() -> None:
    assert_invalid(OperationRegistry((make_operation(request_optional=True),)), "request_optional")


def test_validate_fails_on_destructive_safe_method() -> None:
    assert_invalid(
        OperationRegistry((make_operation(destructive=True),)), "destructive flag on safe method"
    )


def test_validate_fails_on_mcp_exposed_destructive_read() -> None:
    registry = OperationRegistry(
        (
            make_operation(
                destructive=True,
                mcp_exposed=True,
            ),
        )
    )
    assert_invalid(registry, "MCP-exposed destructive read")


def test_validate_fails_on_mcp_exposed_capability_route() -> None:
    registry = OperationRegistry(
        (make_operation(path="/episodes/{show_id}/capability", path_params=("show_id",)),)
    )
    assert_invalid(registry, "MCP-exposed capability route")


def test_validate_fails_on_unknown_api_version() -> None:
    assert_invalid(OperationRegistry((make_operation(api_version="v2"),)), "unknown api_version")


def test_validate_fails_on_non_positive_timeout() -> None:
    assert_invalid(OperationRegistry((make_operation(timeout_seconds=0),)), "timeout_seconds")


def test_validate_fails_on_timeout_above_the_transport_ceiling() -> None:
    from dossier_client.transport import MAX_TIMEOUT_SECONDS

    assert_invalid(
        OperationRegistry((make_operation(timeout_seconds=MAX_TIMEOUT_SECONDS + 1),)),
        "timeout_seconds",
    )


def test_validate_fails_on_retry_safe_write_without_reason() -> None:
    registry = OperationRegistry(
        (make_operation(method="DELETE", required_scope=Scope.WRITE, retry_safe=True),)
    )
    assert_invalid(registry, "needs a retry_reason")


def test_validate_accepts_retry_safe_write_with_reason() -> None:
    registry = OperationRegistry(
        (
            make_operation(
                method="DELETE",
                required_scope=Scope.WRITE,
                retry_safe=True,
                retry_reason="DELETE is idempotent by contract",
            ),
        )
    )
    registry.validate()


def test_validate_accepts_retry_safe_safe_method_without_reason() -> None:
    OperationRegistry((make_operation(retry_safe=True),)).validate()


def test_validate_fails_on_api_prefix_in_path() -> None:
    registry = OperationRegistry((make_operation(path="/api/v1/shows/{show_id}"),))
    assert_invalid(registry, "relative to /api/v1")


def test_validate_fails_on_relative_path() -> None:
    assert_invalid(OperationRegistry((make_operation(path="shows/{show_id}"),)), "must start")


def test_validate_reports_every_problem_at_once() -> None:
    registry = OperationRegistry(
        (
            make_operation(api_version="v9"),
            make_operation(path="/shows", path_params=("show_id",)),
        )
    )
    with pytest.raises(ConfigurationError) as excinfo:
        registry.validate()
    message = str(excinfo.value)
    assert "unknown api_version" in message
    assert "does not appear in the path" in message


# -- CLI ----------------------------------------------------------------------


def test_cli_check_prints_the_table_and_validates(capsys: pytest.CaptureFixture[str]) -> None:
    from dossier_client.registry import main

    assert main(["--check"]) == 0
    out = capsys.readouterr()
    assert "shows_list" in out.out
    assert "registry OK: 64 operations" in out.out
    assert out.err == ""


def test_cli_check_fails_with_an_invalid_registry(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from dossier_client.registry import main

    invalid = OperationRegistry((make_operation(api_version="v9"),))
    monkeypatch.setattr(operations, "default_registry", lambda: invalid)
    assert main(["--check"]) == 1
    out = capsys.readouterr()
    assert "registry check failed" in out.err
