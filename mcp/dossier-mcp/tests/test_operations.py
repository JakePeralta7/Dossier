"""Operation table invariants: derived from the client registry, fail closed."""

from __future__ import annotations

import pytest
from dossier_client import Operation, default_registry
from dossier_client.errors import ConfigurationError
from dossier_client.models import ShowOut
from dossier_client.registry import SAFE_METHODS, ResponseKind, Scope

from dossier_mcp import operations


def test_table_is_the_exposed_client_subset() -> None:
    exposed = {operation.id for operation in operations.MCP_OPERATIONS}
    assert exposed == {operation.id for operation in default_registry() if operation.mcp_exposed}
    assert len(exposed) == len(operations.MCP_OPERATIONS)


def test_expected_surface_counts() -> None:
    assert len(operations.read_operations()) == 27
    assert len(operations.write_operations()) == 37
    assert len(operations.destructive_operations()) == 10
    assert len(operations.MCP_OPERATIONS) == 64


def test_every_exposed_operation_is_json_tool_material() -> None:
    allowed = {
        ResponseKind.MODEL,
        ResponseKind.PAGE,
        ResponseKind.ARRAY,
        ResponseKind.NO_CONTENT,
    }
    for operation in operations.MCP_OPERATIONS:
        assert operation.response_kind in allowed
        assert operation.path.startswith("/")
        assert not operation.path.startswith("/api/")


def test_no_exposed_operation_is_in_a_forbidden_family() -> None:
    for operation in operations.MCP_OPERATIONS:
        absolute = "/api/v1" + operation.path
        assert not operations.is_excluded_path(absolute), operation.id


def test_read_operations_use_safe_methods_and_writes_do_not() -> None:
    assert all(operation.method in SAFE_METHODS for operation in operations.read_operations())
    assert all(operation.method not in SAFE_METHODS for operation in operations.write_operations())


def test_destructive_operations_are_writes() -> None:
    for operation in operations.destructive_operations():
        assert operation.method not in SAFE_METHODS
        assert not operation.mcp_exposed or operation.destructive


def test_registry_restricted_to_the_table_validates() -> None:
    registry = operations.mcp_registry()
    registry.validate()
    assert set(registry.ids()) == {operation.id for operation in operations.MCP_OPERATIONS}


def test_unknown_operation_id_is_rejected() -> None:
    with pytest.raises(ConfigurationError, match="not exposed"):
        operations.get("settings_update")
    with pytest.raises(ConfigurationError, match="not exposed"):
        operations.get("no_such_operation")


def test_exclusion_reason_is_none_for_exposed_operations() -> None:
    for operation in operations.MCP_OPERATIONS:
        assert operations.exclusion_reason(operation) is None


def test_excluded_operations_always_have_a_reason() -> None:
    for operation, reason in operations.EXCLUDED_OPERATIONS:
        assert reason
        assert operations.exclusion_reason(operation) == reason


def _operation(path: str, *, mcp_exposed: bool = True) -> Operation:
    return Operation(
        id="synthetic_operation",
        method="GET",
        path=path,
        resource="synthetic",
        required_scope=Scope.READ,
        request_model=None,
        response_model=ShowOut,
        mcp_exposed=mcp_exposed,
    )


@pytest.mark.parametrize(
    "path",
    [
        "/settings",
        "/setup/status",
        "/auth/tokens",
        "/episodes/abc/edit/session",
        "/episodes/abc/media",
        "/episodes/abc/captions.srt",
    ],
)
def test_synthetic_forbidden_operations_are_excluded(path: str) -> None:
    assert operations.exclusion_reason(_operation(path)) is not None


def test_synthetic_allowed_operation_is_exposed() -> None:
    assert operations.exclusion_reason(_operation("/shows/{show_id}")) is None


def test_exposed_operation_in_a_forbidden_family_aborts_startup() -> None:
    # Fail closed: an operation the registry marks exposed must never be
    # silently dropped from the tool surface.
    with pytest.raises(ConfigurationError, match="mcp_exposed but excluded"):
        operations._abort_on_exposed_exclusions(
            ((_operation("/settings"), "excluded path segment (settings)"),)
        )


def test_unexposed_operation_is_quietly_excluded() -> None:
    operations._abort_on_exposed_exclusions(
        (
            (
                _operation("/shows", mcp_exposed=False),
                "the client registry marks it mcp_exposed=False",
            ),
        )
    )


def test_unexposed_flag_excludes() -> None:
    operation = Operation(
        id="unexposed",
        method="GET",
        path="/shows",
        resource="shows",
        required_scope=Scope.READ,
        request_model=None,
        response_model=ShowOut,
        mcp_exposed=False,
    )
    assert "mcp_exposed" in (operations.exclusion_reason(operation) or "")
