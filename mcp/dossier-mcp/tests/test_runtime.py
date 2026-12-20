"""Runtime: annotations, coded errors, redaction, correlation and gates."""

from __future__ import annotations

import pytest
from dossier_client.errors import (
    ConfigurationError,
    FieldError,
    NotFoundError,
    PermissionDeniedError,
    TransportError,
)
from dossier_client.registry import SAFE_METHODS

from dossier_mcp import operations, runtime


def test_annotations_follow_registry_metadata() -> None:
    for operation in operations.MCP_OPERATIONS:
        annotations = runtime.annotation_for(operation)
        if operation.method in SAFE_METHODS:
            assert annotations.read_only_hint is True
            assert annotations.destructive_hint is False
        elif operation.destructive:
            assert annotations.read_only_hint is False
            assert annotations.destructive_hint is True
        else:
            assert annotations.read_only_hint is False
            assert annotations.destructive_hint is False


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (400, "INVALID_INPUT"),
        (401, "AUTH_FAILED"),
        (403, "FORBIDDEN"),
        (404, "NOT_FOUND"),
        (409, "CONFLICT"),
        (413, "PAYLOAD_TOO_LARGE"),
        (415, "UNSUPPORTED_MEDIA_TYPE"),
        (416, "RANGE_NOT_SATISFIABLE"),
        (422, "INVALID_INPUT"),
        (428, "PRECONDITION_REQUIRED"),
        (429, "RATE_LIMITED"),
        (500, "SERVER_ERROR"),
        (502, "UPSTREAM_ERROR"),
        (503, "UPSTREAM_ERROR"),
        (504, "UPSTREAM_ERROR"),
    ],
)
def test_status_code_table(status: int, code: str) -> None:
    assert runtime.status_code_for(status) == code


def test_unknown_status_classification() -> None:
    assert runtime.status_code_for(418) == "HTTP_ERROR"
    assert runtime.status_code_for(599) == "SERVER_ERROR"


def test_envelope_is_preserved_in_the_message() -> None:
    exc = NotFoundError(
        "missing show",
        code="show_not_found",
        status=404,
        request_id="req-1",
        errors=(FieldError(field="show_id", code="invalid", detail="bad uuid"),),
    )
    mapped = runtime.error_from_client(exc)
    assert mapped.code == "NOT_FOUND"
    assert "show_not_found" in mapped.message
    assert "missing show" in mapped.message
    assert "req-1" in mapped.message
    assert "show_id" in mapped.message


def test_read_only_violation_maps_to_read_only() -> None:
    exc = PermissionDeniedError(
        "read-only mode blocks POST shows_create", code="read_only_violation"
    )
    assert runtime.error_from_client(exc).code == "READ_ONLY"


def test_transport_maps_to_upstream_error() -> None:
    assert runtime.error_from_client(TransportError("boom")).code == "UPSTREAM_ERROR"


def test_configuration_maps_to_config_error() -> None:
    assert runtime.error_from_client(ConfigurationError("bad url")).code == "CONFIG_ERROR"


def test_untyped_error_maps_to_http_error() -> None:
    from dossier_client.errors import DossierClientError

    assert runtime.error_from_client(DossierClientError("odd")).code == "HTTP_ERROR"


def test_safe_message_redacts_every_secret_shape() -> None:
    text = runtime.safe_message(
        RuntimeError(
            "Authorization: Bearer dos_abc123 failed; password=hunter2; "
            "url http://admin:topsecret@host/x"
        ),
        secrets=("hunter2",),
    )
    assert "dos_abc123" not in text
    assert "hunter2" not in text
    assert "topsecret" not in text
    assert "[REDACTED]" in text


def test_safe_message_replaces_the_configured_secret_verbatim() -> None:
    text = runtime.safe_message(
        RuntimeError("sent pfx-12345 to the server"), secrets=("pfx-12345",)
    )
    assert "pfx-12345" not in text


def test_dossier_errors_maps_value_error() -> None:
    @runtime.dossier_errors
    def tool() -> None:
        raise ValueError("bad input")

    with pytest.raises(runtime.DossierMcpError) as caught:
        tool()
    assert caught.value.code == "INVALID_INPUT"


def test_dossier_errors_maps_unexpected_failure() -> None:
    @runtime.dossier_errors
    def tool() -> None:
        raise RuntimeError("boom")

    with pytest.raises(runtime.DossierMcpError) as caught:
        tool()
    assert caught.value.code == "INTERNAL_ERROR"
    assert "boom" in caught.value.message


def test_dossier_errors_passes_tool_errors_through() -> None:
    @runtime.dossier_errors
    def tool() -> None:
        raise runtime.DossierMcpError("READ_ONLY", "no writes")

    with pytest.raises(runtime.DossierMcpError) as caught:
        tool()
    assert caught.value.code == "READ_ONLY"


def test_correlation_id_is_scoped_to_the_call() -> None:
    seen: list[str | None] = []

    @runtime.dossier_errors
    def tool() -> None:
        seen.append(runtime.get_correlation_id())

    tool()
    assert seen[0]
    assert runtime.get_correlation_id() is None


def test_require_confirm() -> None:
    runtime.require_confirm(True, "delete_thing")
    with pytest.raises(runtime.DossierMcpError) as caught:
        runtime.require_confirm(False, "delete_thing")
    assert caught.value.code == "CONFIRMATION_REQUIRED"
    assert "confirm=true" in caught.value.message


def test_write_gate() -> None:
    runtime.set_read_only(True)
    with pytest.raises(runtime.DossierMcpError) as caught:
        runtime.ensure_writes_allowed()
    assert caught.value.code == "READ_ONLY"
    runtime.set_read_only(False)
    runtime.ensure_writes_allowed()


def test_max_rows_round_trip() -> None:
    runtime.set_max_rows(5)
    assert runtime.get_max_rows() == 5


def test_missing_client_fails_closed() -> None:
    with pytest.raises(runtime.DossierMcpError) as caught:
        runtime.get_client()
    assert caught.value.code == "CONFIG_ERROR"


def test_error_string_carries_the_code() -> None:
    assert str(runtime.DossierMcpError("NOT_FOUND", "gone")).startswith("NOT_FOUND:")
