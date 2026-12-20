"""Shared test helpers: prepared requests and small synthetic registries."""

from __future__ import annotations

from typing import Any

from dossier_client.models import MicOut
from dossier_client.registry import Operation, OperationRegistry, Scope
from dossier_client.transport import PreparedRequest, Timeout


def make_request(
    method: str = "GET",
    url: str = "https://dossier.example.com/api/v1/shows",
    headers: dict[str, str] | None = None,
    content: bytes | None = None,
    timeout: Timeout | None = None,
) -> PreparedRequest:
    """A valid prepared request with sensible defaults."""
    return PreparedRequest(
        method=method,
        url=url,
        headers=headers or {},
        content=content,
        timeout=timeout or Timeout(),
    )


def make_operation(**overrides: Any) -> Operation:
    """A valid base operation with optional overrides."""
    values: dict[str, Any] = {
        "id": "shows_get",
        "method": "GET",
        "path": "/shows/{show_id}",
        "resource": "shows",
        "required_scope": Scope.READ,
        "request_model": None,
        "response_model": MicOut,
        "path_params": ("show_id",),
    }
    values.update(overrides)
    return Operation(**values)


def single_operation_registry(**overrides: Any) -> OperationRegistry:
    """A one-operation registry for executor tests."""
    return OperationRegistry((make_operation(**overrides),))
