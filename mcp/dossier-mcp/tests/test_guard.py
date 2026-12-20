"""Read-only enforcement at both seams: registration-time gate and client seam."""

from __future__ import annotations

import pytest
from dossier_client import DossierClient
from dossier_client.errors import PermissionDeniedError
from dossier_client.testing import FakeTransport

from dossier_mcp import runtime
from dossier_mcp.plugins import ReadOnlyGuard

WRITE_METHODS = ("POST", "PUT", "PATCH", "DELETE")
SAFE_METHODS = ("GET", "HEAD", "OPTIONS")


class _Context:
    """The only attribute the guard reads."""

    def __init__(self, method: str) -> None:
        self.method = method


@pytest.mark.parametrize("method", WRITE_METHODS)
def test_guard_blocks_writes_when_read_only(method: str) -> None:
    runtime.set_read_only(True)
    with pytest.raises(runtime.DossierMcpError) as caught:
        ReadOnlyGuard().before_request(_Context(method))  # type: ignore[arg-type]
    assert caught.value.code == "READ_ONLY"


@pytest.mark.parametrize("method", SAFE_METHODS)
def test_guard_allows_reads_when_read_only(method: str) -> None:
    runtime.set_read_only(True)
    ReadOnlyGuard().before_request(_Context(method))  # type: ignore[arg-type]


@pytest.mark.parametrize("method", WRITE_METHODS)
def test_guard_allows_writes_when_enabled(method: str) -> None:
    runtime.set_read_only(False)
    ReadOnlyGuard().before_request(_Context(method))  # type: ignore[arg-type]


def test_client_seam_blocks_a_write_before_the_transport() -> None:
    transport = FakeTransport([])
    client = DossierClient(
        "https://dossier.invalid",
        read_only=True,
        transport=transport,
        resolver=lambda hostname: ("93.184.216.34",),
    )
    with pytest.raises(PermissionDeniedError) as caught:
        client.execute("shows_create", body={"name": "Pilot"})
    assert caught.value.code == "read_only_violation"
    assert transport.requests == []
