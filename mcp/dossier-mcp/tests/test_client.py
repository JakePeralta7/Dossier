"""Client facade: operation table restriction, read-only gate and error mapping."""

from __future__ import annotations

from uuid import uuid4

import pytest
from dossier_client.testing import FakeTransport, make_problem, make_response
from pydantic import SecretStr

from dossier_mcp import runtime
from dossier_mcp.client import DossierMcpClient
from dossier_mcp.settings import Settings

URL = "https://dossier.invalid"
TOKEN = "dos_fixture_token_not_a_real_secret"


def _settings(*, read_only: bool = True) -> Settings:
    return Settings(
        url=URL,
        api_token=SecretStr(TOKEN),
        timeout=30.0,
        read_only=read_only,
        max_rows=100,
    )


def test_token_is_kept_secret() -> None:
    facade = DossierMcpClient(_settings(), transport=FakeTransport([]))
    assert facade.secrets == (TOKEN,)
    assert TOKEN not in repr(facade)


def test_read_only_blocks_a_write_before_the_transport() -> None:
    transport = FakeTransport([])
    facade = DossierMcpClient(_settings(), transport=transport)
    with pytest.raises(runtime.DossierMcpError) as caught:
        facade.execute("shows_create", body={"name": "Pilot"})
    assert caught.value.code == "READ_ONLY"
    assert transport.requests == []


def test_unexposed_operation_is_rejected() -> None:
    facade = DossierMcpClient(_settings(), transport=FakeTransport([]))
    with pytest.raises(runtime.DossierMcpError) as caught:
        facade.execute("settings_update")
    assert caught.value.code == "CONFIG_ERROR"
    assert "not exposed" in caught.value.message


def test_forbidden_status_is_mapped_with_the_envelope() -> None:
    transport = FakeTransport(
        [
            make_problem(
                403,
                code="insufficient_scope",
                detail="write scope required",
                request_id="req-42",
                errors=[{"field": "token", "code": "scope", "detail": "needs write"}],
            )
        ]
    )
    facade = DossierMcpClient(_settings(), transport=transport)
    with pytest.raises(runtime.DossierMcpError) as caught:
        facade.execute("shows_get", path_params={"show_id": str(uuid4())})
    assert caught.value.code == "FORBIDDEN"
    assert "insufficient_scope" in caught.value.message
    assert "req-42" in caught.value.message
    assert "token" in caught.value.message


def test_transport_failure_is_redacted() -> None:
    runtime.set_read_only(False)
    transport = FakeTransport([RuntimeError(f"connect failed using {TOKEN}")])
    facade = DossierMcpClient(_settings(read_only=False), transport=transport)
    with pytest.raises(runtime.DossierMcpError) as caught:
        facade.execute("jobs_cancel", path_params={"job_id": str(uuid4())})
    assert caught.value.code == "UPSTREAM_ERROR"
    assert TOKEN not in caught.value.message


def test_no_content_write_succeeds() -> None:
    runtime.set_read_only(False)
    transport = FakeTransport([make_response(204)])
    facade = DossierMcpClient(_settings(read_only=False), transport=transport)
    result = facade.execute(
        "seasons_delete",
        path_params={"show_id": str(uuid4()), "season_id": str(uuid4())},
    )
    assert result.status == 204
    assert result.data is None
    assert len(transport.requests) == 1
