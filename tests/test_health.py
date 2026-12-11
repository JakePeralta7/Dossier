"""Readiness probing: both dependencies ok, and one down."""

from __future__ import annotations

from collections.abc import AsyncIterator
from types import SimpleNamespace

import pytest
from httpx import ASGITransport, AsyncClient

from app.api import health as health_module
from app.main import app


@pytest.fixture
async def client() -> AsyncIterator[AsyncClient]:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


@pytest.fixture(autouse=True)
def _s3_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    # /readyz reaches the dependency checks only once setup is complete and
    # S3 is configured; the suite singleton has the marker but no S3 fields.
    monkeypatch.setattr(
        health_module,
        "resolve_s3_config",
        lambda _settings: SimpleNamespace(configured=True),
    )


async def _ok() -> health_module.DependencyState:
    return "ok"


async def _down() -> health_module.DependencyState:
    return "unavailable"


async def test_health_is_liveness_only(client: AsyncClient, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    async def fail() -> health_module.DependencyState:
        raise AssertionError("/health must not probe dependencies")

    monkeypatch.setattr(health_module, "_check_database", fail)
    monkeypatch.setattr(health_module, "_check_valkey", fail)

    response = await client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


async def test_readyz_ok(client: AsyncClient, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(health_module, "_check_database", _ok)
    monkeypatch.setattr(health_module, "_check_valkey", _ok)

    response = await client.get("/readyz")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "checks": {"database": "ok", "valkey": "ok"},
    }


async def test_readyz_reports_valkey_down(client: AsyncClient, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(health_module, "_check_database", _ok)
    monkeypatch.setattr(health_module, "_check_valkey", _down)

    response = await client.get("/readyz")

    assert response.status_code == 503
    assert response.json() == {
        "status": "degraded",
        "checks": {"database": "ok", "valkey": "unavailable"},
    }


async def test_readyz_reports_database_down(client: AsyncClient, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(health_module, "_check_database", _down)
    monkeypatch.setattr(health_module, "_check_valkey", _ok)

    response = await client.get("/readyz")

    assert response.status_code == 503
    assert response.json() == {
        "status": "degraded",
        "checks": {"database": "unavailable", "valkey": "ok"},
    }


async def test_readyz_openapi_documents_503() -> None:
    responses = app.openapi()["paths"]["/readyz"]["get"]["responses"]
    assert "200" in responses
    assert "503" in responses
