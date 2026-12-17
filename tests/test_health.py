"""Readiness probing: both dependencies ok, and one down."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest
from httpx import AsyncClient
from sqlalchemy import text

from app.api import health as health_module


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


async def _must_not_probe() -> health_module.DependencyState:
    raise AssertionError("/readyz must not probe dependencies on this path")


async def test_health_is_liveness_only(client: AsyncClient, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    async def fail() -> health_module.DependencyState:
        raise AssertionError("/health must not probe dependencies")

    monkeypatch.setattr(health_module, "_check_database", fail)
    monkeypatch.setattr(health_module, "_check_valkey", fail)

    response = await client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    # /health is byte-untouched by DT2: no Cache-Control is added to it.
    assert "cache-control" not in response.headers


async def test_health_is_200_when_settings_store_and_uow_fail(
    client: AsyncClient,
) -> None:
    """Liveness must not depend on the PostgreSQL settings store.

    The outermost host middleware refreshes the persisted snapshot for every
    other path; a failing UoW override reproduces a store outage and /health
    must still answer 200 without ever opening the UoW.
    """

    from app.api.deps import get_uow
    from app.main import app

    calls: list[str] = []

    async def failing_uow():  # type: ignore[no-untyped-def]
        calls.append("called")
        raise RuntimeError("settings store is down")
        yield  # pragma: no cover - unreachable, keeps this an async generator

    original = app.dependency_overrides.get(get_uow)
    app.dependency_overrides[get_uow] = failing_uow
    try:
        response = await client.get("/health")
    finally:
        if original is not None:
            app.dependency_overrides[get_uow] = original
        else:
            app.dependency_overrides.pop(get_uow, None)

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert calls == []


async def test_readyz_store_outage_is_a_failed_dependency_leg(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A settings-store read failure is a dependency outage, not "setup incomplete"."""

    class FailingStore:
        def __init__(self, _uow: object) -> None:
            pass

        async def refresh_live(self, *_args: object, **_kwargs: object) -> None:
            raise RuntimeError("settings store is down")

    # The host middleware's own refresh still succeeds through the test UoW;
    # only the readiness route's store read fails.
    monkeypatch.setattr(health_module, "SettingsStoreService", FailingStore)

    response = await client.get("/readyz")

    assert response.status_code == 503
    assert response.headers["cache-control"] == "no-store"
    body = response.json()
    assert body == {
        "status": "degraded",
        "checks": {"database": "unavailable", "valkey": "not_configured"},
    }
    # The pre-setup body claimed setup was merely incomplete; it must not
    # appear for a store outage.
    assert "setup_complete" not in body


async def test_readyz_ok(client: AsyncClient, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(health_module, "_check_database", _ok)
    monkeypatch.setattr(health_module, "_check_valkey", _ok)

    response = await client.get("/readyz")

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    body = response.json()
    # Happy-path shape is unchanged: exactly the canonical keys, nothing added.
    assert body == {
        "status": "ok",
        "checks": {"database": "ok", "valkey": "ok"},
    }
    assert list(body["checks"]) == ["database", "valkey"]


@pytest.mark.parametrize(
    ("database", "valkey"),
    [
        ("ok", "unavailable"),
        ("unavailable", "ok"),
    ],
)
async def test_readyz_reports_a_down_dependency(
    client: AsyncClient,
    monkeypatch,
    database: str,
    valkey: str,  # type: ignore[no-untyped-def]
) -> None:
    monkeypatch.setattr(health_module, "_check_database", _ok if database == "ok" else _down)
    monkeypatch.setattr(health_module, "_check_valkey", _ok if valkey == "ok" else _down)

    response = await client.get("/readyz")

    assert response.status_code == 503
    assert response.headers["cache-control"] == "no-store"
    assert response.json() == {
        "status": "degraded",
        "checks": {"database": database, "valkey": valkey},
    }


async def test_readyz_slow_database_leg_is_bounded(
    client: AsyncClient,
    monkeypatch,  # type: ignore[no-untyped-def]
) -> None:
    # The production bound is 2s; shrink it module-side so the test runs in
    # milliseconds with a leg that only ever finishes via cancellation.
    assert health_module._READY_TIMEOUT_SECONDS == 2.0
    monkeypatch.setattr(health_module, "_READY_TIMEOUT_SECONDS", 0.05)
    cancelled = asyncio.Event()

    async def slow_database() -> health_module.DependencyState:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return "ok"  # pragma: no cover - the event is never set

    monkeypatch.setattr(health_module, "_check_database", slow_database)
    monkeypatch.setattr(health_module, "_check_valkey", _ok)

    started = time.monotonic()
    response = await client.get("/readyz")
    elapsed = time.monotonic() - started

    assert elapsed < 1.0
    assert cancelled.is_set()
    assert response.status_code == 503
    assert response.headers["cache-control"] == "no-store"
    # The slow leg degrades to unavailable; the leg that finished keeps its
    # result instead of being discarded with the whole gather.
    assert response.json() == {
        "status": "degraded",
        "checks": {"database": "unavailable", "valkey": "ok"},
    }


@pytest.mark.parametrize("failing_leg", ["database", "valkey"])
async def test_readyz_leg_exception_is_unavailable_not_500(
    client: AsyncClient,
    monkeypatch,
    failing_leg: str,  # type: ignore[no-untyped-def]
) -> None:
    async def boom() -> health_module.DependencyState:
        raise RuntimeError("leg exploded")

    monkeypatch.setattr(
        health_module,
        "_check_database",
        boom if failing_leg == "database" else _ok,
    )
    monkeypatch.setattr(health_module, "_check_valkey", boom if failing_leg == "valkey" else _ok)

    response = await client.get("/readyz")

    assert response.status_code == 503
    assert response.headers["cache-control"] == "no-store"
    expected = {"database": "ok", "valkey": "ok"}
    expected[failing_leg] = "unavailable"
    assert response.json() == {"status": "degraded", "checks": expected}


async def test_readyz_pre_setup_canonical_with_legacy_superset(
    client: AsyncClient,
    uow,  # type: ignore[no-untyped-def]
    monkeypatch,
) -> None:
    # Clear the completion marker in the test transaction: setup is incomplete.
    # The legs must not be probed on this path.
    await uow.session.execute(
        text("UPDATE settings_state SET setup_completed_at = NULL WHERE id = 1")
    )
    await uow.session.flush()
    monkeypatch.setattr(health_module, "_check_database", _must_not_probe)
    monkeypatch.setattr(health_module, "_check_valkey", _must_not_probe)

    response = await client.get("/readyz")

    assert response.status_code == 503
    assert response.headers["cache-control"] == "no-store"
    body = response.json()
    assert body == {
        "status": "degraded",
        "checks": {"setup": "not_configured"},
        "setup_complete": False,
    }
    # Frozen legacy superset: the pre-DT2 field survives alongside canonical.
    assert body["setup_complete"] is False


async def test_readyz_s3_not_configured_canonical_with_legacy_superset(
    client: AsyncClient,
    monkeypatch,  # type: ignore[no-untyped-def]
) -> None:
    monkeypatch.setattr(
        health_module,
        "resolve_s3_config",
        lambda _settings: SimpleNamespace(configured=False),
    )
    monkeypatch.setattr(health_module, "_check_database", _must_not_probe)
    monkeypatch.setattr(health_module, "_check_valkey", _must_not_probe)

    response = await client.get("/readyz")

    assert response.status_code == 503
    assert response.headers["cache-control"] == "no-store"
    body = response.json()
    assert body == {
        "status": "degraded",
        "checks": {"setup": "ok", "s3": "not_configured"},
        "setup_complete": True,
        "s3_configured": False,
        "reason": "s3_not_configured",
    }
    # Frozen legacy superset members survive alongside the canonical shape.
    assert body["setup_complete"] is True
    assert body["s3_configured"] is False
    assert body["reason"] == "s3_not_configured"


async def test_readyz_cancellation_propagates_to_legs(
    client: AsyncClient,
    monkeypatch,  # type: ignore[no-untyped-def]
) -> None:
    started_leg_count = 0
    cancelled_leg_count = 0
    both_started = asyncio.Event()

    async def hanging_leg() -> health_module.DependencyState:
        nonlocal started_leg_count, cancelled_leg_count
        started_leg_count += 1
        if started_leg_count == 2:
            both_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled_leg_count += 1
            raise
        return "ok"  # pragma: no cover - the event is never set

    monkeypatch.setattr(health_module, "_check_database", hanging_leg)
    monkeypatch.setattr(health_module, "_check_valkey", hanging_leg)

    request_task = asyncio.create_task(client.get("/readyz"))
    await asyncio.wait_for(both_started.wait(), timeout=1.0)
    request_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request_task

    # Both legs observed the cancellation; neither swallowed it nor hung.
    assert cancelled_leg_count == 2
