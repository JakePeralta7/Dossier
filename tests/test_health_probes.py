"""Readiness probe service: bounded evaluation and the API compatibility seams.

DB-free: fakes only, no fixtures, no Postgres, no Valkey. This file also pins
the two module-level seams that the claimed ``tests/test_request_id.py``
patches, so the service extraction cannot silently break it.
"""

from __future__ import annotations

import asyncio
import inspect
import time
from typing import Any, cast

import pytest

import app.services.health as probes_module
from app.api import health as health_module
from app.services.health import READY_TIMEOUT_SECONDS, HealthProbes, database_probe

DependencyState = probes_module.DependencyState


async def _ok() -> DependencyState:
    return "ok"


async def _down() -> DependencyState:
    return "unavailable"


def test_ready_timeout_default_is_two_seconds() -> None:
    assert READY_TIMEOUT_SECONDS == 2.0


def test_api_compatibility_seams_exist() -> None:
    # tests/test_request_id.py (claimed by another branch) patches these
    # module attributes; they must stay importable from app.api.health.
    assert health_module.DependencyState == DependencyState
    assert callable(health_module._check_database)
    assert callable(health_module._check_valkey)


async def test_both_legs_ok() -> None:
    probes = HealthProbes(database=_ok, valkey=_ok)

    assert await probes.check_dependencies() == ("ok", "ok")


@pytest.mark.parametrize("failing_leg", ["database", "valkey"])
async def test_one_leg_raises_is_unavailable_and_the_other_survives(
    failing_leg: str,
) -> None:
    async def boom() -> DependencyState:
        raise RuntimeError("leg exploded")

    probes = HealthProbes(
        database=boom if failing_leg == "database" else _ok,
        valkey=boom if failing_leg == "valkey" else _ok,
    )

    expected = {"database": "ok", "valkey": "ok"}
    expected[failing_leg] = "unavailable"

    assert await probes.check_dependencies() == (
        expected["database"],
        expected["valkey"],
    )


async def test_slow_database_leg_is_bounded_and_finished_valkey_survives() -> None:
    cancelled = asyncio.Event()

    async def slow_database() -> DependencyState:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return "ok"  # pragma: no cover - the event is never set

    probes = HealthProbes(database=slow_database, valkey=_ok, timeout_s=0.05)

    started = time.monotonic()
    result = await probes.check_dependencies()
    elapsed = time.monotonic() - started

    assert result == ("unavailable", "ok")
    assert cancelled.is_set()
    assert elapsed < 1.0


async def test_both_slow_legs_degrade_to_unavailable() -> None:
    async def hanging() -> DependencyState:
        await asyncio.Event().wait()
        return "ok"  # pragma: no cover - the event is never set

    probes = HealthProbes(database=hanging, valkey=hanging, timeout_s=0.05)

    assert await probes.check_dependencies() == ("unavailable", "unavailable")


async def test_outer_cancellation_propagates_to_both_legs() -> None:
    started = 0
    cancelled = 0
    both_started = asyncio.Event()

    async def hanging() -> DependencyState:
        nonlocal started, cancelled
        started += 1
        if started == 2:
            both_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled += 1
            raise
        return "ok"  # pragma: no cover - the event is never set

    probes = HealthProbes(database=hanging, valkey=hanging)
    task = asyncio.create_task(probes.check_dependencies())
    await asyncio.wait_for(both_started.wait(), timeout=1.0)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert cancelled == 2


class _FakeConnection:
    def __init__(self, *, error: Exception | None = None) -> None:
        self._error = error

    async def __aenter__(self) -> _FakeConnection:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        return None

    async def execute(self, _statement: object) -> None:
        if self._error is not None:
            raise self._error


class _FakeEngine:
    def __init__(self, *, error: Exception | None = None) -> None:
        self._error = error

    def connect(self) -> _FakeConnection:
        return _FakeConnection(error=self._error)


async def test_database_probe_select_one_succeeds() -> None:
    engine = cast(Any, _FakeEngine())

    assert await database_probe(engine) == "ok"


async def test_database_probe_failure_is_unavailable_and_never_propagates() -> None:
    engine = cast(Any, _FakeEngine(error=RuntimeError("postgres down")))

    assert await database_probe(engine) == "unavailable"


def test_api_owns_only_rendering_and_the_service_owns_the_state_machine() -> None:
    api_source = inspect.getsource(health_module)
    assert "get_health_probes" in api_source
    for gone in (
        "asyncio.wait_for",
        "def _safe_leg",
        "def _task_result",
        "_READY_TIMEOUT_SECONDS",
    ):
        assert gone not in api_source
    assert "asyncio.wait_for" in inspect.getsource(probes_module)
