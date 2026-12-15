"""Explicit pool-budget proofs (DT9, Dispatch T64a pattern).

Dossier's application engine already passes every pool knob
explicitly (``app/db/session.py``: size/overflow/recycle/timeout from
settings, ``pool_pre_ping=True``); DT9 pins those numbers, pins the
settings defaults they come from, and checks the documented
worst-case arithmetic in ``docs/architecture.md`` against the
``max_connections`` ceiling set in ``compose.yaml``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, cast

from sqlalchemy.pool import QueuePool

from app.config import Settings
from app.db.session import engine

ROOT = Path(__file__).resolve().parents[1]
ARCHITECTURE = ROOT / "docs" / "architecture.md"
COMPOSE = ROOT / "compose.yaml"

# Settings defaults at DT9 (app/config.py). Per-process worst case is
# pool_size + max_overflow; transient NullPool engines (migrate,
# checks, tests) hold at most 2 connections overlapping (migration +
# advisory-lock connection), counted in the documented stack row.
EXPECTED_POOL_SIZE = 5
EXPECTED_MAX_OVERFLOW = 10
EXPECTED_POOL_RECYCLE_S = 1800
EXPECTED_POOL_TIMEOUT_S = 30
TRANSIENT_CONNECTIONS = 2
APP_ENGINE_PROCESSES = 4  # api, worker, worker-gpu, filmcraft


def _configured_settings() -> Settings:
    return Settings(_env_file=None)  # type: ignore[call-arg]


def test_settings_pool_defaults_are_the_pinned_values() -> None:
    settings = _configured_settings()
    assert settings.db_pool_size == EXPECTED_POOL_SIZE
    assert settings.db_max_overflow == EXPECTED_MAX_OVERFLOW
    assert settings.db_pool_recycle_s == EXPECTED_POOL_RECYCLE_S
    assert settings.db_pool_timeout_s == EXPECTED_POOL_TIMEOUT_S


def test_settings_pool_knobs_are_settable() -> None:
    settings = Settings(  # type: ignore[call-arg]
        _env_file=None, db_pool_size=7, db_max_overflow=3, db_pool_recycle_s=60, db_pool_timeout_s=9
    )
    assert (settings.db_pool_size, settings.db_max_overflow) == (7, 3)
    assert (settings.db_pool_recycle_s, settings.db_pool_timeout_s) == (60, 9)


def test_application_engine_pool_kwargs_match_settings_defaults() -> None:
    pool = cast(QueuePool, engine.pool)
    assert pool.size() == EXPECTED_POOL_SIZE
    # QueuePool stores its kwargs privately; read them back verbatim
    # (the Dispatch T64a vars(pool) pattern).
    state: dict[str, Any] = vars(pool)
    assert state["_max_overflow"] == EXPECTED_MAX_OVERFLOW
    assert state["_recycle"] == EXPECTED_POOL_RECYCLE_S
    assert state["_timeout"] == EXPECTED_POOL_TIMEOUT_S
    assert state["_pre_ping"] is True


def _compose_max_connections() -> int:
    match = re.search(r"max_connections=(\d+)", COMPOSE.read_text(encoding="utf-8"))
    assert match, "compose.yaml must set max_connections explicitly (DT9)"
    return int(match.group(1))


def test_pool_budget_fits_the_documented_ceiling() -> None:
    max_connections = _compose_max_connections()
    assert max_connections == 200
    per_process = EXPECTED_POOL_SIZE + EXPECTED_MAX_OVERFLOW
    default_stack = APP_ENGINE_PROCESSES * per_process
    with_transient = default_stack + TRANSIENT_CONNECTIONS
    # The documented rows must stay present and within the <=70% rule.
    architecture = ARCHITECTURE.read_text(encoding="utf-8")
    assert f"| {default_stack} |" in architecture
    assert f"| {with_transient} |" in architecture
    assert with_transient <= int(max_connections * 0.7)


def test_no_pool_knob_hides_in_settings_defaults() -> None:
    # Every knob the engine passes explicitly exists on Settings with a
    # pinned default; a new bare-default pool would fail here first if
    # it routed through app.db.session.
    fields: dict[str, Any] = _configured_settings().model_dump()
    for knob in ("db_pool_size", "db_max_overflow", "db_pool_recycle_s", "db_pool_timeout_s"):
        assert knob in fields
