"""EAB-7: one engine-kwargs owner for every Dossier SQLAlchemy entry point."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.pool import NullPool

from app.config import Settings
from app.db.engine import (
    POOL_FIELDS,
    create_sync_engine,
    engine_kwargs,
    pool_kwargs,
)

ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / "app" / "db" / "engine.py"


def _settings(**overrides: Any) -> Settings:
    return Settings(_env_file=None, **overrides)


def test_pool_kwargs_mirror_settings_fields() -> None:
    settings = _settings(
        db_pool_size=7,
        db_max_overflow=3,
        db_pool_recycle_s=60,
        db_pool_timeout_s=9,
    )
    kwargs = pool_kwargs(settings)
    assert kwargs == {
        "pool_size": 7,
        "max_overflow": 3,
        "pool_recycle": 60,
        "pool_timeout": 9,
    }
    assert set(POOL_FIELDS) == {
        "db_pool_size",
        "db_max_overflow",
        "db_pool_recycle_s",
        "db_pool_timeout_s",
    }
    assert set(kwargs) == {"pool_size", "max_overflow", "pool_recycle", "pool_timeout"}


def test_engine_kwargs_pins_pre_ping_and_explicit_pool() -> None:
    settings = _settings()
    kwargs = engine_kwargs(settings)
    assert kwargs["pool_pre_ping"] is True
    assert kwargs["pool_size"] == settings.db_pool_size
    assert kwargs["max_overflow"] == settings.db_max_overflow
    assert kwargs["pool_recycle"] == settings.db_pool_recycle_s
    assert kwargs["pool_timeout"] == settings.db_pool_timeout_s
    assert "poolclass" not in kwargs


def test_nullpool_engines_skip_pool_sizing() -> None:
    assert engine_kwargs(None, poolclass=NullPool) == {
        "echo": False,
        "pool_pre_ping": True,
        "poolclass": NullPool,
    }
    with pytest.raises(TypeError):
        engine_kwargs(None)


def test_transient_engine_is_nullpool() -> None:
    engine = create_sync_engine("sqlite://", None, poolclass=NullPool)
    try:
        assert isinstance(engine.pool, NullPool)
    finally:
        engine.dispose()


def test_only_the_helper_constructs_engines() -> None:
    offenders: list[str] = []
    for directory in (ROOT / "app", ROOT / "migrations"):
        for path in directory.rglob("*.py"):
            if path == HELPER:
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                if isinstance(func, ast.Name):
                    name = func.id
                elif isinstance(func, ast.Attribute):
                    name = func.attr
                else:
                    continue
                if name in {"create_engine", "create_async_engine"}:
                    offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert offenders == []
