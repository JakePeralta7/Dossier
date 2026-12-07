"""Model registry.

Every mapped class registers itself under a stable name at import time.
``app/checks.py`` compares this registry to ``Base.registry.mappers`` and fails
startup if a model was forgotten.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar, cast

from app.core.registry import Registry, register
from app.db.base import Base

ModelT = TypeVar("ModelT", bound=Base)

MODEL_REGISTRY: Registry[str, type[Base]] = Registry("models")


def register_model(name: str) -> Callable[[type[ModelT]], type[ModelT]]:
    """Register an ORM class under ``name`` (the table name by convention)."""

    return cast(
        Callable[[type[ModelT]], type[ModelT]],
        register(MODEL_REGISTRY, name),
    )


__all__ = ["MODEL_REGISTRY", "register_model"]
