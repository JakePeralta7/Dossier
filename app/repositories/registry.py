"""Repository registry: one repository class per ORM class.

``UnitOfWork.repository(Model)`` resolves through this registry, so a model
without a repository fails ``app/checks.py`` before it can silently fall back to
generic CRUD.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar, cast

from app.core.registry import Registry, register
from app.db.base import Base
from app.repositories.base import BaseRepository

RepoType = TypeVar("RepoType", bound=BaseRepository[Any])

REPOSITORY_REGISTRY: Registry[type[Base], type[BaseRepository[Any]]] = Registry(
    "repositories"
)


def register_repository(
    model_cls: type[Base],
) -> Callable[[type[RepoType]], type[RepoType]]:
    """Register a repository class under the ORM class it serves."""

    return cast(
        Callable[[type[RepoType]], type[RepoType]],
        register(REPOSITORY_REGISTRY, model_cls),
    )


__all__ = ["REPOSITORY_REGISTRY", "register_repository"]
