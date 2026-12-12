"""Registry behaviour and model/repository coverage."""

from __future__ import annotations

import pytest

from app.checks import validate_registries
from app.core.registry import (
    DuplicateRegistration,
    Registry,
    RegistryError,
    UnknownRegistration,
    register,
)
from app.db.base import Base
from app.models.registry import MODEL_REGISTRY
from app.repositories.registry import REPOSITORY_REGISTRY


def test_duplicate_registration_raises() -> None:
    registry: Registry[str, str] = Registry("test")
    registry.add("a", "first")
    with pytest.raises(DuplicateRegistration):
        registry.add("a", "second")


def test_register_decorator_returns_item() -> None:
    registry: Registry[str, str] = Registry("test")

    @register(registry, "key")
    def value() -> str:
        return "value"

    assert registry.get("key") is value


def test_unknown_key_raises() -> None:
    registry: Registry[str, str] = Registry("test")
    with pytest.raises(UnknownRegistration):
        registry.get("missing")


def test_freeze_blocks_late_registration() -> None:
    registry: Registry[str, str] = Registry("test")
    registry.freeze()
    with pytest.raises(RegistryError):
        registry.add("late", "value")
    assert registry.frozen


def test_thawed_restores_previous_state() -> None:
    registry: Registry[str, str] = Registry("test")
    registry.freeze()
    with registry.thawed():
        registry.add("temp", "value")
    assert registry.frozen
    with pytest.raises(RegistryError):
        registry.add("other", "value")


def test_every_mapper_is_registered_and_vice_versa() -> None:
    mapper_classes = {mapper.class_ for mapper in Base.registry.mappers}
    assert mapper_classes == set(model for _, model in MODEL_REGISTRY.items())
    for name, model in MODEL_REGISTRY.items():
        assert model.__tablename__ == name


def test_every_model_has_a_repository() -> None:
    for _, model in MODEL_REGISTRY.items():
        assert model in REPOSITORY_REGISTRY
        assert REPOSITORY_REGISTRY.get(model).model is model


def test_registry_validation_is_clean() -> None:
    assert validate_registries() == []


def test_model_directory_is_scanned() -> None:
    # Public seam only: registry validation fails if a model module under
    # app.models was not scanned/registered.
    assert validate_registries() == []
    assert MODEL_REGISTRY
    assert all(
        model.__module__.startswith("app.models.")
        for _name, model in MODEL_REGISTRY.items()
    )
