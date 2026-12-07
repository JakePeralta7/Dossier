"""Generic, duplicate-safe registry shared by models, repositories, tasks and backends."""

from __future__ import annotations

from collections.abc import Callable, Hashable, ItemsView, Iterator
from contextlib import contextmanager
from typing import Generic, TypeVar

K = TypeVar("K", bound=Hashable)
T = TypeVar("T")


class RegistryError(RuntimeError):
    """Base class for registry failures."""


class DuplicateRegistration(RegistryError):
    """A key was registered twice at import time."""


class UnknownRegistration(RegistryError):
    """A key was requested but never registered."""


class Registry(Generic[K, T]):
    """A small import-time registry.

    Registration is append-only and fails on duplicates. Production freezes the
    registry after startup; tests use :meth:`thawed` to substitute an item and
    restore the previous frozen state on exit.
    """

    def __init__(self, name: str) -> None:
        self._name = name
        self._items: dict[K, T] = {}
        self._frozen = False

    @property
    def name(self) -> str:
        return self._name

    @property
    def frozen(self) -> bool:
        return self._frozen

    def add(self, key: K, item: T) -> T:
        if self._frozen:
            raise RegistryError(f"{self._name}: frozen; cannot add {key!r}")
        if key in self._items:
            raise DuplicateRegistration(f"{self._name}: duplicate key {key!r}")
        self._items[key] = item
        return item

    def get(self, key: K) -> T:
        try:
            return self._items[key]
        except KeyError:
            raise UnknownRegistration(f"{self._name}: unknown key {key!r}") from None

    def try_get(self, key: K) -> T | None:
        return self._items.get(key)

    def freeze(self) -> None:
        self._frozen = True

    @contextmanager
    def thawed(self) -> Iterator[Registry[K, T]]:
        previous = self._frozen
        self._frozen = False
        try:
            yield self
        finally:
            self._frozen = previous

    def items(self) -> ItemsView[K, T]:
        return self._items.items()

    def __contains__(self, key: object) -> bool:
        return key in self._items

    def __len__(self) -> int:
        return len(self._items)


def register(registry: Registry[K, T], key: K) -> Callable[[T], T]:
    """Decorator that adds ``item`` under ``key`` and returns it unchanged."""

    def decorator(item: T) -> T:
        registry.add(key, item)
        return item

    return decorator
