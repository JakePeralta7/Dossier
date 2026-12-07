"""Service base and a transport-neutral page result."""

from __future__ import annotations

from dataclasses import dataclass

from app.repositories.unit_of_work import UnitOfWork


@dataclass(slots=True)
class PageResult[T]:
    """A list plus its unpaginated total, converted to ``Page`` by routers."""

    items: list[T]
    total: int


class BaseService:
    def __init__(self, uow: UnitOfWork) -> None:
        self._uow = uow
