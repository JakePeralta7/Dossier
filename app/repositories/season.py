"""Season queries."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from app.models.season import Season
from app.repositories.base import BaseRepository
from app.repositories.registry import register_repository


@register_repository(Season)
class SeasonRepository(BaseRepository[Season]):
    model = Season

    def _order_by(self) -> Sequence[Any]:
        return (Season.created_at, Season.id)
