"""DB-free ratchets for MatchEnroll's explicit dependencies (OOP-07 slice 2)."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from typing import Any, cast
from uuid import UUID

from app.repositories.unit_of_work import UnitOfWork
from app.services.match_enroll import MatchEnroll
from app.services.match_reads import MatchReads

SOURCE = Path("app/services/match_enroll.py")


def test_constructor_takes_explicit_dependencies() -> None:
    params = inspect.signature(MatchEnroll.__init__).parameters
    assert "host" not in params
    assert {"uow", "reads", "require_known_cluster", "voiceprint_entries"} <= set(params)


def test_no_host_attribute_remains() -> None:
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    hosts = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
        and node.attr == "_host"
    ]
    assert hosts == []


def test_constructs_with_fake_collaborators() -> None:
    class FakeReads:
        async def require_episode(self, episode_id: UUID) -> object:
            return object()

    async def require_known_cluster(episode_id: UUID, cluster: str) -> None:
        return None

    async def voiceprint_entries(episode_id: UUID) -> list[dict[str, Any]]:
        return []

    part = MatchEnroll(
        cast(UnitOfWork, object()),
        reads=cast(MatchReads, FakeReads()),
        require_known_cluster=require_known_cluster,
        voiceprint_entries=voiceprint_entries,
    )
    assert isinstance(part, MatchEnroll)
