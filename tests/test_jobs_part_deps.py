"""DB-free ratchets for the JobService parts' explicit dependencies (OOP-07)."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from typing import Any, cast
from uuid import UUID

from app.config import Settings
from app.repositories.unit_of_work import UnitOfWork
from app.services.jobs import JobService
from app.services.jobs_chain import JobsChain
from app.services.jobs_reconcile import JobsReconcile
from app.services.jobs_routing import JobsRouting
from app.services.task_catalog import TaskCatalog

PARTS = (JobsChain, JobsReconcile, JobsRouting)
SOURCES = tuple(
    Path("app/services") / f"{name}.py" for name in ("jobs_chain", "jobs_reconcile", "jobs_routing")
)


def test_constructors_take_explicit_dependencies() -> None:
    for part in PARTS:
        params = inspect.signature(part.__init__).parameters
        assert "host" not in params, part.__name__
        assert "uow" in params, part.__name__


def test_no_host_attribute_remains() -> None:
    offenders: list[tuple[str, int]] = []
    for source in SOURCES:
        tree = ast.parse(source.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "self"
                and node.attr == "_host"
            ):
                offenders.append((str(source), node.lineno))
    assert offenders == []


def test_facade_passthroughs_are_removed() -> None:
    for name in (
        "_cancel_chain_children",
        "_ensure_chain_started",
        "_enqueue_stage_row",
        "_face_identity_available",
        "_missing_required_params",
        "_pump_chain_root",
        "_resolve_chain_stages",
        "_resume_failed_stage",
        "_resume_target",
        "_stage_row_for",
        "_stamp_enqueued",
    ):
        assert not hasattr(JobService, name), name


def test_parts_construct_without_a_host() -> None:
    async def create(*args: Any, **kwargs: Any) -> Any:
        return object()

    async def mark_running(job_id: UUID) -> bool:
        return True

    async def mark_failed(job_id: UUID, message: str) -> bool:
        return True

    routing = JobsRouting(
        cast(UnitOfWork, object()),
        catalog=cast(TaskCatalog, object()),
        settings=cast(Settings, object()),
    )
    chain = JobsChain(
        cast(UnitOfWork, object()),
        catalog=cast(TaskCatalog, object()),
        routing=routing,
        create=create,
        mark_running=mark_running,
    )
    reconcile = JobsReconcile(
        cast(UnitOfWork, object()),
        chain=chain,
        routing=routing,
        catalog=cast(TaskCatalog, object()),
        mark_failed=mark_failed,
    )
    assert isinstance(routing, JobsRouting)
    assert isinstance(chain, JobsChain)
    assert isinstance(reconcile, JobsReconcile)
