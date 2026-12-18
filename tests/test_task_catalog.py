"""Task-catalog port tests: injection, the queue adapter and import ratchets.

DB-free: no Postgres, no queue client. The ratchets pin the layering contract
this slice establishes - app.services never imports the worker task graph.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from app.core.registry import UnknownRegistration
from app.services.jobs import JobService

if TYPE_CHECKING:
    from app.services.task_catalog import TaskSpecView


@pytest.fixture(scope="session", autouse=True)
def migrated_database() -> None:
    """These checks are pure/unit; skip conftest's Postgres migration."""


async def _noop() -> None:
    return None


def _spec(func: Callable[..., Awaitable[Any]] = _noop, **overrides: Any) -> TaskSpecView:
    from app.services.task_catalog import TaskSpecView

    return TaskSpecView(func=func, **overrides)


class FakeCatalog:
    """Minimal TaskCatalog over an in-memory table."""

    def __init__(self, specs: dict[str, TaskSpecView]) -> None:
        self._specs = specs

    def get(self, kind: str) -> TaskSpecView:
        try:
            return self._specs[kind]
        except KeyError:
            raise UnknownRegistration(f"fake tasks: unknown key {kind!r}") from None

    def try_get(self, kind: str) -> TaskSpecView | None:
        return self._specs.get(kind)


def test_job_service_reads_the_injected_catalog() -> None:
    spec = _spec(queue="gpu:0")
    fake = FakeCatalog({"detect_faces": spec})
    service = JobService(None, task_catalog=fake)  # type: ignore[arg-type]

    assert service.task_spec("detect_faces") is spec
    assert service.try_task_spec("detect_faces") is spec
    assert service.try_task_spec("no_such_kind") is None
    with pytest.raises(UnknownRegistration):
        service.task_spec("no_such_kind")


def test_registry_catalog_mirrors_the_live_registry() -> None:
    import app.queue.tasks  # noqa: F401  (populate TASK_REGISTRY)
    from app.queue.catalog import TASK_CATALOG
    from app.queue.registry import TASK_REGISTRY

    live = TASK_REGISTRY.get("detect_faces")
    view = TASK_CATALOG.get("detect_faces")
    assert view.func is live.func
    assert view.queue == live.queue
    assert view.timeout_s == live.timeout_s
    assert view.max_tries == live.max_tries
    assert view.keep_result_s == live.keep_result_s

    assert TASK_CATALOG.try_get("no_such_kind") is None
    with pytest.raises(UnknownRegistration):
        TASK_CATALOG.get("no_such_kind")


def test_default_catalog_is_the_queue_catalog() -> None:
    from app.queue.catalog import TASK_CATALOG
    from app.services.task_catalog import default_task_catalog

    assert default_task_catalog() is TASK_CATALOG


def test_importing_job_services_loads_no_queue_module() -> None:
    """Runtime ratchet: a fresh process importing the job services stays off app.queue."""

    repo_root = Path(__file__).resolve().parents[1]
    snippet = (
        "import sys, app.services.jobs; "
        "bad = sorted(m for m in sys.modules "
        "if m == 'app.queue' or m.startswith('app.queue.')); "
        "print(bad); raise SystemExit(bool(bad))"
    )
    result = subprocess.run(
        [sys.executable, "-c", snippet],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_services_never_import_the_task_graph() -> None:
    """AST ratchet: app.services modules never import the worker task graph."""

    services = Path(__file__).resolve().parents[1] / "app" / "services"
    violations: list[str] = []
    for path in sorted(services.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "app.queue.tasks" or alias.name.startswith("app.queue.tasks."):
                        violations.append(f"{path.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if module == "app.queue.registry" or module.startswith("app.queue.registry."):
                    violations.append(f"{path.name}: from {module} import ...")
                elif module == "app.queue" and any(alias.name == "tasks" for alias in node.names):
                    violations.append(f"{path.name}: from app.queue import tasks")
    assert violations == []
