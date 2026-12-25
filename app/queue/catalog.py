"""Composed catalog-backed task catalog: the queue side of the JobService port."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, cast

from app.core.plugin_registry import PluginSpec
from app.queue.registry import TaskSpec
from app.services.task_catalog import TaskCatalog, TaskSpecView


def _ensure_tasks() -> None:
    """Import the task modules for their registration side effects."""

    import app.queue.tasks  # noqa: F401  (populate TASK_REGISTRY)


def _view(spec: TaskSpec) -> TaskSpecView:
    return TaskSpecView(
        func=spec.func,
        queue=spec.queue,
        timeout_s=spec.timeout_s,
        max_tries=spec.max_tries,
        keep_result_s=spec.keep_result_s,
    )


def _plugin_view(spec: PluginSpec) -> TaskSpecView:
    """Project one task PluginSpec into the neutral TaskSpecView port."""

    return TaskSpecView(
        func=cast(Callable[..., Awaitable[Any]], spec.factory),
        queue=spec.resources.queue or "cpu",
        timeout_s=(spec.resources.timeout_s if spec.resources.timeout_s is not None else 3600),
        max_tries=spec.retry.max_tries,
        keep_result_s=(
            spec.resources.keep_result_s if spec.resources.keep_result_s is not None else 0
        ),
    )


class RegistryTaskCatalog:
    """Task catalog over the composed task PluginCatalog (one-way snapshot).

    The first build derives every registered task spec from TASK_REGISTRY.
    A task registered into the live registry after the build is absent from
    the snapshot; reads fall back to the live TaskSpec, mirroring the provider
    catalog's compatibility semantics.
    """

    def get(self, kind: str) -> TaskSpecView:
        _ensure_tasks()
        from app.composition import build_catalogs

        spec = build_catalogs()["tasks"].try_get(kind)
        if spec is not None and spec.factory is not None:
            return _plugin_view(spec)
        from app.queue.registry import TASK_REGISTRY

        return _view(TASK_REGISTRY.get(kind))

    def try_get(self, kind: str) -> TaskSpecView | None:
        _ensure_tasks()
        from app.composition import build_catalogs

        spec = build_catalogs()["tasks"].try_get(kind)
        if spec is not None and spec.factory is not None:
            return _plugin_view(spec)
        from app.queue.registry import TASK_REGISTRY

        live = TASK_REGISTRY.try_get(kind)
        return None if live is None else _view(live)


TASK_CATALOG: TaskCatalog = RegistryTaskCatalog()
