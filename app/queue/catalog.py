"""Registry-backed task catalog: the queue side of the JobService port."""

from __future__ import annotations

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


class RegistryTaskCatalog:
    """Task catalog over the process-wide TASK_REGISTRY (read live, never cached)."""

    def get(self, kind: str) -> TaskSpecView:
        from app.queue.registry import TASK_REGISTRY

        _ensure_tasks()
        return _view(TASK_REGISTRY.get(kind))

    def try_get(self, kind: str) -> TaskSpecView | None:
        from app.queue.registry import TASK_REGISTRY

        _ensure_tasks()
        spec = TASK_REGISTRY.try_get(kind)
        return None if spec is None else _view(spec)


TASK_CATALOG: TaskCatalog = RegistryTaskCatalog()
