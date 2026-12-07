"""Task registry for arq workers.

Tasks register themselves with :func:`register_task`; ``WorkerSettings`` derives
its arq ``functions`` list from this registry instead of a second hand-written
list. The registry is intentionally empty until M3 adds the first task.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from app.core.registry import Registry


@dataclass(frozen=True, slots=True)
class TaskSpec:
    func: Callable[..., Awaitable[Any]]
    queue: str = "cpu"
    timeout_s: int = 3600
    max_tries: int = 3
    keep_result_s: int = 0


TASK_REGISTRY: Registry[str, TaskSpec] = Registry("tasks")


def register_task(
    kind: str,
    *,
    queue: str = "cpu",
    timeout_s: int = 3600,
    max_tries: int = 3,
    keep_result_s: int = 0,
) -> Callable[[Callable[..., Awaitable[Any]]], Callable[..., Awaitable[Any]]]:
    """Register an async task under ``kind`` (the arq function name)."""

    def decorator(
        func: Callable[..., Awaitable[Any]],
    ) -> Callable[..., Awaitable[Any]]:
        TASK_REGISTRY.add(
            kind,
            TaskSpec(
                func=func,
                queue=queue,
                timeout_s=timeout_s,
                max_tries=max_tries,
                keep_result_s=keep_result_s,
            ),
        )
        return func

    return decorator


__all__ = ["TASK_REGISTRY", "TaskSpec", "register_task"]
