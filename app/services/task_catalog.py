"""Task-kind catalog port used by the job services.

The queue layer owns the live task registry; the service layer only needs the
spec table (handler callable plus routing metadata) to validate task params and
route jobs. Nothing here imports app.queue, so services never depend on the
worker handler graph.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True, slots=True)
class TaskSpecView:
    """The task fields the job services read (neutral copy of queue.TaskSpec)."""

    func: Callable[..., Awaitable[Any]]
    queue: str = "cpu"
    timeout_s: int = 3600
    max_tries: int = 3
    keep_result_s: int = 0


class TaskCatalog(Protocol):
    """Read-only access to the task-kind spec table (implemented by the queue)."""

    def get(self, kind: str) -> TaskSpecView:
        """The spec for kind; raises app.core.registry.UnknownRegistration."""

    def try_get(self, kind: str) -> TaskSpecView | None: ...


def default_task_catalog() -> TaskCatalog:
    """The process catalog, resolved lazily from the composition root.

    Importing this module (or app.services.jobs_validation) must not import
    app.queue; app.composition owns that wiring.
    """

    from app.composition import task_catalog

    return task_catalog()
