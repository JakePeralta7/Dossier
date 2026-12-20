"""Training-run tools: list, get and create."""

from __future__ import annotations

from typing import Any

from dossier_client.models import TrainingRunCreate

from dossier_mcp import runtime
from dossier_mcp.helpers._shared import one, paged, write
from dossier_mcp.results import ListResult
from dossier_mcp.schema import Limit, Offset, RunId

__all__ = [
    "register_writes",
    "training_create_run",
    "training_get_run",
    "training_list_runs",
]


@runtime.dossier_errors
def training_list_runs(
    kind: str | None = None, limit: Limit = 50, offset: Offset = 0
) -> ListResult:
    """List training runs, optionally filtered by kind."""
    return paged(
        runtime.get_client(),
        "training_list_runs",
        query={"kind": kind},
        limit=limit,
        offset=offset,
    )


@runtime.dossier_errors
def training_get_run(run_id: RunId) -> dict[str, Any]:
    """Get one training run."""
    return one(
        runtime.get_client(),
        "training_get_run",
        path_params={"run_id": str(run_id)},
    )


@runtime.dossier_errors
def training_create_run(body: TrainingRunCreate) -> dict[str, Any]:
    """Create a training run."""
    return write(runtime.get_client(), "training_create_run", body=body)


def register_writes() -> None:
    """Register this domain's write tools (called only when writes are enabled)."""
    runtime.register_tool(training_create_run, "training_create_run")


runtime.register_tool(training_list_runs, "training_list_runs")
runtime.register_tool(training_get_run, "training_get_run")
