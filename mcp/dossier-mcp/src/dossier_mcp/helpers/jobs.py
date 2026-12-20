"""Job tools: enqueue, list, get and cancel."""

from __future__ import annotations

from typing import Any

from dossier_client.models import JobCreate

from dossier_mcp import runtime
from dossier_mcp.helpers._shared import one, paged, write
from dossier_mcp.results import ListResult
from dossier_mcp.schema import EpisodeId, JobId, Limit, Offset

__all__ = ["jobs_cancel", "jobs_enqueue", "jobs_get", "jobs_list", "register_writes"]


@runtime.dossier_errors
def jobs_list(
    status: str | None = None,
    kind: str | None = None,
    episode_id: EpisodeId | None = None,
    limit: Limit = 50,
    offset: Offset = 0,
) -> ListResult:
    """List background jobs, optionally filtered by status, kind or episode."""
    return paged(
        runtime.get_client(),
        "jobs_list",
        query={
            "status": status,
            "kind": kind,
            "episode_id": str(episode_id) if episode_id is not None else None,
        },
        limit=limit,
        offset=offset,
    )


@runtime.dossier_errors
def jobs_get(job_id: JobId) -> dict[str, Any]:
    """Get one background job."""
    return one(runtime.get_client(), "jobs_get", path_params={"job_id": str(job_id)})


@runtime.dossier_errors
def jobs_enqueue(body: JobCreate) -> dict[str, Any]:
    """Enqueue a background job."""
    return write(runtime.get_client(), "jobs_enqueue", body=body)


@runtime.dossier_errors
def jobs_cancel(job_id: JobId) -> dict[str, Any]:
    """Cancel a queued or running job."""
    return write(runtime.get_client(), "jobs_cancel", path_params={"job_id": str(job_id)})


def register_writes() -> None:
    """Register this domain's write tools (called only when writes are enabled)."""
    runtime.register_tool(jobs_enqueue, "jobs_enqueue")
    runtime.register_tool(jobs_cancel, "jobs_cancel")


runtime.register_tool(jobs_list, "jobs_list")
runtime.register_tool(jobs_get, "jobs_get")
