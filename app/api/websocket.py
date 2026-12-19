"""Read-only job feed over WebSocket.

Polling the Postgres job table every second is enough for v1 and keeps the
worker free of a pub/sub contract. The endpoint is unauthenticated, like the
rest of v1, and closes cleanly when the client disconnects.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from contextlib import suppress
from typing import Annotated, Any

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect

from app.api.deps import RuntimeSettingsDep
from app.api.schemas.jobs import JobOut
from app.services.jobs import JobService
from app.services.uow import open_uow

logger = logging.getLogger("dossier.ws")

router = APIRouter(tags=["websocket"])

JobFeed = Callable[[], Awaitable[list[dict[str, Any]]]]


async def get_job_feed(runtime: RuntimeSettingsDep) -> JobFeed:
    """A fresh snapshot per poll; the WebSocket lives longer than one UoW.

    The feed size is read from the connection's settings snapshot, so one
    socket keeps one revision even when a newer snapshot is applied
    concurrently.
    """

    async def feed() -> list[dict[str, Any]]:
        async with open_uow() as uow:
            jobs = await JobService(uow).recent(limit=runtime.get("jobs_ws_limit"))
            return [JobOut.model_validate(job).model_dump(mode="json") for job in jobs]

    return feed


JobFeedDep = Annotated[JobFeed, Depends(get_job_feed)]


@router.websocket("/ws/jobs")
async def jobs_websocket(
    websocket: WebSocket,
    feed: JobFeedDep,
    runtime: RuntimeSettingsDep,
) -> None:
    await websocket.accept()
    try:
        while True:
            await websocket.send_json({"type": "jobs", "items": await feed()})
            try:
                message = await asyncio.wait_for(
                    websocket.receive(), timeout=runtime.get("jobs_ws_poll_s")
                )
            except TimeoutError:
                continue
            # A client message is not part of the v1 protocol; treat it as a
            # request to stop, and a disconnect as a clean end.
            if message.get("type") == "websocket.disconnect":
                return
    except WebSocketDisconnect:
        return
    finally:
        with suppress(Exception):
            await websocket.close()


__all__ = ["get_job_feed", "router"]
