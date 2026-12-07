"""arq worker settings.

This is a deliberately small M0/M1 stub: startup/shutdown do not touch the
database, and until M3 registers the first real task the worker gets a no-op
function because arq refuses to start with an empty function list. M3 registers
tasks through :func:`app.queue.registry.register_task` and replaces the lifespan
hooks with engine/backend wiring.

Importing this module never connects to Postgres or Valkey.
"""

from __future__ import annotations

from typing import cast

from arq.connections import RedisSettings
from arq.typing import WorkerCoroutine
from arq.worker import Function, func

from app.config import settings
from app.queue.registry import TASK_REGISTRY


async def _noop(ctx: dict[str, object]) -> None:
    """Placeholder task so arq can start before M3 registers real tasks."""


def _functions() -> list[Function]:
    functions = [
        func(
            cast(WorkerCoroutine, spec.func),
            name=kind,
            timeout=spec.timeout_s,
            max_tries=spec.max_tries,
            keep_result=spec.keep_result_s,
        )
        for kind, spec in TASK_REGISTRY.items()
    ]
    if not functions:
        functions.append(func(_noop, name="noop"))
    return functions


async def on_startup(ctx: dict[str, object]) -> None:
    """M3 opens the engine and resolves backends here."""


async def on_shutdown(ctx: dict[str, object]) -> None:
    """M3 disposes the engine and closes pools here."""


class WorkerSettings:
    functions = _functions()
    queue_name = settings.queue_name
    redis_settings = RedisSettings.from_dsn(settings.valkey_url)
    on_startup = on_startup
    on_shutdown = on_shutdown
    allow_abort_jobs = True
    max_jobs = 4
    keep_result = 3600
    job_completion_wait = 30


__all__ = ["WorkerSettings"]
