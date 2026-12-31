"""Shared edit-service runtime plumbing.

Small helpers for the duplicated store/workspace/progress wiring used by the
edit build and export services. Build and export semantics stay in their own
services; this module owns only the common plumbing.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path

from app.config import settings
from app.models.episode import Episode
from app.models.source import Source
from app.services.paths import resolve_workspace_prefix, scratch_workspace_path
from app.services.workcache import working_set_cache
from app.storage import datasets_store
from app.storage.base import ObjectStore
from app.storage.cache import WorkingSetCache

Progress = Callable[[float, str], Awaitable[None]]


async def report_progress(progress: Progress | None, value: float, message: str) -> None:
    if progress is not None:
        await progress(value, message)


def resolve_datasets_store(*, injected: ObjectStore | None = None) -> ObjectStore:
    """Resolve the datasets object store (lazy secondary root, injectable)."""

    return datasets_store(settings, injected=injected)


def resolve_working_set_cache(
    store: ObjectStore, *, cache: WorkingSetCache | None = None
) -> WorkingSetCache:
    """Resolve the local work cache when either storage root is bucket-backed."""

    return working_set_cache(store, cache)


def lazy_object_store(
    cached: ObjectStore | None,
    *,
    injected: ObjectStore | None,
    factory: Callable[..., ObjectStore],
) -> ObjectStore:
    """Return a lazily built object store, caching the first build."""

    if cached is not None:
        return cached
    return factory(settings, injected=injected)


async def resolve_episode_workspace(
    store: ObjectStore,
    datasets_dir: Path,
    episode: Episode,
    sources: Sequence[Source],
) -> tuple[str, Path]:
    """Resolve the episode workspace prefix and its local scratch root."""

    prefix = await resolve_workspace_prefix(store, episode, sources)
    return prefix, scratch_workspace_path(datasets_dir, prefix)
