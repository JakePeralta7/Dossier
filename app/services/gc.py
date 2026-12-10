"""Garbage collection for the resources and exports volumes.

Two maintenance sweeps live here, both transport-free and both safe to
re-run:

* :class:`ResourceGcService` keeps every blob referenced by a
  ``show_resource`` row (active *or* archived) or by any stored edit-revision
  manifest, and removes only unreferenced regular files older than
  ``resources_gc_grace_days``. A manifest carries no show, so a recorded
  sha256 keeps every ``<show>/<kind>/<sha256>/`` directory carrying it - an old
  revision survives even after its row was purged.
* :class:`ExportGcService` removes published export units (media plus its
  mandatory sidecar) older than ``exports_retention_days`` and stale temporary
  files under the exports/revisions/proxies roots. ``0`` keeps every export.

Both never follow a symlink, never touch anything that resolves outside their
root, report counts only (never a host path) and prune empty directories
bottom-up. A workspace that cannot be resolved or listed, a symlinked
manifests directory or a manifest that cannot be read leaves references
unknown, so the resource sweep deletes nothing and reports a warning instead.

``resources_gc_grace_days=0`` means "sweep immediately", not "keep" (unlike
``exports_retention_days=0``, which keeps every export). The sweep never
deletes anything newer than the instant it started, but an upload promoted
just before that instant and not yet committed can still race the sweep; keep
a non-zero grace while uploads may be in flight.

Object-store mode (Phase 5) is the listing-based twin of the same contract -
see ``docs/storage.md`` for the full restatement. In short: every listing and
every reference object is exhausted *before* anything is deleted (any list
error, unresolved workspace, unreadable manifest or marker aborts the sweep
with zero deletes); age is the object's ``LastModified`` against the same
grace windows (7 days resources / 30 days exports / 1 day temps); each
candidate is re-HEADed and deleted only when size, ``LastModified`` and the
opaque version (ETag) still match the listing snapshot; export units delete
marker-first, then their generation media; never-published generation media
and workspace temporaries are swept by the temp grace; incomplete multipart
uploads older than the temp grace are aborted. The resource sweep also reaps
``datasets/`` orphan objects (no live ``episode.workspace`` prefix matches)
past the resource grace. An ``s3`` backend whose store cannot be built fails
closed exactly like the interim phases: a path-free warning, zero deletes.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from collections.abc import Awaitable, Callable, Iterable, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import BinaryIO
from uuid import uuid4

import anyio

from app.config import settings
from app.core.exceptions import InvalidOperationError, StorageError
from app.media.resources import THUMBNAIL_DIR
from app.media.storage import resolve_under
from app.repositories.episode import EpisodeRepository
from app.repositories.resource import ResourceRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import BaseService
from app.services.paths import (
    DATASETS_KEY_PREFIX,
    EXPORTS_KEY_PREFIX,
    NON_RESOURCE_KEY_PREFIXES,
    edit_dir,
    export_marker_key,
    export_media_key,
    is_generation_id,
    proxy_marker_key,
    proxy_media_key,
    resolve_workspace_prefix,
    workspace_root,
)
from app.storage.base import MultipartUploadEntry, ObjectEntry, ObjectHead, ObjectStore

logger = logging.getLogger("dossier.gc")

Progress = Callable[[float, str], Awaitable[None]]

# Uploads stage in ``<resources_dir>/.staging/<uuid>/``.
STAGING_DIR = ".staging"
# Export deliverables are ``<name>.<mp4|mov|m4v>`` with a ``<name>.json`` sidecar.
EXPORT_SUFFIXES: frozenset[str] = frozenset({".mp4", ".mov", ".m4v"})
# Temporary files are named ``.tmp-*``, ``.staging*`` or ``<something>.tmp-<uuid>``.
_TEMP_MARKER = re.compile(r"\.tmp-[0-9a-f]{32}")


@dataclass(frozen=True, slots=True)
class ResourceGcResult:
    """What one resource sweep observed and removed (counts only).

    ``seen`` counts regular files examined, ``referenced`` those kept because a
    row or manifest references them, ``deleted`` every file removed (blobs,
    unreferenced previews and stale staging files), ``bytes_freed`` their total
    size and ``dirs_pruned`` the empty directories removed. ``warnings`` never
    carries a host path.
    """

    seen: int = 0
    referenced: int = 0
    deleted: int = 0
    bytes_freed: int = 0
    dirs_pruned: int = 0
    warnings: tuple[str, ...] = ()

    def counts(self) -> dict[str, int]:
        """The job result: the five counters, without the warnings."""

        return {
            "seen": self.seen,
            "referenced": self.referenced,
            "deleted": self.deleted,
            "bytes_freed": self.bytes_freed,
            "dirs_pruned": self.dirs_pruned,
        }


@dataclass(frozen=True, slots=True)
class ExportGcResult:
    """What one export sweep observed and removed (counts only).

    ``seen`` counts export units (media with its sidecar) examined, ``deleted``
    every file removed (a deleted export unit counts its media and sidecar;
    stale temp files count one each), ``bytes_freed`` their total size and
    ``dirs_pruned`` the empty directories removed. ``warnings`` never carries
    a host path; in s3 mode the sweep is listing-based (``dirs_pruned`` is
    then always 0) and aborts with a warning on any listing/reference doubt.
    """

    seen: int = 0
    deleted: int = 0
    bytes_freed: int = 0
    dirs_pruned: int = 0
    warnings: tuple[str, ...] = ()

    def counts(self) -> dict[str, int]:
        return {
            "seen": self.seen,
            "deleted": self.deleted,
            "bytes_freed": self.bytes_freed,
            "dirs_pruned": self.dirs_pruned,
        }


class ResourceGcService(BaseService):
    """Sweep the resources volume against database and manifest references."""

    def __init__(
        self,
        uow: UnitOfWork,
        *,
        resources_dir: Path | None = None,
        datasets_dir: Path | None = None,
        grace_days: int | None = None,
        resources_backend: str | None = None,
        datasets_backend: str | None = None,
        resources_store: ObjectStore | None = None,
        datasets_store: ObjectStore | None = None,
    ) -> None:
        super().__init__(uow)
        self._resources_dir = Path(
            settings.resources_dir if resources_dir is None else resources_dir
        )
        self._datasets_dir = Path(
            settings.datasets_dir if datasets_dir is None else datasets_dir
        )
        self._grace_days = (
            settings.resources_gc_grace_days if grace_days is None else grace_days
        )
        self._resources_backend = (
            settings.storage_backend_resources
            if resources_backend is None
            else resources_backend
        )
        self._datasets_backend = (
            settings.storage_backend_datasets
            if datasets_backend is None
            else datasets_backend
        )
        self._resources_store = resources_store
        self._datasets_store = datasets_store

    def _resolve_stores(self) -> tuple[ObjectStore | None, ObjectStore | None, str | None]:
        """The effective stores, or a fail-closed warning naming the culprit.

        An injected store wins (tests). Otherwise an ``s3`` backend builds
        the real adapter from settings; any failure to build (or a backend
        that says ``s3`` while settings do not) leaves the sweep unable to
        see the bucket, so it must delete nothing - the interim posture,
        kept for exactly the unresolvable case.
        """

        from app.storage import datasets_store_or_none, resources_store_or_none

        resources_store = self._resources_store
        if resources_store is None and self._resources_backend == "s3":
            try:
                resources_store = resources_store_or_none(settings)
            except StorageError:
                resources_store = None
            if resources_store is None:
                return None, None, (
                    "resources backend is s3 but the object store is "
                    "unavailable; nothing was deleted"
                )
        datasets_store = self._datasets_store
        if datasets_store is None and self._datasets_backend == "s3":
            try:
                datasets_store = datasets_store_or_none(settings)
            except StorageError:
                datasets_store = None
            if datasets_store is None:
                return None, None, (
                    "datasets backend is s3 but the object store is "
                    "unavailable; nothing was deleted"
                )
        return resources_store, datasets_store, None

    async def _refresh_references(
        self, datasets_store: ObjectStore | None
    ) -> tuple[frozenset[str], frozenset[str], set[str], frozenset[str]] | None:
        """Re-collect DB/manifest references just before any delete.

        Returns ``(row_shas, row_paths, prefixes, manifest_shas)`` unioned
        by the caller, or ``None`` when any part cannot be determined -
        the caller then aborts with zero deletes. This narrows (but
        cannot close) the race where an upload promotes and commits
        after the sweep's first reference collection; the grace window
        remains the primary guard, as documented.
        """

        rows = await self._uow.repo(ResourceRepository).list_all()
        row_shas = frozenset(row.sha256 for row in rows)
        row_paths = frozenset(row.storage_path for row in rows)
        prefixes, unresolved, fs_workspaces = await _workspace_refs(
            self._uow, self._datasets_dir, datasets_store
        )
        await self._uow.end_read_transaction()
        if unresolved:
            return None
        if datasets_store is not None:
            manifest_shas, failures = await _manifest_references_store(
                datasets_store, prefixes
            )
        else:
            manifest_shas, failures = await anyio.to_thread.run_sync(
                partial(_manifest_references, fs_workspaces)
            )
        if failures:
            return None
        return row_shas, row_paths, prefixes, frozenset(manifest_shas)

    async def sweep(
        self, *, progress: Progress | None = None
    ) -> ResourceGcResult:
        """Collect every reference, then sweep in the mode the backends select."""

        resources_store, datasets_store, unavailable = self._resolve_stores()
        if unavailable is not None:
            logger.warning("gc_resources: %s", unavailable)
            await _report(progress, 1.0, "resource sweep skipped (s3 backend)")
            return ResourceGcResult(warnings=(unavailable,))

        # The sweep start is the age floor for grace 0: anything written after
        # this instant (an in-flight upload) is never deleted.
        started = time.time()
        now = datetime.now(UTC)
        await _report(progress, 0.02, "collecting resource references")
        resources = await self._uow.repo(ResourceRepository).list_all()
        referenced_shas = frozenset(row.sha256 for row in resources)
        referenced_paths = frozenset(row.storage_path for row in resources)

        if resources_store is None and datasets_store is None:
            # Both roots local: the established filesystem sweep, unchanged.
            workspaces, unresolved = await _resolve_workspaces(
                self._uow, self._datasets_dir
            )
            await self._uow.end_read_transaction()
            await _report(progress, 0.10, "sweeping the resources volume")
            outcome = await anyio.to_thread.run_sync(
                partial(
                    _sweep_resources,
                    self._resources_dir,
                    workspaces=workspaces,
                    unresolved_workspaces=unresolved,
                    referenced_shas=referenced_shas,
                    referenced_paths=referenced_paths,
                    grace_seconds=self._grace_days * 24 * 60 * 60,
                    now=started,
                )
            )
            await _report(progress, 1.0, "resource sweep complete")
            return ResourceGcResult(
                seen=outcome.seen,
                referenced=outcome.referenced,
                deleted=outcome.deleted,
                bytes_freed=outcome.bytes_freed,
                dirs_pruned=outcome.dirs_pruned,
                warnings=tuple(outcome.warnings),
            )

        # Listing mode (either root on s3). References first: DB rows, then
        # workspace prefixes and revision manifests from whichever datasets
        # backend holds them. Any doubt aborts before a single delete.
        prefixes, unresolved, fs_workspaces = await _workspace_refs(
            self._uow, self._datasets_dir, datasets_store
        )
        await self._uow.end_read_transaction()
        if unresolved:
            warning = (
                f"{unresolved} episode workspace(s) could not be resolved; "
                "nothing was deleted"
            )
            logger.warning("gc_resources: %s", warning)
            await _report(progress, 1.0, "resource sweep aborted")
            return ResourceGcResult(
                seen=0,
                referenced=0,
                deleted=0,
                bytes_freed=0,
                dirs_pruned=0,
                warnings=(warning,),
            )

        if datasets_store is not None:
            manifest_shas, manifest_failures = await _manifest_references_store(
                datasets_store, prefixes
            )
        else:
            manifest_shas, manifest_failures = await anyio.to_thread.run_sync(
                partial(_manifest_references, fs_workspaces)
            )
        if manifest_failures:
            warning = (
                f"skipped {manifest_failures} unreadable revision "
                "manifest(s); nothing was deleted"
            )
            logger.warning("gc_resources: %s", warning)
            await _report(progress, 1.0, "resource sweep aborted")
            return ResourceGcResult(warnings=(warning,))

        all_shas = referenced_shas | frozenset(manifest_shas)
        grace = timedelta(days=self._grace_days)
        outcome = _Sweep()

        if resources_store is not None:
            await _report(progress, 0.10, "listing the resources prefix")
            try:
                entries = await _list_all(resources_store, "")
                datasets_entries = (
                    await _list_all(datasets_store, f"{DATASETS_KEY_PREFIX}/")
                    if datasets_store is not None
                    else []
                )
                multipart = await _list_multipart_all(
                    resources_store, datasets_store, "", f"{DATASETS_KEY_PREFIX}/"
                )
            except StorageError:
                warning = "a listing could not be completed; nothing was deleted"
                logger.warning("gc_resources: %s", warning)
                await _report(progress, 1.0, "resource sweep aborted")
                return ResourceGcResult(warnings=(warning,))
            # Refresh references immediately before deleting: a promote
            # that committed while we listed must not lose its blob.
            refreshed = await self._refresh_references(datasets_store)
            if refreshed is None:
                warning = (
                    "references could not be refreshed; nothing was deleted"
                )
                logger.warning("gc_resources: %s", warning)
                await _report(progress, 1.0, "resource sweep aborted")
                return ResourceGcResult(warnings=(warning,))
            fresh_shas, fresh_paths, fresh_prefixes, fresh_manifest = refreshed
            all_shas = all_shas | fresh_shas | fresh_manifest
            referenced_paths = referenced_paths | fresh_paths
            prefixes = prefixes | fresh_prefixes
            await _report(progress, 0.40, "sweeping listed resources")
            await _sweep_listed_resources(
                resources_store,
                entries,
                referenced_shas=all_shas,
                referenced_paths=referenced_paths,
                cutoff=now - grace,
                outcome=outcome,
            )
            seen_uploads: set[tuple[str, str]] = set()
            aborted_total = 0
            if datasets_store is not None:
                await _sweep_datasets_orphans(
                    datasets_store,
                    datasets_entries,
                    live_prefixes=prefixes,
                    cutoff=now - grace,
                    outcome=outcome,
                )
                aborted_total += await _abort_stale_multipart(
                    datasets_store,
                    multipart[1],
                    cutoff=now - timedelta(days=1),
                    seen=seen_uploads,
                )
            # The "" listing is bucket-wide: keep only resources-root keys
            # (datasets uploads were handled above, deduped by identity).
            aborted_total += await _abort_stale_multipart(
                resources_store,
                [u for u in multipart[0] if _is_resources_root_key(u.key)],
                cutoff=now - timedelta(days=1),
                seen=seen_uploads,
            )
            if aborted_total:
                outcome.warnings.append(
                    f"aborted {aborted_total} incomplete multipart upload(s) "
                    "older than the temp grace window"
                )
        else:
            # Resources local, datasets on s3: the filesystem resource sweep
            # with manifest references collected from the bucket, plus the
            # datasets orphan sweep over an exhaustive listing. The listing
            # is exhausted before the filesystem sweep deletes anything.
            assert datasets_store is not None  # narrowed above
            await _report(progress, 0.10, "listing the datasets prefix")
            try:
                datasets_entries = await _list_all(
                    datasets_store, f"{DATASETS_KEY_PREFIX}/"
                )
                multipart = await _list_multipart_all(
                    None, datasets_store, "", f"{DATASETS_KEY_PREFIX}/"
                )
            except StorageError:
                warning = "a listing could not be completed; nothing was deleted"
                logger.warning("gc_resources: %s", warning)
                await _report(progress, 1.0, "resource sweep aborted")
                return ResourceGcResult(warnings=(warning,))
            refreshed = await self._refresh_references(datasets_store)
            if refreshed is None:
                warning = (
                    "references could not be refreshed; nothing was deleted"
                )
                logger.warning("gc_resources: %s", warning)
                await _report(progress, 1.0, "resource sweep aborted")
                return ResourceGcResult(warnings=(warning,))
            fresh_shas, fresh_paths, fresh_prefixes, fresh_manifest = refreshed
            referenced_shas = referenced_shas | fresh_shas
            referenced_paths = referenced_paths | fresh_paths
            manifest_union = frozenset(manifest_shas) | fresh_manifest
            prefixes = prefixes | fresh_prefixes
            await _report(progress, 0.40, "sweeping the resources volume")
            fs_outcome = await anyio.to_thread.run_sync(
                partial(
                    _sweep_resources,
                    self._resources_dir,
                    workspaces=fs_workspaces,
                    unresolved_workspaces=0,
                    referenced_shas=referenced_shas,
                    referenced_paths=referenced_paths,
                    grace_seconds=self._grace_days * 24 * 60 * 60,
                    now=started,
                    manifest_shas=manifest_union,
                )
            )
            outcome.seen += fs_outcome.seen
            outcome.referenced += fs_outcome.referenced
            outcome.deleted += fs_outcome.deleted
            outcome.bytes_freed += fs_outcome.bytes_freed
            outcome.dirs_pruned += fs_outcome.dirs_pruned
            outcome.warnings.extend(fs_outcome.warnings)
            await _sweep_datasets_orphans(
                datasets_store,
                datasets_entries,
                live_prefixes=prefixes,
                cutoff=now - grace,
                outcome=outcome,
            )
            aborted = await _abort_stale_multipart(
                datasets_store,
                multipart[1],
                cutoff=now - timedelta(days=1),
            )
            if aborted:
                outcome.warnings.append(
                    f"aborted {aborted} incomplete multipart upload(s) "
                    "older than the temp grace window"
                )

        for warning in outcome.warnings:
            logger.warning("gc_resources: %s", warning)
        await _report(progress, 1.0, "resource sweep complete")
        return ResourceGcResult(
            seen=outcome.seen,
            referenced=outcome.referenced,
            deleted=outcome.deleted,
            bytes_freed=outcome.bytes_freed,
            dirs_pruned=outcome.dirs_pruned,
            warnings=tuple(outcome.warnings),
        )


class ExportGcService(BaseService):
    """Retention sweep for published exports and stale edit temporaries."""

    def __init__(
        self,
        uow: UnitOfWork,
        *,
        exports_dir: Path | None = None,
        datasets_dir: Path | None = None,
        retention_days: int | None = None,
        temp_grace_days: int = 1,
        datasets_backend: str | None = None,
        exports_backend: str | None = None,
        exports_store: ObjectStore | None = None,
        datasets_store: ObjectStore | None = None,
    ) -> None:
        super().__init__(uow)
        self._exports_dir = Path(
            settings.exports_dir if exports_dir is None else exports_dir
        )
        self._datasets_dir = Path(
            settings.datasets_dir if datasets_dir is None else datasets_dir
        )
        self._retention_days = (
            settings.exports_retention_days
            if retention_days is None
            else retention_days
        )
        self._temp_grace_days = temp_grace_days
        self._datasets_backend = (
            settings.storage_backend_datasets
            if datasets_backend is None
            else datasets_backend
        )
        self._exports_backend = (
            settings.storage_backend_exports
            if exports_backend is None
            else exports_backend
        )
        self._exports_store = exports_store
        self._datasets_store = datasets_store

    def _resolve_exports_store(self) -> tuple[ObjectStore | None, bool]:
        """``(store, unavailable)`` for an ``s3`` exports backend."""

        from app.storage import exports_store_or_none

        if self._exports_store is not None:
            return self._exports_store, False
        if self._exports_backend != "s3":
            return None, False
        try:
            store = exports_store_or_none(settings)
        except StorageError:
            store = None
        return store, store is None

    def _resolve_datasets_store(self) -> tuple[ObjectStore | None, bool]:
        """``(store, unavailable)`` for an ``s3`` datasets backend."""

        from app.storage import datasets_store_or_none

        if self._datasets_store is not None:
            return self._datasets_store, False
        if self._datasets_backend != "s3":
            return None, False
        try:
            store = datasets_store_or_none(settings)
        except StorageError:
            store = None
        return store, store is None

    async def sweep(
        self, *, progress: Progress | None = None
    ) -> ExportGcResult:
        """Sweep exports and edit temp files in the mode the backends select."""

        exports_store, exports_unavailable = self._resolve_exports_store()
        if exports_unavailable:
            warning = (
                "exports backend is s3 but the object store is unavailable; "
                "nothing was deleted"
            )
            logger.warning("gc_exports: %s", warning)
            await _report(progress, 1.0, "export sweep skipped (s3 backend)")
            return ExportGcResult(warnings=(warning,))

        started = time.time()
        now = datetime.now(UTC)
        await _report(progress, 0.02, "collecting export sweep roots")

        if exports_store is not None:
            return await self._sweep_exports_store(
                exports_store, now=now, progress=progress
            )

        # Exports local. Datasets may still be on s3: its temp sweep then
        # runs over an exhaustive listing collected before the filesystem
        # sweep deletes anything. When the datasets backend is s3 but its
        # store cannot be built or its listing fails, the whole sweep
        # aborts with zero deletes (mirroring the resources abort) - a
        # partial sweep must never delete exports on an unseen bucket.
        datasets_store, datasets_unavailable = self._resolve_datasets_store()
        datasets_entries: list[ObjectEntry] | None = None
        datasets_multipart: list[MultipartUploadEntry] = []
        if self._datasets_backend == "s3":
            if datasets_unavailable or datasets_store is None:
                warning = (
                    "datasets backend is s3 but the object store is "
                    "unavailable; nothing was deleted"
                )
                logger.warning("gc_exports: %s", warning)
                await _report(progress, 1.0, "export sweep aborted")
                return ExportGcResult(warnings=(warning,))
            try:
                datasets_entries = await _list_all(
                    datasets_store, f"{DATASETS_KEY_PREFIX}/"
                )
                datasets_multipart = await _collect_multipart(
                    datasets_store, f"{DATASETS_KEY_PREFIX}/"
                )
            except StorageError:
                warning = "a listing could not be completed; nothing was deleted"
                logger.warning("gc_exports: %s", warning)
                await _report(progress, 1.0, "export sweep aborted")
                return ExportGcResult(warnings=(warning,))

        if self._datasets_backend == "s3":
            workspaces: list[Path] = []
            unresolved = 0
        else:
            workspaces, unresolved = await _resolve_workspaces(
                self._uow, self._datasets_dir
            )
        await self._uow.end_read_transaction()

        await _report(progress, 0.10, "sweeping exports")
        outcome = await anyio.to_thread.run_sync(
            partial(
                _sweep_exports,
                self._exports_dir,
                workspaces=workspaces,
                unresolved_workspaces=unresolved,
                retention_seconds=self._retention_days * 24 * 60 * 60,
                temp_grace_seconds=self._temp_grace_days * 24 * 60 * 60,
                now=started,
                workspace_temps=self._datasets_backend != "s3",
            )
        )
        result = _ExportSweep(
            seen=outcome.seen,
            deleted=outcome.deleted,
            bytes_freed=outcome.bytes_freed,
            dirs_pruned=outcome.dirs_pruned,
            warnings=list(outcome.warnings),
        )
        if datasets_store is not None and datasets_entries is not None:
            temp_cutoff = now - timedelta(days=self._temp_grace_days)
            await _sweep_datasets_temps(
                datasets_store, datasets_entries, cutoff=temp_cutoff, outcome=result
            )
            aborted = await _abort_stale_multipart(
                datasets_store, datasets_multipart, cutoff=temp_cutoff
            )
            if aborted:
                result.warnings.append(
                    f"aborted {aborted} incomplete multipart upload(s) "
                    "older than the temp grace window"
                )
        for warning in result.warnings:
            logger.warning("gc_exports: %s", warning)
        await _report(progress, 1.0, "export sweep complete")
        return ExportGcResult(
            seen=result.seen,
            deleted=result.deleted,
            bytes_freed=result.bytes_freed,
            dirs_pruned=result.dirs_pruned,
            warnings=tuple(result.warnings),
        )

    async def _sweep_exports_store(
        self,
        exports_store: ObjectStore,
        *,
        now: datetime,
        progress: Progress | None,
    ) -> ExportGcResult:
        """Listing mode for an ``s3`` exports backend (Phase 5)."""

        datasets_store, datasets_unavailable = self._resolve_datasets_store()
        if datasets_unavailable:
            # Zero-delete abort, mirroring the resources sweep: never
            # delete exports while the datasets bucket is unseen.
            warning = (
                "datasets backend is s3 but the object store is "
                "unavailable; nothing was deleted"
            )
            logger.warning("gc_exports: %s", warning)
            await _report(progress, 1.0, "export sweep aborted")
            return ExportGcResult(warnings=(warning,))
        await _report(progress, 0.10, "listing the exports prefix")
        try:
            entries = await _list_all(exports_store, f"{EXPORTS_KEY_PREFIX}/")
            exports_multipart = await _collect_multipart(
                exports_store, f"{EXPORTS_KEY_PREFIX}/"
            )
            datasets_entries: list[ObjectEntry] = []
            datasets_multipart: list[MultipartUploadEntry] = []
            if datasets_store is not None:
                datasets_entries = await _list_all(
                    datasets_store, f"{DATASETS_KEY_PREFIX}/"
                )
                datasets_multipart = await _collect_multipart(
                    datasets_store, f"{DATASETS_KEY_PREFIX}/"
                )
        except StorageError:
            warning = "a listing could not be completed; nothing was deleted"
            logger.warning("gc_exports: %s", warning)
            await _report(progress, 1.0, "export sweep aborted")
            return ExportGcResult(warnings=(warning,))

        outcome = _ExportSweep()
        await _report(progress, 0.40, "reading export markers")
        markers, media, failures = await _read_export_markers(exports_store, entries)
        if failures:
            warning = (
                f"{failures} export marker(s) could not be read; "
                "nothing was deleted"
            )
            logger.warning("gc_exports: %s", warning)
            await _report(progress, 1.0, "export sweep aborted")
            return ExportGcResult(warnings=(warning,))

        temp_cutoff = now - timedelta(days=self._temp_grace_days)
        await _report(progress, 0.60, "sweeping listed exports")
        await _sweep_listed_exports(
            exports_store,
            entries,
            markers=markers,
            media=media,
            retention_cutoff=(
                now - timedelta(days=self._retention_days)
                if self._retention_days > 0
                else None
            ),
            temp_cutoff=temp_cutoff,
            outcome=outcome,
        )
        if datasets_store is not None:
            await _sweep_datasets_temps(
                datasets_store, datasets_entries, cutoff=temp_cutoff, outcome=outcome
            )
            aborted = await _abort_stale_multipart(
                datasets_store, datasets_multipart, cutoff=temp_cutoff
            )
            if aborted:
                outcome.warnings.append(
                    f"aborted {aborted} incomplete multipart upload(s) "
                    "older than the temp grace window"
                )
        aborted = await _abort_stale_multipart(
            exports_store, exports_multipart, cutoff=temp_cutoff
        )
        if aborted:
            outcome.warnings.append(
                f"aborted {aborted} incomplete multipart upload(s) "
                "older than the temp grace window"
            )
        for warning in outcome.warnings:
            logger.warning("gc_exports: %s", warning)
        await _report(progress, 1.0, "export sweep complete")
        return ExportGcResult(
            seen=outcome.seen,
            deleted=outcome.deleted,
            bytes_freed=outcome.bytes_freed,
            dirs_pruned=outcome.dirs_pruned,
            warnings=tuple(outcome.warnings),
        )


# ------------------------------------------------------------------ resource


@dataclass(slots=True)
class _Sweep:
    """Mutable counters for one blocking sweep."""

    seen: int = 0
    referenced: int = 0
    deleted: int = 0
    bytes_freed: int = 0
    dirs_pruned: int = 0
    warnings: list[str] = field(default_factory=list)


def _sweep_resources(
    resources_dir: Path,
    *,
    workspaces: Sequence[Path],
    unresolved_workspaces: int,
    referenced_shas: frozenset[str],
    referenced_paths: frozenset[str],
    grace_seconds: float,
    now: float | None = None,
    manifest_shas: frozenset[str] | None = None,
) -> _Sweep:
    """One blocking pass over the resources volume.

    ``manifest_shas`` carries references already collected from the bucket
    (mixed mode: resources local, datasets on s3); when given, the local
    manifest walk is skipped because the caller exhausted it fail-closed.
    """

    outcome = _Sweep()
    try:
        root = Path(resources_dir).resolve()
    except OSError:
        return outcome
    if not root.is_dir():
        return outcome

    if unresolved_workspaces:
        outcome.warnings.append(
            f"{unresolved_workspaces} episode workspace(s) could not be "
            "resolved; nothing was deleted"
        )
        return outcome

    if manifest_shas is None:
        collected, manifest_failures = _manifest_references(workspaces)
        if manifest_failures:
            # A revision whose references are unknown could own any blob, so a
            # failed read always wins over deletion. The operator sees a warning.
            outcome.warnings.append(
                f"skipped {manifest_failures} unreadable revision manifest(s); "
                "nothing was deleted"
            )
            return outcome
        manifest_shas = frozenset(collected)

    shas = referenced_shas | manifest_shas
    keep_files: set[Path] = set()
    for stored in sorted(referenced_paths):
        try:
            keep_files.add(resolve_under(root, stored))
        except ValueError:
            outcome.warnings.append(
                "skipped a stored resource path that escapes the resources root"
            )

    cutoff = (time.time() if now is None else now) - grace_seconds
    directories, files = _walk_tree(root)

    _sweep_staging(root / STAGING_DIR, cutoff=cutoff, outcome=outcome)

    for path in files:
        relative_path = path.relative_to(root)
        if relative_path.parts and relative_path.parts[0] == STAGING_DIR:
            continue
        outcome.seen += 1
        # An exact row reference is the most specific answer: never sweep it.
        if path in keep_files:
            outcome.referenced += 1
            continue
        # A temp name is swept on age alone, even inside a referenced sha
        # directory (a crashed upload or export left it there).
        if _is_temp_name(path.name):
            if _mtime(path) < cutoff:
                _remove_file(path, outcome)
            continue
        sha = _blob_sha(path, root)
        if sha in shas:
            outcome.referenced += 1
            continue
        if _mtime(path) >= cutoff:
            continue
        _remove_file(path, outcome)

    outcome.dirs_pruned += _prune_empty(directories, root=root)
    return outcome


def _blob_sha(path: Path, root: Path) -> str:
    """The sha a file hangs under: its sha directory, or a preview's stem."""

    if path.parent == root:
        return ""
    relative = path.relative_to(root)
    if relative.parts and relative.parts[0] == THUMBNAIL_DIR:
        return path.stem
    return path.parent.name


def _manifest_references(workspaces: Iterable[Path]) -> tuple[set[str], int]:
    """Every ``resources[].sha256`` in every readable revision manifest.

    Returns the hashes and the number of references that could not be
    determined: a workspace that is missing or unlistable, a symlinked (or
    escaping) manifests directory, a manifest that cannot be read, or a
    malformed resource record (not an object, or no string ``sha256``). A
    workspace that exists but never stored a manifest contributes no failure.
    """

    shas: set[str] = set()
    failures = 0
    for workspace in workspaces:
        try:
            if not workspace.is_dir():
                failures += 1
                continue
        except OSError:
            failures += 1
            continue
        manifests = edit_dir(workspace) / "manifests"
        try:
            if manifests.is_symlink():
                failures += 1
                continue
            if not manifests.exists():
                continue
            if not manifests.is_dir():
                failures += 1
                continue
            if not manifests.resolve().is_relative_to(workspace.resolve()):
                failures += 1
                continue
            entries = list(manifests.iterdir())
        except OSError:
            failures += 1
            continue
        for path in entries:
            try:
                if path.is_symlink():
                    failures += 1
                    continue
                if not path.is_file():
                    continue
            except OSError:
                failures += 1
                continue
            if path.suffix.lower() != ".json":
                continue
            try:
                document = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                failures += 1
                continue
            if not isinstance(document, dict):
                failures += 1
                continue
            records = document.get("resources")
            if records is None:
                continue
            if not isinstance(records, list):
                failures += 1
                continue
            for record in records:
                # A malformed record means this manifest's references are not
                # fully known, so it counts as a manifest failure: the sweep
                # must never delete on a partial reference set.
                if not isinstance(record, dict):
                    failures += 1
                    continue
                sha = record.get("sha256")
                if not (isinstance(sha, str) and sha):
                    failures += 1
                    continue
                shas.add(sha)
    return shas, failures


def _sweep_staging(staging: Path, *, cutoff: float, outcome: _Sweep) -> None:
    """Remove staging entries whose newest content predates the grace window."""

    file_count, size = _sweep_whole_entries(staging, cutoff=cutoff)
    outcome.deleted += file_count
    outcome.bytes_freed += size


def _sweep_whole_entries(root: Path, *, cutoff: float) -> tuple[int, int]:
    """Remove every entry of ``root`` whose newest content predates ``cutoff``.

    A staging directory holds uploads with arbitrary names, so each child is a
    unit by itself rather than being matched against a temp-name pattern.
    Returns the removed file count and byte total.
    """

    try:
        if _is_link(root) or not root.is_dir():
            return 0, 0
        entries = list(root.iterdir())
    except OSError:
        return 0, 0
    files = size = 0
    for entry in entries:
        try:
            if _is_link(entry) or not _tree_is_stale(entry, cutoff):
                continue
        except OSError:
            continue
        file_count, entry_size = _remove_tree(entry, cutoff=cutoff)
        files += file_count
        size += entry_size
    return files, size


# -------------------------------------------------------------------- export


@dataclass(slots=True)
class _ExportSweep:
    """Mutable counters and path-free warnings for one export sweep."""

    seen: int = 0
    deleted: int = 0
    bytes_freed: int = 0
    dirs_pruned: int = 0
    warnings: list[str] = field(default_factory=list)


def _sweep_exports(
    exports_dir: Path,
    *,
    workspaces: Sequence[Path],
    unresolved_workspaces: int,
    retention_seconds: float,
    temp_grace_seconds: float,
    now: float | None = None,
    workspace_temps: bool = True,
) -> _ExportSweep:
    """Delete old export units and stale temporaries; count the outcome."""

    clock = time.time() if now is None else now
    outcome = _ExportSweep()
    if not workspace_temps:
        outcome.warnings.append(
            "datasets backend is s3; workspace temp files were not swept"
        )
    if unresolved_workspaces:
        outcome.warnings.append(
            f"{unresolved_workspaces} episode workspace(s) could not be "
            "resolved; their temp files were not swept"
        )
    try:
        root = Path(exports_dir).resolve()
    except OSError:
        return outcome

    if root.is_dir():
        directories, files = _walk_tree(root)
        present = set(files)
        retention_cutoff = clock - retention_seconds
        for media in sorted(files):
            if media.name.startswith(".") or media.suffix.lower() not in EXPORT_SUFFIXES:
                continue
            sidecar = media.with_name(f"{media.name}.json")
            if sidecar not in present:
                continue
            outcome.seen += 1
            if retention_seconds <= 0 or _mtime(media) >= retention_cutoff:
                continue
            freed = _remove_unit(media, sidecar)
            if freed is None:
                continue
            outcome.deleted += 2
            outcome.bytes_freed += freed
        outcome.dirs_pruned += _prune_empty(directories, root=root)

    temp_cutoff = clock - temp_grace_seconds
    edits = [edit_dir(workspace) for workspace in workspaces] if workspace_temps else []
    # The exports root holds user-chosen names, so only hidden temporaries are
    # swept there. The revisions/proxies roots are app-generated only: the
    # proxy writer's visible ``<source_id>.tmp-<hex>.mp4`` is a leftover there.
    temp_roots: list[tuple[Path, bool]] = [(root, False)]
    temp_roots.extend(
        (path, True)
        for edit in edits
        for path in (edit / "revisions", edit / "proxies")
    )
    for temp_root, allow_visible_marker in temp_roots:
        removed, freed, pruned = _sweep_temps(
            temp_root, cutoff=temp_cutoff, allow_visible_marker=allow_visible_marker
        )
        outcome.deleted += removed
        outcome.bytes_freed += freed
        outcome.dirs_pruned += pruned
    for edit in edits:
        removed, freed = _sweep_whole_entries(edit / STAGING_DIR, cutoff=temp_cutoff)
        outcome.deleted += removed
        outcome.bytes_freed += freed

    return outcome


def _sweep_temps(
    root: Path, *, cutoff: float, allow_visible_marker: bool = False
) -> tuple[int, int, int]:
    """Remove stale temp files/dirs below ``root``; returns (files, bytes, dirs).

    ``allow_visible_marker`` is True only for app-generated roots
    (revisions/proxies), where a visible ``.tmp-<hex>`` name is a leftover.
    """

    try:
        if _is_link(root) or not root.is_dir():
            return 0, 0, 0
    except OSError:
        return 0, 0, 0

    directories, files = _walk_tree(root)
    deleted = bytes_freed = 0
    for path in files:
        if (
            not _is_temp_name(path.name, allow_visible_marker=allow_visible_marker)
            or _mtime(path) >= cutoff
        ):
            continue
        size = _remove_file(path, None)
        if size is None:
            continue
        deleted += 1
        bytes_freed += size

    for directory in sorted(
        (
            path
            for path in directories
            if _is_temp_name(path.name, allow_visible_marker=allow_visible_marker)
        ),
        key=lambda path: len(path.parts),
        reverse=True,
    ):
        if (
            not directory.exists()
            or _is_link(directory)
            or not _tree_is_stale(directory, cutoff)
        ):
            continue
        file_count, size = _remove_tree(directory, cutoff=cutoff)
        deleted += file_count
        bytes_freed += size

    return deleted, bytes_freed, _prune_empty(directories, root=root)


def _is_temp_name(name: str, *, allow_visible_marker: bool = False) -> bool:
    """A temporary name: ``.tmp-*``, ``.staging*`` or ``.<name>.tmp-<uuid>``.

    The ``.tmp-<uuid>`` marker counts on a hidden (leading dot) name everywhere.
    On a visible name it counts only when ``allow_visible_marker`` is set -
    only for app-generated roots (revisions/proxies), where nobody chooses a
    name. In user-named roots (resources, exports) a visible name is a real
    blob or export the user chose, and ``safe_resource_filename`` keeps dots
    and word characters, so ``clip.tmp-<32 hex>.ttf`` is a legitimate blob.
    """

    if name.startswith((".tmp-", ".staging")):
        return True
    if _TEMP_MARKER.search(name) is None:
        return False
    return allow_visible_marker or name.startswith(".")


def _remove_unit(media: Path, sidecar: Path) -> int | None:
    """Delete one media+sidecar pair; returns the bytes freed or None.

    Both files are first renamed to unique temporary names, so a failure on
    the second rename restores the first instead of leaving a half-deleted
    unit. A leftover temporary is cleaned by the next temp sweep.
    """

    token = uuid4().hex
    media_temporary = media.with_name(f".{media.name}.tmp-{token}")
    sidecar_temporary = sidecar.with_name(f".{sidecar.name}.tmp-{token}")
    try:
        media.rename(media_temporary)
    except OSError:
        return None
    try:
        sidecar.rename(sidecar_temporary)
    except OSError:
        with suppress(OSError):
            media_temporary.rename(media)
        return None

    freed = 0
    for temporary in (media_temporary, sidecar_temporary):
        try:
            size = temporary.stat(follow_symlinks=False).st_size
            temporary.unlink()
        except OSError:
            continue
        freed += size
    return freed


# ------------------------------------------------------------------- shared


def _walk_tree(root: Path) -> tuple[list[Path], list[Path]]:
    """Every real directory and regular file under ``root``.

    Symlinks and junctions are skipped outright (never followed, never
    returned): the sweeps must not touch whatever they point at.
    """

    directories: list[Path] = []
    files: list[Path] = []
    stack = [root]
    while stack:
        current = stack.pop()
        try:
            entries = list(os.scandir(current))
        except OSError:
            continue
        for entry in entries:
            path = Path(entry.path)
            try:
                if entry.is_symlink():
                    continue
                if entry.is_dir(follow_symlinks=False):
                    if _is_link(path):
                        continue
                    directories.append(path)
                    stack.append(path)
                elif entry.is_file(follow_symlinks=False):
                    files.append(path)
            except OSError:
                continue
    return directories, files


def _is_link(path: Path) -> bool:
    """A symlink or (on Windows) a junction: a reparse point never followed."""

    try:
        return path.is_symlink() or path.is_junction()
    except OSError:
        # Unreadable is treated like a link: the sweeps never touch it.
        return True


def _mtime(path: Path) -> float:
    try:
        return path.stat(follow_symlinks=False).st_mtime
    except OSError:
        return float("inf")


def _tree_is_stale(path: Path, cutoff: float) -> bool:
    """True when every entry in the tree is older than ``cutoff``."""

    if _is_link(path):
        return False
    stack = [path]
    while stack:
        current = stack.pop()
        try:
            if _is_link(current):
                continue
            if current.stat(follow_symlinks=False).st_mtime >= cutoff:
                return False
            if current.is_dir(follow_symlinks=False):
                stack.extend(current.iterdir())
        except OSError:
            # An unreadable entry is assumed fresh: never delete on doubt.
            return False
    return True


def _remove_tree(entry: Path, *, cutoff: float) -> tuple[int, int]:
    """Remove one entry; count only the files actually removed.

    Files newer than ``cutoff`` are left in place (a writer may still be
    appending), and directories are removed only once empty, so a concurrent
    upload is never deleted from a stale listing.
    """

    if _is_link(entry):
        return 0, 0
    try:
        is_directory = entry.is_dir(follow_symlinks=False)
    except OSError:
        return 0, 0
    if not is_directory:
        if _mtime(entry) >= cutoff:
            return 0, 0
        freed = _remove_file(entry, None)
        return (1, freed) if freed is not None else (0, 0)

    directories, files = _walk_tree(entry)
    count = size = 0
    for path in files:
        if _mtime(path) >= cutoff:
            continue
        freed = _remove_file(path, None)
        if freed is None:
            continue
        count += 1
        size += freed
    for directory in sorted(
        [*directories, entry], key=lambda path: len(path.parts), reverse=True
    ):
        with suppress(OSError):
            directory.rmdir()
    return count, size


async def _resolve_workspaces(
    uow: UnitOfWork, datasets_dir: Path
) -> tuple[list[Path], int]:
    """Every episode workspace, with the legacy source-based fallback.

    Returns the resolved roots (deduplicated) and the number of episodes whose
    workspace could not be determined: a legacy row whose bundle cannot be
    found, or a stored workspace that escapes ``datasets_dir``.
    """

    episodes = await uow.repo(EpisodeRepository).list_all_with_sources()
    roots: dict[Path, None] = {}
    unresolved = 0
    for episode in episodes:
        try:
            root = workspace_root(datasets_dir, episode, episode.sources)
        except InvalidOperationError:
            root = None
        if root is None:
            unresolved += 1
            continue
        roots[root] = None
    return list(roots), unresolved


def _remove_file(path: Path, outcome: _Sweep | None) -> int | None:
    """Unlink one file; returns its size when removed, None otherwise."""

    try:
        size = path.stat(follow_symlinks=False).st_size
        path.unlink()
    except OSError:
        return None
    if outcome is not None:
        outcome.deleted += 1
        outcome.bytes_freed += size
    return size


def _prune_empty(directories: Sequence[Path], *, root: Path) -> int:
    """Remove empty directories, deepest first; the root itself is kept."""

    pruned = 0
    for directory in sorted(
        directories, key=lambda path: len(path.parts), reverse=True
    ):
        if directory == root:
            continue
        try:
            directory.rmdir()
        except OSError:
            continue
        pruned += 1
    return pruned


async def _report(progress: Progress | None, value: float, message: str) -> None:
    if progress is not None:
        await progress(value, message)


# --------------------------------------------------------- listing-mode engine
#
# The Phase 5 object-store twin of the filesystem sweeps above. Every helper
# here exhausts its listing (or reference read) before the caller deletes
# anything; a failure anywhere aborts the sweep with zero deletes. Failure
# warnings are fixed strings with counts only - never a key, never a path.

_MAX_REFERENCE_OBJECT_BYTES = 16 * 1024 * 1024


async def _list_all(store: ObjectStore, prefix: str) -> list[ObjectEntry]:
    """Exhaust one listing fully; any mid-stream error propagates."""

    return [entry async for entry in store.list_objects(prefix)]


async def _collect_multipart(
    store: ObjectStore, prefix: str
) -> list[MultipartUploadEntry]:
    """Exhaust one multipart listing fully."""

    return [upload async for upload in store.list_multipart_uploads(prefix)]


async def _list_multipart_all(
    resources_store: ObjectStore | None,
    datasets_store: ObjectStore | None,
    resources_prefix: str,
    datasets_prefix: str,
) -> tuple[list[MultipartUploadEntry], list[MultipartUploadEntry]]:
    """Both roots' multipart listings, exhausted before any delete."""

    resources = (
        await _collect_multipart(resources_store, resources_prefix)
        if resources_store is not None
        else []
    )
    datasets = (
        await _collect_multipart(datasets_store, datasets_prefix)
        if datasets_store is not None
        else []
    )
    return resources, datasets


def _read_stream_capped(stream: BinaryIO) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = stream.read(1024 * 1024)
        if not chunk:
            return b"".join(chunks)
        total += len(chunk)
        if total > _MAX_REFERENCE_OBJECT_BYTES:
            raise StorageError("object storage operation failed")
        chunks.append(chunk)


async def _read_object_bytes(store: ObjectStore, key: str) -> bytes:
    """Read one small reference object (manifest/marker) fully."""

    streamed = await store.get_stream(key)
    try:
        return await anyio.to_thread.run_sync(
            partial(_read_stream_capped, streamed.stream)
        )
    finally:
        with anyio.CancelScope(shield=True), suppress(Exception):
            await anyio.to_thread.run_sync(streamed.stream.close)


def _is_aged(entry: ObjectEntry, cutoff: datetime) -> bool:
    """``LastModified`` strictly before the cutoff; unknown age never ages."""

    return entry.last_modified is not None and entry.last_modified < cutoff


def _head_matches(entry: ObjectEntry, head: ObjectHead | None) -> bool:
    """Strict snapshot equality: size, ``LastModified`` and version/ETag.

    All three facts must be *present* on both sides and equal - a fact
    missing on either side is a mismatch (keep), never a match. The S3
    adapter supplies all three; the local adapter supplies no ETag, so a
    listing-mode sweep over a local store never deletes (local mode uses
    the filesystem sweeps above, which never re-HEAD and are untouched).
    """

    if head is None:
        return False
    if entry.size_bytes is None or entry.last_modified is None or entry.etag is None:
        return False
    if head.last_modified is None or head.etag is None:
        return False
    return (
        head.size_bytes == entry.size_bytes
        and head.last_modified == entry.last_modified
        and head.etag == entry.etag
    )


async def _delete_if_unchanged(store: ObjectStore, entry: ObjectEntry) -> int:
    """Re-HEAD then delete; returns bytes freed (0 when kept or gone).

    The re-HEAD proves only that the *object* is byte-for-byte the one
    the listing snapshot described. It cannot prove that no promote
    committed a new referencing row/manifest since the references were
    collected - that residual window is narrowed by the grace period
    and the just-before-delete reference refresh in the callers, and is
    documented in ``docs/storage.md``. A store error propagates so the
    caller stops deleting further candidates.
    """

    head = await store.head(entry.key)
    if not _head_matches(entry, head):
        return 0
    await store.delete(entry.key)
    assert head is not None  # narrowed by _head_matches
    return head.size_bytes


async def _workspace_refs(
    uow: UnitOfWork, datasets_dir: Path, datasets_store: ObjectStore | None
) -> tuple[set[str], int, list[Path]]:
    """Live workspace prefixes (and, for local datasets, the FS roots).

    Returns ``(prefixes, unresolved, fs_workspaces)``. With an object store
    the legacy fallback is the same HEAD walk the rest of the app uses;
    without one it is the filesystem manifest walk. Either way an episode
    whose workspace cannot be determined counts as unresolved and the
    caller aborts with zero deletes.
    """

    episodes = await uow.repo(EpisodeRepository).list_all_with_sources()
    prefixes: set[str] = set()
    unresolved = 0
    if datasets_store is not None:
        for episode in episodes:
            try:
                prefix = await resolve_workspace_prefix(
                    datasets_store, episode, episode.sources
                )
            except (InvalidOperationError, StorageError):
                unresolved += 1
                continue
            prefixes.add(prefix)
        return prefixes, unresolved, []

    roots: dict[Path, None] = {}
    base = Path(datasets_dir).resolve()
    for episode in episodes:
        try:
            root = workspace_root(datasets_dir, episode, episode.sources)
        except InvalidOperationError:
            root = None
        if root is None:
            unresolved += 1
            continue
        roots[root] = None
        try:
            prefixes.add(
                f"{DATASETS_KEY_PREFIX}/{root.relative_to(base).as_posix()}"
            )
        except ValueError:
            unresolved += 1
    if unresolved and not prefixes:
        return prefixes, unresolved, list(roots)
    return prefixes, unresolved, list(roots)


async def _manifest_references_store(
    store: ObjectStore, prefixes: Iterable[str]
) -> tuple[set[str], int]:
    """Every ``resources[].sha256`` in every revision manifest object.

    Same fail-closed shape rules as the filesystem walk: an unlistable
    manifests prefix, an unreadable/malformed manifest or a malformed
    resource record counts as a failure and the caller deletes nothing.
    """

    shas: set[str] = set()
    failures = 0
    for prefix in sorted(prefixes):
        manifests_prefix = f"{prefix}/analysis/edit/manifests/"
        try:
            entries = await _list_all(store, manifests_prefix)
        except StorageError:
            failures += 1
            continue
        for entry in entries:
            if entry.is_prefix or not entry.key.endswith(".json"):
                continue
            try:
                document = json.loads(
                    (await _read_object_bytes(store, entry.key)).decode("utf-8")
                )
            except (StorageError, ValueError, UnicodeDecodeError):
                failures += 1
                continue
            if not isinstance(document, dict):
                failures += 1
                continue
            records = document.get("resources")
            if records is None:
                continue
            if not isinstance(records, list):
                failures += 1
                continue
            for record in records:
                if not isinstance(record, dict):
                    failures += 1
                    continue
                sha = record.get("sha256")
                if not (isinstance(sha, str) and sha):
                    failures += 1
                    continue
                shas.add(sha)
    return shas, failures


def _listing_blob_sha(key: str) -> str:
    """The sha a resources key hangs under (the ``_blob_sha`` twin)."""

    parts = key.split("/")
    if len(parts) < 2:
        return ""
    if parts[0] == THUMBNAIL_DIR:
        return Path(parts[-1]).stem
    return parts[-2]


async def _sweep_listed_resources(
    store: ObjectStore,
    entries: Sequence[ObjectEntry],
    *,
    referenced_shas: frozenset[str],
    referenced_paths: frozenset[str],
    cutoff: datetime,
    outcome: _Sweep,
) -> None:
    """Delete aged, unreferenced resources entries (listing snapshot)."""

    for entry in sorted(entries, key=lambda candidate: candidate.key):
        if entry.is_prefix:
            continue
        if entry.key.split("/", 1)[0] in NON_RESOURCE_KEY_PREFIXES:
            # Another root's objects share the bucket; not ours to sweep.
            continue
        if entry.key.startswith(f"{STAGING_DIR}/"):
            if _is_aged(entry, cutoff):
                await _listed_delete(store, entry, outcome)
                if outcome.warnings:
                    return
            continue
        outcome.seen += 1
        if entry.key in referenced_paths:
            outcome.referenced += 1
            continue
        if _is_temp_name(entry.key.rsplit("/", 1)[-1]):
            if _is_aged(entry, cutoff):
                await _listed_delete(store, entry, outcome)
                if outcome.warnings:
                    return
            continue
        if _listing_blob_sha(entry.key) in referenced_shas:
            outcome.referenced += 1
            continue
        if _is_aged(entry, cutoff):
            await _listed_delete(store, entry, outcome)
            if outcome.warnings:
                return


async def _sweep_datasets_orphans(
    store: ObjectStore,
    entries: Sequence[ObjectEntry],
    *,
    live_prefixes: frozenset[str] | set[str],
    cutoff: datetime,
    outcome: _Sweep,
) -> None:
    """Delete aged ``datasets/`` objects no live workspace prefix owns.

    Failed-ingest residue and deleted episodes leave objects under a
    workspace prefix no ``episode.workspace`` value matches. Shallow keys
    (fewer than ``datasets/<seg>/<file>``) are left alone: their ownership
    cannot be decided fail-closed.
    """

    for entry in sorted(entries, key=lambda candidate: candidate.key):
        if entry.is_prefix:
            continue
        if any(
            entry.key == prefix or entry.key.startswith(f"{prefix}/")
            for prefix in live_prefixes
        ):
            continue
        if len(entry.key.split("/")) < 3:
            continue
        if _is_aged(entry, cutoff):
            await _listed_delete(store, entry, outcome)
            if outcome.warnings:
                return


async def _listed_delete(
    store: ObjectStore, entry: ObjectEntry, outcome: _Sweep | _ExportSweep
) -> bool:
    """Delete one listed candidate; on error warn once and stop (False)."""

    try:
        freed = await _delete_if_unchanged(store, entry)
    except StorageError:
        outcome.warnings.append(
            "a listed object could not be deleted; remaining deletions "
            "were stopped"
        )
        return False
    if freed or await store.head(entry.key) is None:
        # ``freed == 0`` with the object gone means a zero-byte object was
        # deleted above; a mismatch keeps it and the re-HEAD finds it.
        outcome.deleted += 1
        outcome.bytes_freed += freed
        return True
    return False


async def _abort_stale_multipart(
    store: ObjectStore,
    uploads: Sequence[MultipartUploadEntry],
    *,
    cutoff: datetime,
    seen: set[tuple[str, str]] | None = None,
) -> int:
    """Abort incomplete uploads initiated before ``cutoff``; returns count.

    ``seen`` dedupes ``(key, upload_id)`` across listings: the resources
    sweep lists the bucket-wide ``""`` prefix *and* the ``datasets/``
    prefix on the same bucket, so one upload can appear in both - it is
    aborted (and counted) exactly once. The adapter treats an
    already-aborted upload as success (``NoSuchUpload`` → not-found →
    desired end state), which is idempotent and safe to count here.
    """

    aborted = 0
    for upload in uploads:
        identity = (upload.key, upload.upload_id)
        if seen is not None:
            if identity in seen:
                continue
            seen.add(identity)
        initiated = upload.initiated
        if initiated is None or initiated >= cutoff:
            continue
        try:
            await store.abort_multipart_upload(upload.key, upload.upload_id)
        except StorageError:
            continue
        aborted += 1
    return aborted


def _is_resources_root_key(key: str) -> bool:
    """A bucket-wide listing key belonging to the resources root.

    Resources keys carry no prefix (show UUIDs, ``.thumbs``/``.staging``),
    so the other roots' top-level segments are excluded explicitly -
    otherwise a bucket-wide multipart listing would abort uploads under
    ``exports/``/``models/``/``runs/`` that this sweep does not own.
    """

    return key.split("/", 1)[0] not in NON_RESOURCE_KEY_PREFIXES


_EXPORT_MARKER_RE = re.compile(r"^exports/([^/]+)/(\d+)/([^/]+)\.json$")
_PROXY_MARKER_RE = re.compile(r"^exports/([^/]+)/proxies/([^/]+)\.json$")
_EXPORT_MEDIA_RE = re.compile(r"^exports/([^/]+)/(\d+)/generations/([^/]+)/([^/]+)$")
_PROXY_MEDIA_RE = re.compile(r"^exports/([^/]+)/proxies/generations/([^/]+)/([^/]+)$")


@dataclass(frozen=True, slots=True)
class _ExportMarker:
    entry: ObjectEntry
    media_key: str
    is_proxy: bool


async def _read_export_markers(
    store: ObjectStore, entries: Sequence[ObjectEntry]
) -> tuple[list[_ExportMarker], dict[str, ObjectEntry], int]:
    """Every publish marker read and validated, plus the media index.

    A marker that cannot be read, parsed or validated (no well-formed
    ``generation``) is a failure: the sweep then deletes nothing, because
    which generation media is live would be unknown.
    """

    media: dict[str, ObjectEntry] = {}
    for entry in entries:
        if not entry.is_prefix and (
            _EXPORT_MEDIA_RE.match(entry.key) or _PROXY_MEDIA_RE.match(entry.key)
        ):
            media[entry.key] = entry

    markers: list[_ExportMarker] = []
    failures = 0
    for entry in sorted(entries, key=lambda candidate: candidate.key):
        if entry.is_prefix:
            continue
        export_match = _EXPORT_MARKER_RE.match(entry.key)
        proxy_match = _PROXY_MARKER_RE.match(entry.key) if export_match is None else None
        if export_match is None and proxy_match is None:
            continue
        try:
            document = json.loads(
                (await _read_object_bytes(store, entry.key)).decode("utf-8")
            )
        except (StorageError, ValueError, UnicodeDecodeError):
            failures += 1
            continue
        generation = document.get("generation") if isinstance(document, dict) else None
        if not is_generation_id(generation):
            failures += 1
            continue
        assert isinstance(generation, str)  # narrowed by is_generation_id
        if export_match is not None:
            episode_id, revision, name = export_match.groups()
            media_key = export_media_key(episode_id, int(revision), name, generation)
            markers.append(_ExportMarker(entry=entry, media_key=media_key, is_proxy=False))
        else:
            assert proxy_match is not None
            episode_id, source_id = proxy_match.groups()
            media_key = proxy_media_key(episode_id, source_id, generation)
            markers.append(_ExportMarker(entry=entry, media_key=media_key, is_proxy=True))
    return markers, media, failures


async def _sweep_listed_exports(
    store: ObjectStore,
    entries: Sequence[ObjectEntry],
    *,
    markers: Sequence[_ExportMarker],
    media: dict[str, ObjectEntry],
    retention_cutoff: datetime | None,
    temp_cutoff: datetime,
    outcome: _ExportSweep,
) -> None:
    """Marker-first unit deletion, then orphan-media and temp sweeps.

    The pair contract restated for objects (no rename exists): the sidecar
    marker is the publish authority, so a retention-expired unit deletes
    its marker *first* - the unit becomes invisible at that instant - and
    only then its generation media. A crash between the two leaves orphan
    media, which the orphan sweep (below, next run at the latest) reaps by
    the temp grace; media with no live marker was never published (marker
    PUTs last), so its age alone decides.
    """

    outcome.seen += sum(1 for marker in markers if not marker.is_proxy)
    deleted_keys: set[str] = set()
    stopped = False

    if retention_cutoff is not None:
        for marker in sorted(markers, key=lambda candidate: candidate.entry.key):
            if marker.is_proxy or not _is_aged(marker.entry, retention_cutoff):
                continue
            if await _listed_delete_export(store, marker.entry, outcome):
                deleted_keys.add(marker.entry.key)
            else:
                stopped = bool(outcome.warnings)
                if stopped:
                    break
                continue
            media_entry = media.get(marker.media_key)
            if media_entry is not None and media_entry.key not in deleted_keys:
                if await _listed_delete_export(store, media_entry, outcome):
                    deleted_keys.add(media_entry.key)
                elif outcome.warnings:
                    return
    if stopped:
        return

    live_media = {marker.media_key for marker in markers}
    for key in sorted(media):
        entry = media[key]
        if key in live_media or key in deleted_keys:
            continue
        if _is_aged(entry, temp_cutoff):
            # A publish that completed after the listing snapshot PUT its
            # marker last: re-check the corresponding marker immediately
            # before deleting its media (fail-safe: any doubt keeps it).
            if await _marker_now_references(store, key):
                continue
            if await _listed_delete_export(store, entry, outcome):
                deleted_keys.add(key)
            elif outcome.warnings:
                return

    marker_keys = {marker.entry.key for marker in markers}
    for entry in sorted(entries, key=lambda candidate: candidate.key):
        if entry.is_prefix or entry.key in deleted_keys or entry.key in media:
            continue
        if entry.key in marker_keys:
            continue
        if _is_temp_name(entry.key.rsplit("/", 1)[-1]) and _is_aged(entry, temp_cutoff):
            if await _listed_delete_export(store, entry, outcome):
                deleted_keys.add(entry.key)
            elif outcome.warnings:
                return


async def _marker_now_references(store: ObjectStore, media_key: str) -> bool:
    """Whether a publish marker appeared for this media after the snapshot.

    The marker that would reference ``media_key`` is HEADed (and read when
    present) immediately before an orphan-media delete. A present marker
    naming this generation - or any unreadable/malformed marker - keeps
    the media (fail-safe); a marker naming a different generation leaves
    this media a genuine orphan. No marker: the snapshot truth stands.
    """

    export_match = _EXPORT_MEDIA_RE.match(media_key)
    proxy_match = _PROXY_MEDIA_RE.match(media_key) if export_match is None else None
    if export_match is not None:
        episode_id, revision, generation, name = export_match.groups()
        marker_key = export_marker_key(episode_id, int(revision), name)
    elif proxy_match is not None:
        episode_id, source_id, generation = proxy_match.groups()
        marker_key = proxy_marker_key(episode_id, source_id)
    else:  # pragma: no cover - media keys come from the regexes above
        return False
    try:
        if await store.head(marker_key) is None:
            return False
        document = json.loads(
            (await _read_object_bytes(store, marker_key)).decode("utf-8")
        )
    except (StorageError, ValueError, UnicodeDecodeError):
        return True
    if not isinstance(document, dict):
        return True
    found = document.get("generation")
    if not is_generation_id(found):
        return True
    return found == generation


async def _listed_delete_export(
    store: ObjectStore, entry: ObjectEntry, outcome: _ExportSweep
) -> bool:
    """The export-sweep twin of :func:`_listed_delete` (same stop rule)."""

    try:
        freed = await _delete_if_unchanged(store, entry)
    except StorageError:
        outcome.warnings.append(
            "a listed object could not be deleted; remaining deletions "
            "were stopped"
        )
        return False
    if freed or await store.head(entry.key) is None:
        outcome.deleted += 1
        outcome.bytes_freed += freed
        return True
    return False


async def _sweep_datasets_temps(
    store: ObjectStore,
    entries: Sequence[ObjectEntry],
    *,
    cutoff: datetime,
    outcome: _ExportSweep,
) -> None:
    """Workspace edit temporaries under ``datasets/`` (listing snapshot).

    Revisions/proxies roots are app-generated, so a visible ``.tmp-<hex>``
    name counts there (the local sweep's rule); ``.staging/`` subtrees are
    whole-entry scratch, swept per object by age.
    """

    for entry in sorted(entries, key=lambda candidate: candidate.key):
        if entry.is_prefix:
            continue
        in_staging = "/.staging/" in entry.key
        in_edit_root = (
            "/analysis/edit/revisions/" in entry.key
            or "/analysis/edit/proxies/" in entry.key
        )
        if not in_staging and not in_edit_root:
            continue
        basename = entry.key.rsplit("/", 1)[-1]
        if (
            in_staging or _is_temp_name(basename, allow_visible_marker=True)
        ) and _is_aged(entry, cutoff):
            if await _listed_delete_export(store, entry, outcome):
                continue
            if outcome.warnings:
                return


__all__ = [
    "EXPORT_SUFFIXES",
    "ExportGcResult",
    "ExportGcService",
    "ResourceGcResult",
    "ResourceGcService",
    "STAGING_DIR",
]
