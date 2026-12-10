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
from functools import partial
from pathlib import Path
from uuid import uuid4

import anyio

from app.config import settings
from app.core.exceptions import InvalidOperationError
from app.media.resources import THUMBNAIL_DIR
from app.media.storage import resolve_under
from app.repositories.episode import EpisodeRepository
from app.repositories.resource import ResourceRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import BaseService
from app.services.paths import edit_dir, workspace_root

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
    a host path; in s3 mode the sweep skips everything and warns instead.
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

    async def sweep(
        self, *, progress: Progress | None = None
    ) -> ResourceGcResult:
        """Collect every reference, then sweep the volume in a worker thread."""

        if self._resources_backend == "s3" or self._datasets_backend == "s3":
            # Fail closed: with blobs in the bucket a filesystem walk would
            # guess at references it cannot see - and with datasets on s3 the
            # revision manifests it collects references from are objects, not
            # files, so the reference set would silently shrink. Listing-based
            # GC lands in a later phase; until then this sweep deletes nothing
            # at all (Task 2 posture, unchanged by Phase 2).
            which = "resources" if self._resources_backend == "s3" else "datasets"
            warning = (
                f"{which} backend is s3; resource garbage collection is "
                "unavailable until listing-based GC lands, nothing was deleted"
            )
            logger.warning("gc_resources: %s", warning)
            await _report(progress, 1.0, "resource sweep skipped (s3 backend)")
            return ResourceGcResult(warnings=(warning,))

        # The sweep start is the age floor for grace 0: anything written after
        # this instant (an in-flight upload) is never deleted.
        started = time.time()
        await _report(progress, 0.02, "collecting resource references")
        resources = await self._uow.repo(ResourceRepository).list_all()
        referenced_shas = frozenset(row.sha256 for row in resources)
        referenced_paths = frozenset(row.storage_path for row in resources)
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

    async def sweep(
        self, *, progress: Progress | None = None
    ) -> ExportGcResult:
        """Sweep exports and edit temp files in a worker thread."""

        if self._exports_backend == "s3":
            # Interim (Phase 3): deliverables live in the bucket, so a
            # filesystem walk would guess at retention it cannot see. Skip
            # retention and temp deletion entirely with a path-free
            # warning; Task 6 owns the listing-based GC.
            warning = (
                "exports backend is s3; export garbage collection is "
                "unavailable until listing-based GC lands, nothing was deleted"
            )
            logger.warning("gc_exports: %s", warning)
            await _report(progress, 1.0, "export sweep skipped (s3 backend)")
            return ExportGcResult(warnings=(warning,))

        started = time.time()
        await _report(progress, 0.02, "collecting export sweep roots")
        if self._datasets_backend == "s3":
            # Interim (Phase 2): workspace revisions/proxies now live in the
            # bucket, so a local temp walk there would guess. Skip those roots
            # with a warning; the exports root itself is still local until its
            # own phase. Task 6 owns the listing-based rewrite.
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
) -> _Sweep:
    """One blocking pass over the resources volume."""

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

    manifest_shas, manifest_failures = _manifest_references(workspaces)
    if manifest_failures:
        # A revision whose references are unknown could own any blob, so a
        # failed read always wins over deletion. The operator sees a warning.
        outcome.warnings.append(
            f"skipped {manifest_failures} unreadable revision manifest(s); "
            "nothing was deleted"
        )
        return outcome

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


__all__ = [
    "EXPORT_SUFFIXES",
    "ExportGcResult",
    "ExportGcService",
    "ResourceGcResult",
    "ResourceGcService",
    "STAGING_DIR",
]
