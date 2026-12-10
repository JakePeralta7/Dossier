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
bottom-up. A resource manifest that cannot be read leaves its references
unknown, so that sweep deletes nothing and reports a warning instead.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from collections.abc import Awaitable, Callable, Iterable, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from uuid import uuid4

import anyio

from app.config import settings
from app.media.resources import THUMBNAIL_DIR
from app.media.storage import resolve_under
from app.repositories.episode import EpisodeRepository
from app.repositories.resource import ResourceRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import BaseService
from app.services.paths import edit_dir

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
    ``dirs_pruned`` the empty directories removed.
    """

    seen: int = 0
    deleted: int = 0
    bytes_freed: int = 0
    dirs_pruned: int = 0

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

    async def sweep(
        self, *, progress: Progress | None = None
    ) -> ResourceGcResult:
        """Collect every reference, then sweep the volume in a worker thread."""

        await _report(progress, 0.02, "collecting resource references")
        resources = await self._uow.repo(ResourceRepository).list_all()
        referenced_shas = frozenset(row.sha256 for row in resources)
        referenced_paths = frozenset(row.storage_path for row in resources)
        workspaces = await self._uow.repo(EpisodeRepository).list_workspaces()
        await self._uow.end_read_transaction()

        await _report(progress, 0.10, "sweeping the resources volume")
        outcome = await anyio.to_thread.run_sync(
            partial(
                _sweep_resources,
                self._resources_dir,
                datasets_dir=self._datasets_dir,
                workspaces=workspaces,
                referenced_shas=referenced_shas,
                referenced_paths=referenced_paths,
                grace_seconds=self._grace_days * 24 * 60 * 60,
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

    async def sweep(
        self, *, progress: Progress | None = None
    ) -> ExportGcResult:
        """Sweep exports and edit temp files in a worker thread."""

        await _report(progress, 0.02, "collecting export sweep roots")
        workspaces = await self._uow.repo(EpisodeRepository).list_workspaces()
        await self._uow.end_read_transaction()

        await _report(progress, 0.10, "sweeping exports")
        outcome = await anyio.to_thread.run_sync(
            partial(
                _sweep_exports,
                self._exports_dir,
                datasets_dir=self._datasets_dir,
                workspaces=workspaces,
                retention_seconds=self._retention_days * 24 * 60 * 60,
                temp_grace_seconds=self._temp_grace_days * 24 * 60 * 60,
            )
        )
        await _report(progress, 1.0, "export sweep complete")
        return ExportGcResult(
            seen=outcome.seen,
            deleted=outcome.deleted,
            bytes_freed=outcome.bytes_freed,
            dirs_pruned=outcome.dirs_pruned,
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
    datasets_dir: Path,
    workspaces: Sequence[str],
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

    manifest_shas, manifest_failures = _manifest_references(
        Path(datasets_dir), workspaces
    )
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
        sha = _blob_sha(path, root)
        if sha in shas or path in keep_files:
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


def _manifest_references(
    datasets_dir: Path, workspaces: Iterable[str]
) -> tuple[set[str], int]:
    """Every ``resources[].sha256`` in every readable revision manifest.

    Returns the hashes and the number of manifests (or workspaces) that could
    not be read. A missing manifests directory is not a failure: most
    workspaces never stored one.
    """

    shas: set[str] = set()
    failures = 0
    try:
        base = datasets_dir.resolve()
    except OSError:
        return shas, 1

    for workspace in workspaces:
        if not workspace:
            continue
        try:
            root = resolve_under(base, workspace)
        except ValueError:
            failures += 1
            continue
        manifests = edit_dir(root) / "manifests"
        try:
            if manifests.is_symlink() or not manifests.is_dir():
                continue
            entries = list(manifests.iterdir())
        except OSError:
            failures += 1
            continue
        for path in entries:
            try:
                if path.is_symlink() or not path.is_file():
                    continue
            except OSError:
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
                if not isinstance(record, dict):
                    continue
                sha = record.get("sha256")
                if isinstance(sha, str) and sha:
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
        if root.is_symlink() or not root.is_dir():
            return 0, 0
        entries = list(root.iterdir())
    except OSError:
        return 0, 0
    files = size = 0
    for entry in entries:
        try:
            if _is_link(entry) or not _tree_is_stale(entry, cutoff):
                continue
            file_count, entry_size = _tree_totals(entry)
            if entry.is_dir():
                shutil.rmtree(entry, ignore_errors=True)
            else:
                entry.unlink()
        except OSError:
            continue
        files += file_count
        size += entry_size
    return files, size


# -------------------------------------------------------------------- export


def _sweep_exports(
    exports_dir: Path,
    *,
    datasets_dir: Path,
    workspaces: Sequence[str],
    retention_seconds: float,
    temp_grace_seconds: float,
    now: float | None = None,
) -> ExportGcResult:
    """Delete old export units and stale temporaries; count the outcome."""

    clock = time.time() if now is None else now
    seen = deleted = bytes_freed = dirs_pruned = 0
    try:
        root = Path(exports_dir).resolve()
    except OSError:
        return ExportGcResult()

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
            seen += 1
            if retention_seconds <= 0 or _mtime(media) >= retention_cutoff:
                continue
            freed = _remove_unit(media, sidecar)
            if freed is None:
                continue
            deleted += 2
            bytes_freed += freed
        dirs_pruned += _prune_empty(directories, root=root)

    temp_cutoff = clock - temp_grace_seconds
    edits = _edit_dirs(Path(datasets_dir), workspaces)
    for temp_root in [
        root,
        *(
            path
            for edit in edits
            for path in (edit / "revisions", edit / "proxies")
        ),
    ]:
        removed, freed, pruned = _sweep_temps(temp_root, cutoff=temp_cutoff)
        deleted += removed
        bytes_freed += freed
        dirs_pruned += pruned
    for edit in edits:
        removed, freed = _sweep_whole_entries(edit / STAGING_DIR, cutoff=temp_cutoff)
        deleted += removed
        bytes_freed += freed

    return ExportGcResult(
        seen=seen,
        deleted=deleted,
        bytes_freed=bytes_freed,
        dirs_pruned=dirs_pruned,
    )


def _edit_dirs(datasets_dir: Path, workspaces: Iterable[str]) -> list[Path]:
    """Every episode's resolved edit directory (malformed workspaces skipped)."""

    directories: list[Path] = []
    try:
        base = datasets_dir.resolve()
    except OSError:
        return directories
    for workspace in workspaces:
        if not workspace:
            continue
        try:
            directories.append(edit_dir(resolve_under(base, workspace)))
        except ValueError:
            continue
    return directories


def _sweep_temps(root: Path, *, cutoff: float) -> tuple[int, int, int]:
    """Remove stale temp files/dirs below ``root``; returns (files, bytes, dirs)."""

    try:
        if root.is_symlink() or not root.is_dir():
            return 0, 0, 0
    except OSError:
        return 0, 0, 0

    directories, files = _walk_tree(root)
    deleted = bytes_freed = 0
    for path in files:
        if not _is_temp_name(path.name) or _mtime(path) >= cutoff:
            continue
        size = _remove_file(path, None)
        if size is None:
            continue
        deleted += 1
        bytes_freed += size

    for directory in sorted(
        (path for path in directories if _is_temp_name(path.name)),
        key=lambda path: len(path.parts),
        reverse=True,
    ):
        if (
            not directory.exists()
            or _is_link(directory)
            or not _tree_is_stale(directory, cutoff)
        ):
            continue
        file_count, size = _tree_totals(directory)
        shutil.rmtree(directory, ignore_errors=True)
        deleted += file_count
        bytes_freed += size

    return deleted, bytes_freed, _prune_empty(directories, root=root)


def _is_temp_name(name: str) -> bool:
    return (
        name.startswith(".tmp-")
        or name.startswith(".staging")
        or _TEMP_MARKER.search(name) is not None
    )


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
            freed += temporary.stat(follow_symlinks=False).st_size
            temporary.unlink()
        except OSError:
            continue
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


def _tree_totals(path: Path) -> tuple[int, int]:
    """Regular-file count and byte total of a tree (symlinks skipped)."""

    files = 0
    size = 0
    stack = [path]
    while stack:
        current = stack.pop()
        try:
            if _is_link(current):
                continue
            if current.is_dir(follow_symlinks=False):
                stack.extend(current.iterdir())
            elif current.is_file(follow_symlinks=False):
                files += 1
                size += current.stat(follow_symlinks=False).st_size
        except OSError:
            continue
    return files, size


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
