"""Canonical FilmCraft project revisions for one episode.

One ``edit_project`` row per episode owns the head counter; every saved
revision is an immutable ``.fcproj`` file under
``<episode>/analysis/edit/revisions`` with a metadata row and an optional JSON
manifest. The service is transport-free: the API maps its domain errors to
HTTP, and the FilmCraft build task calls the same :meth:`EditProjectService.store`.

Storage ordering matters. The bytes are written to a unique sibling temporary
file and fsynced *before* any database work; the immutable path is published
with ``os.replace`` only inside the transaction that holds the project row lock
and has re-checked the head. A losing concurrent save therefore never overwrites
the winner's bytes. A failure after publication (for example a failed commit)
leaves an orphan file for a future GC: this service never deletes a published
file, because a committed revision may reference it.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Literal
from uuid import UUID, uuid4

import anyio
from sqlalchemy.exc import IntegrityError

from app.config import settings
from app.core.exceptions import (
    ConflictError,
    InvalidOperationError,
    NotFoundError,
    PayloadTooLargeError,
)
from app.media.storage import resolve_under
from app.models.edit_project import EditProject, EditProjectRevision
from app.models.episode import Episode
from app.repositories.edit_project import (
    EditProjectRepository,
    EditProjectRevisionRepository,
)
from app.repositories.episode import SourceRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import BaseService, PageResult
from app.services.exporting import fsync_directory
from app.services.paths import manifest_file, require_workspace, revision_file

PROJECT_SCHEMA_VERSION = 19
"""The only .fcproj schema this build reads and writes (FilmCraft 0.21.1)."""

ProjectSource = Literal["worker", "web"]


@dataclass(frozen=True, slots=True)
class EditProjectHead:
    """The project row plus the metadata of its current head revision."""

    project: EditProject
    # None only for a project whose first store has not committed yet.
    revision: EditProjectRevision | None

    @property
    def head_revision(self) -> int:
        return self.project.head_revision


class EditProjectService(BaseService):
    def __init__(
        self,
        uow: UnitOfWork,
        datasets_dir: Path | None = None,
        exports_dir: Path | None = None,
    ) -> None:
        super().__init__(uow)
        self._datasets_dir = Path(
            settings.datasets_dir if datasets_dir is None else datasets_dir
        )
        self._exports_dir = Path(
            settings.exports_dir if exports_dir is None else exports_dir
        )

    # ------------------------------------------------------------------ reads

    async def head(self, episode_id: UUID) -> EditProjectHead | None:
        """The episode's project and head revision metadata, or None."""

        await self._uow.repository(Episode).require(episode_id)
        projects = self._uow.repo(EditProjectRepository)
        project = await projects.by_episode(episode_id)
        if project is None:
            return None
        revision = None
        if project.head_revision > 0:
            revision = await projects.revision(project.id, project.head_revision)
        return EditProjectHead(project=project, revision=revision)

    async def revisions(
        self, episode_id: UUID, *, limit: int = 50, offset: int = 0
    ) -> PageResult[EditProjectRevision]:
        """A page of revisions, newest first; empty when nothing was stored."""

        await self._uow.repository(Episode).require(episode_id)
        projects = self._uow.repo(EditProjectRepository)
        project = await projects.by_episode(episode_id)
        if project is None:
            return PageResult(items=[], total=0)
        return PageResult(
            items=await projects.revisions(project.id, limit=limit, offset=offset),
            total=await projects.count_revisions(project.id),
        )

    async def revision(
        self, episode_id: UUID, revision: int
    ) -> EditProjectRevision:
        """One revision's metadata; unknown episode, project or number is 404."""

        await self._uow.repository(Episode).require(episode_id)
        projects = self._uow.repo(EditProjectRepository)
        project = await projects.require_by_episode(episode_id)
        row = await projects.revision(project.id, revision)
        if row is None:
            raise NotFoundError("edit revision", revision)
        return row

    async def read_head(self, episode_id: UUID) -> tuple[EditProjectRevision, bytes]:
        """The head revision row and its exact bytes; 404 without a revision."""

        head = await self.head(episode_id)
        if head is None or head.revision is None:
            raise NotFoundError("edit project", episode_id)
        return head.revision, await self._read_row(episode_id, head.revision)

    async def read_revision(
        self, episode_id: UUID, revision: int
    ) -> tuple[EditProjectRevision, bytes]:
        """One revision's row and bytes; an unknown revision is 404."""

        row = await self.revision(episode_id, revision)
        return row, await self._read_row(episode_id, row)

    async def read(self, episode_id: UUID, revision: int) -> bytes:
        """The exact stored project bytes for one revision.

        The stored path is resolved under the episode workspace, so a tampered
        or escaping row is a 404 rather than a host-file read. The bytes are
        also checked against the row's sha256: a corrupted or overwritten
        revision is an error, never returned silently.
        """

        _, content = await self.read_revision(episode_id, revision)
        return content

    async def export_file(self, episode_id: UUID, revision: int, name: str) -> Path:
        """Resolve one export download, or 404.

        ``name`` must be a single path component. The revision must exist for
        the episode, and the resolved file must stay under
        ``<exports_dir>/<episode_id>/<revision>``: an unsafe name, an unknown
        revision and a missing file are deliberately the same 404, so the route
        never reveals whether a directory exists.
        """

        await self.revision(episode_id, revision)
        _require_export_name(name)
        directory = self._exports_dir / str(episode_id) / str(revision)
        try:
            path = resolve_under(directory, name)
        except ValueError as exc:
            raise NotFoundError("export", name) from exc
        if not path.is_file():
            raise NotFoundError("export", name)
        return path

    async def _read_row(
        self, episode_id: UUID, row: EditProjectRevision
    ) -> bytes:
        """Read, resolve and hash-check one revision's stored bytes."""

        root = await self._workspace(episode_id)
        try:
            path = resolve_under(root, row.path)
        except ValueError as exc:
            raise NotFoundError("edit revision", row.revision) from exc
        # One worker call covers the (up to 64 MiB) read and its SHA-256: the
        # hash must not run on the event loop after the read returns.
        return await anyio.to_thread.run_sync(
            partial(_read_verified, path, row.sha256, row.revision)
        )

    # ------------------------------------------------------------------ store

    async def store(
        self,
        episode_id: UUID,
        *,
        content: bytes,
        source: ProjectSource,
        base_revision: int | None,
        schema_version: int,
        expected_head: int | None,
        manifest: Mapping[str, Any] | None = None,
    ) -> EditProjectRevision:
        """Persist one immutable revision and advance the head.

        ``expected_head`` is the client's view of the head: None means "no
        revision yet", otherwise the exact revision number it edited. A stale
        value is a 409 and writes nothing.
        """

        _validate_project(content, schema_version)
        _validate_source(source, base_revision)
        _validate_expected_head(expected_head)
        manifest_bytes = _manifest_bytes(manifest)

        root = await self._workspace(episode_id)
        projects = self._uow.repo(EditProjectRepository)
        project = await projects.by_episode(episode_id)
        head = 0 if project is None else project.head_revision
        _require_expected_head(expected_head, head)
        target = revision_file(root, head + 1)
        manifest_target = (
            manifest_file(root, head + 1) if manifest_bytes is not None else None
        )

        temporary = await anyio.to_thread.run_sync(
            partial(_write_temporary, target, content)
        )
        manifest_temporary: Path | None = None
        published = False
        manifest_published = False
        try:
            if manifest_target is not None and manifest_bytes is not None:
                manifest_temporary = await anyio.to_thread.run_sync(
                    partial(_write_temporary, manifest_target, manifest_bytes)
                )
            async with self._uow.transaction():
                # The scalar lock is read fresh from the database, never from
                # the identity map: the pre-read above must not let a
                # concurrent save pass this re-check with a stale head.
                locked_head = await projects.lock_head(episode_id)
                current = 0 if locked_head is None else locked_head
                _require_expected_head(expected_head, current)
                if current != head:
                    # The temporary file was written for head + 1; never publish
                    # it over a revision chosen for a different head.
                    raise ConflictError(
                        f"the edit project head moved to {current}; "
                        f"expected {head}"
                    )
                if locked_head is None:
                    project_row = await projects.add(
                        EditProject(episode_id=episode_id, head_revision=0)
                    )
                else:
                    project_row = await projects.require_by_episode(episode_id)
                revision = current + 1
                await anyio.to_thread.run_sync(partial(_publish, temporary, target))
                published = True
                if manifest_target is not None and manifest_temporary is not None:
                    await anyio.to_thread.run_sync(
                        partial(_publish, manifest_temporary, manifest_target)
                    )
                    manifest_published = True
                row = await self._uow.repo(EditProjectRevisionRepository).add(
                    EditProjectRevision(
                        project_id=project_row.id,
                        revision=revision,
                        source=source,
                        base_revision=base_revision,
                        schema_version=schema_version,
                        sha256=hashlib.sha256(content).hexdigest(),
                        size_bytes=len(content),
                        path=target.relative_to(root).as_posix(),
                    )
                )
                project_row.head_revision = revision
                await self._uow.session.flush()
                return row
        except IntegrityError as exc:
            raise ConflictError(
                "a concurrent save already took this revision"
            ) from exc
        finally:
            if not published:
                await anyio.to_thread.run_sync(partial(_discard, temporary))
            if manifest_temporary is not None and not manifest_published:
                await anyio.to_thread.run_sync(
                    partial(_discard, manifest_temporary)
                )

    # ------------------------------------------------------------------ helpers

    async def _workspace(self, episode_id: UUID) -> Path:
        episode = await self._uow.repository(Episode).require(episode_id)
        sources = await self._uow.repo(SourceRepository).list_for_episode(
            episode_id
        )
        return require_workspace(self._datasets_dir, episode, sources)


# ---------------------------------------------------------------------- helpers


def _validate_project(content: bytes, schema_version: int) -> None:
    """Bound and lightly validate a project; Task 12 owns full translation."""

    if not content:
        raise InvalidOperationError("the project is empty")
    if len(content) > settings.edit_max_project_bytes:
        raise PayloadTooLargeError(
            f"the project is {len(content)} bytes; the limit is "
            f"{settings.edit_max_project_bytes}"
        )
    try:
        payload = json.loads(content)
    except (UnicodeDecodeError, ValueError) as exc:
        raise InvalidOperationError("the project is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise InvalidOperationError("the project must be a JSON object")
    if not payload.get("format"):
        raise InvalidOperationError("the project is missing its 'format' field")
    stored = payload.get("schema_version")
    if stored != PROJECT_SCHEMA_VERSION:
        raise InvalidOperationError(
            f"unsupported project schema_version {stored!r}; "
            f"expected {PROJECT_SCHEMA_VERSION}"
        )
    if schema_version != stored:
        raise InvalidOperationError(
            f"schema_version {schema_version} does not match the project's "
            f"{stored}"
        )


def _require_export_name(name: str) -> None:
    """Reject anything that is not one plain file name.

    A download name may not carry a separator (either platform's), be ``.`` or
    ``..``, be absolute (POSIX or Windows, including a drive), or contain a
    control character. The caller gets the same 404 as a missing file.
    """

    unsafe = (
        not name
        or name in {".", ".."}
        or "/" in name
        or "\\" in name
        or ":" in name
        or PurePosixPath(name).is_absolute()
        or PureWindowsPath(name).is_absolute()
        or any(ord(char) < 32 or ord(char) == 127 for char in name)
    )
    if unsafe:
        raise NotFoundError("export", name)


def _read_verified(path: Path, sha256: str, revision: int) -> bytes:
    """Read and hash one revision in a worker thread; raises domain errors.

    Runs inside ``anyio.to_thread.run_sync`` so both the file read and the
    SHA-256 of up to 64 MiB stay off the event loop.
    """

    try:
        content = path.read_bytes()
    except OSError as exc:
        raise NotFoundError("edit revision", revision) from exc
    if hashlib.sha256(content).hexdigest() != sha256:
        raise InvalidOperationError(
            f"edit revision {revision} does not match its recorded sha256"
        )
    return content


def _validate_source(source: str, base_revision: int | None) -> None:
    if source not in {"worker", "web"}:
        raise InvalidOperationError(
            f"unknown edit revision source {source!r}; expected 'worker' or 'web'"
        )
    if base_revision is not None:
        if base_revision < 0:
            raise InvalidOperationError("base_revision must not be negative")
        if source == "worker":
            raise InvalidOperationError("a worker build has no base revision")


def _validate_expected_head(expected_head: int | None) -> None:
    if expected_head is not None and expected_head < 0:
        raise InvalidOperationError("expected_head must not be negative")


def _require_expected_head(expected: int | None, current: int) -> None:
    """Compare-and-set guard: None and 0 both mean "no revision yet"."""

    wanted = 0 if expected is None else expected
    if wanted == current:
        return
    if expected is None:
        raise ConflictError(
            f"the episode already has edit revisions (head {current}); "
            "pass its head revision"
        )
    raise ConflictError(
        f"the edit project head is {current}; expected {expected}"
    )


def _manifest_bytes(manifest: Mapping[str, Any] | None) -> bytes | None:
    if manifest is None:
        return None
    if not isinstance(manifest, Mapping):
        raise InvalidOperationError("the manifest must be a JSON object")
    try:
        rendered = json.dumps(
            dict(manifest), sort_keys=True, indent=2, ensure_ascii=False
        )
    except (TypeError, ValueError) as exc:
        raise InvalidOperationError(
            f"the manifest is not JSON-serializable: {exc}"
        ) from exc
    return (rendered + "\n").encode("utf-8")


def _write_temporary(target: Path, data: bytes) -> Path:
    """Write and fsync ``data`` next to ``target``; returns the temp path."""

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.parent / f".{target.name}.tmp-{uuid4().hex}"
    try:
        with temporary.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return temporary


def _publish(temporary: Path, target: Path) -> None:
    """Atomically move a finished file into place and persist the rename."""

    os.replace(temporary, target)
    fsync_directory(target.parent)


def _discard(path: Path) -> None:
    path.unlink(missing_ok=True)


__all__ = [
    "PROJECT_SCHEMA_VERSION",
    "EditProjectHead",
    "EditProjectService",
    "ProjectSource",
]
