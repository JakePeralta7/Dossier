"""The downloadable desktop editing bundle for one editor session.

The bundle is the head project plus the files the session serves for it, laid
out so the official desktop build opens it straight from the extracted folder:
the project at the archive root, and every file under ``files/`` with its
session virtual name. The project embeds those names relative, because a
desktop build opens a stored relative path from the project file's own folder;
see :func:`app.edit.translation.desktop_project`.

Only what the project opens is bundled: the media its items bind (one physical
master per file) plus every active show resource, which the session also
serves. Unreferenced masters are deliberately left out - they are multi-GB
files the project never reads.

Nothing is staged: the route streams the project bytes and then each stored
object through :mod:`app.services.edit_bundle_zip`, so a ~30 GiB bundle never
exists on the server's disk or in memory. The plan costs one HEAD per file,
which is also how the JSON route states the size before the download starts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from uuid import UUID

from app.config import settings
from app.core.exceptions import (
    ConflictError,
    NotFoundError,
    PayloadTooLargeError,
    StorageNotFoundError,
    TranslationError,
)
from app.edit.translation import desktop_project
from app.media.storage import slugify
from app.models.episode import Episode
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import BaseService
from app.services.edit_bundle_zip import ZipEntry
from app.services.edit_projects import EditProjectService
from app.services.edit_sessions import (
    SESSIONS,
    EditSession,
    EditSessionService,
    EditSessionStore,
)
from app.storage import datasets_store
from app.storage.base import ObjectStore

BUNDLE_FILES_FOLDER = "files"
"""The archive folder the project's relative media paths point into."""


@dataclass(frozen=True, slots=True)
class BundlePlan:
    """What one bundle download will send, resolved before the first byte."""

    archive_name: str
    project_name: str
    project_bytes: bytes = field(repr=False)
    entries: tuple[ZipEntry, ...]
    size_bytes: int


class EditBundleService(BaseService):
    """Build the desktop bundle plan for one editor session."""

    def __init__(
        self,
        uow: UnitOfWork,
        *,
        datasets_dir: Path | None = None,
        resources_dir: Path | None = None,
        exports_dir: Path | None = None,
        store: EditSessionStore | None = None,
        object_store: ObjectStore | None = None,
    ) -> None:
        super().__init__(uow)
        self._datasets_dir = Path(
            settings.datasets_dir if datasets_dir is None else datasets_dir
        )
        self._resources_dir = Path(
            settings.resources_dir if resources_dir is None else resources_dir
        )
        self._exports_dir = Path(
            settings.exports_dir if exports_dir is None else exports_dir
        )
        self._store = SESSIONS if store is None else store
        resolved = datasets_store(settings, injected=object_store)
        # Only the capability check is needed from the session service, and
        # only the project read from the project service: the files themselves
        # are read through the store handles the session already resolved.
        self._sessions = EditSessionService(
            uow,
            datasets_dir=self._datasets_dir,
            resources_dir=self._resources_dir,
            store=self._store,
            datasets_store=object_store,
        )
        self._projects = EditProjectService(uow, store=resolved)

    async def plan(self, episode_id: UUID, *, token: str | None) -> BundlePlan:
        """Resolve the exact bundle for this session, or raise before streaming.

        The session's base is pinned: a head that moved since the session
        opened is a 409, so the archive never mixes an old project with a new
        session's names. Every file is HEADed here, so a master that is gone is
        the project's 404 envelope instead of a truncated download.
        """

        session = self._sessions.authorize(episode_id, token)
        title = await self._episode_title(episode_id)
        canonical = await self._pinned_base(episode_id, session)
        project = desktop_project(
            canonical, session.bindings, host_roots=self._host_roots()
        )
        if len(project) > settings.edit_max_project_bytes:
            raise PayloadTooLargeError("the desktop project exceeds the size limit")
        if session.token and session.token.encode("ascii", "ignore") in project:
            raise TranslationError("the desktop project would carry the editor token")
        await self._uow.end_read_transaction()
        entries = await self._entries(session)
        revision = session.base_revision
        slug = slugify(title, fallback="episode")
        return BundlePlan(
            archive_name=f"{slug}-r{revision}-desktop.zip",
            project_name=f"{slug}-r{revision}.fcproj",
            project_bytes=project,
            entries=entries,
            size_bytes=len(project) + sum(entry.size_bytes for entry in entries),
        )

    # ----------------------------------------------------------------- helpers

    async def _entries(self, session: EditSession) -> tuple[ZipEntry, ...]:
        """Every file the bundle carries, HEADed for its exact size.

        The bound media come first, in the project's item order; then every
        active resource the session serves but the project does not reference
        as media (fonts, logos), which the operator may still want beside the
        project. Every name is the session's virtual name, so the archive
        layout and the project agree by construction.
        """

        entries: list[ZipEntry] = []
        for name in session.bindings:
            media = session.media.get(name)
            if media is not None:
                entries.append(await _entry(name, media.master_store, media.master_key))
                continue
            resource = session.resources.get(name)
            if resource is None or resource.store is None or resource.key is None:
                raise NotFoundError("edit bundle", name)
            entries.append(await _entry(name, resource.store, resource.key))
        bound = set(session.bindings)
        for name, resource in session.resources.items():
            if name in bound or resource.store is None or resource.key is None:
                continue
            entries.append(await _entry(name, resource.store, resource.key))
        return tuple(entries)

    async def _episode_title(self, episode_id: UUID) -> str:
        """The episode title, read before the transaction is released."""

        episode = await self._uow.repository(Episode).require(episode_id)
        return episode.title

    async def _pinned_base(self, episode_id: UUID, session: EditSession) -> bytes:
        """The verified bytes of the session base, or a 409 when it is stale."""

        head = await self._projects.head(episode_id)
        if head is None or head.revision is None:
            raise NotFoundError("edit project", episode_id)
        if head.head_revision != session.base_revision:
            raise ConflictError(
                "the edit project moved since this editor session was opened; "
                "open a new session"
            )
        return await self._projects.read(episode_id, session.base_revision)

    def _host_roots(self) -> tuple[str, ...]:
        """Spellings of the storage roots the translation must never return."""

        roots: set[str] = set()
        for path in (
            self._datasets_dir,
            self._resources_dir,
            self._exports_dir,
            settings.storage_cache_dir,
        ):
            roots.add(str(path))
            roots.add(path.as_posix())
        return tuple(sorted(roots))


async def _entry(name: str, store: ObjectStore, key: str) -> ZipEntry:
    """One stored object as an archive entry, refused when it is gone."""

    try:
        head = await store.head(key)
    except StorageNotFoundError:
        head = None
    if head is None:
        raise NotFoundError("edit bundle", name)
    return ZipEntry(
        path=f"{BUNDLE_FILES_FOLDER}/{name}",
        size_bytes=head.size_bytes,
        store=store,
        key=key,
    )


__all__ = ["BUNDLE_FILES_FOLDER", "BundlePlan", "EditBundleService"]
