"""Browser project translation for one editor session.

The router is transport only: this service authorizes the capability, pins the
session's base revision, translates it in :mod:`app.edit.translation` and, for a
save, translates the browser bytes back before the canonical store. A session
whose base moved is a 409 on both directions: a browser copy of an old base is
never edited or saved silently, and the client re-opens a session.

No host path ever leaves this module: errors name the failure, never a file.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from uuid import UUID

from app.config import settings
from app.core.exceptions import (
    ConflictError,
    NotFoundError,
    PayloadTooLargeError,
    TranslationError,
)
from app.edit.translation import forward_project, reverse_project
from app.models.edit_project import EditProjectRevision
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import BaseService
from app.services.edit_projects import PROJECT_SCHEMA_VERSION, EditProjectService
from app.services.edit_sessions import (
    SESSIONS,
    EditSession,
    EditSessionService,
    EditSessionStore,
)
from app.storage import datasets_store
from app.storage.base import ObjectStore

ProjectTranslator = Callable[..., bytes]
"""One pure translation of canonical bytes plus session bindings."""


class EditTranslationService(BaseService):
    """The browser GET/PUT project mode of one editor session."""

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
        # Threaded to both children (Phase 3): an injected datasets store
        # reaches the project reads/stores instead of settings resolution.
        resolved = datasets_store(settings, injected=object_store)
        self._sessions = EditSessionService(
            uow,
            datasets_dir=self._datasets_dir,
            resources_dir=self._resources_dir,
            store=self._store,
            datasets_store=resolved,
            exports_store=resolved,
            resources_store=resolved,
        )
        self._projects = EditProjectService(
            uow, store=resolved, exports_store=resolved
        )

    # -------------------------------------------------------------- browser GET

    async def session_project(
        self,
        episode_id: UUID,
        *,
        token: str | None,
        translate: ProjectTranslator = forward_project,
    ) -> tuple[EditSession, bytes]:
        """The session and its verified base, translated by ``translate``.

        One home for the guards every translated project shares: the capability
        is authorized, the base is pinned (a moved head is a 409, so no client
        ever edits a stale copy), the result is capped, and bytes that would
        carry the token are refused. ``translate`` is a pure function of the
        canonical bytes and the session bindings - the browser project and the
        desktop bundle differ only in it.
        """

        session = self._sessions.authorize(episode_id, token)
        canonical = await self._pinned_base(episode_id, session)
        content = translate(
            canonical, session.bindings, host_roots=self._host_roots()
        )
        if len(content) > settings.edit_max_project_bytes:
            raise PayloadTooLargeError(
                "the translated project exceeds the size limit"
            )
        if session.token and session.token.encode("ascii", "ignore") in content:
            raise TranslationError(
                "the translated project would carry the editor token"
            )
        return session, content

    async def browser_project(
        self, episode_id: UUID, *, token: str | None
    ) -> tuple[int, bytes]:
        """The translated project bytes plus the base revision they belong to."""

        session, content = await self.session_project(episode_id, token=token)
        return session.base_revision, content

    # -------------------------------------------------------------- browser PUT

    async def save_browser_project(
        self,
        episode_id: UUID,
        *,
        token: str | None,
        content: bytes,
        base_revision: int | None,
    ) -> EditProjectRevision:
        """Reverse-translate a browser save and store it as a web revision.

        ``base_revision`` is the client's ``If-Match``: it must be exactly the
        session base, so a save from another session or a stale head is a 409
        before any translation or write. The canonical store repeats the
        compare-and-set under its row lock.
        """

        session = self._sessions.authorize(episode_id, token)
        if base_revision != session.base_revision:
            raise ConflictError(
                "the editor session base revision is stale; open a new session"
            )
        canonical = await self._pinned_base(episode_id, session)
        translated = reverse_project(
            content, session.bindings, canonical, host_roots=self._host_roots()
        )
        if len(translated) > settings.edit_max_project_bytes:
            raise PayloadTooLargeError("the canonical project exceeds the size limit")
        return await self._projects.store(
            episode_id,
            content=translated,
            source="web",
            base_revision=session.base_revision,
            schema_version=PROJECT_SCHEMA_VERSION,
            expected_head=session.base_revision,
        )

    # ----------------------------------------------------------------- helpers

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
        """Spellings of the storage roots the forward scan must never return."""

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


__all__ = ["EditTranslationService"]
