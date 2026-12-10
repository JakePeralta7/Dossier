"""Editor capability sessions: one active session per episode per process.

The browser editor never learns a host path. A session names the canonical
project, one virtual media name per source and one per active show resource;
the token from :mod:`app.edit.token` is the capability for exactly that
episode. Sessions live in process memory (v1 has no table): a restart, an
expired token or a newer session invalidates them.

The service is transport-free. It resolves rows and files, applies the same
sidecar gate the proxy task uses before declaring media ready, and returns
plain handles; the router serves them through the shared ranged file response.
"""

from __future__ import annotations

import json
import mimetypes
import re
import secrets
from collections.abc import Awaitable, Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import BinaryIO
from uuid import UUID

import anyio

from app.config import settings
from app.core.exceptions import (
    InvalidMediaError,
    InvalidOperationError,
    NotFoundError,
    StorageError,
    StorageNotFoundError,
    TranslationError,
    UnauthorizedError,
)
from app.edit.proxy import proxy_pair_matches, proxy_pair_matches_store
from app.edit.token import mint, verify
from app.edit.translation import MediaBinding, bind_media
from app.media.probe import AudioInfo, MediaError, ProbeResult, VideoInfo, probe_async
from app.models.episode import Episode
from app.repositories.episode import SourceRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import BaseService
from app.services.edit_projects import EditProjectService
from app.services.paths import (
    is_generation_id,
    proxy_file,
    proxy_marker_key,
    proxy_media_key,
    require_workspace,
    resolve_workspace_prefix,
    scratch_workspace_path,
    source_file,
)
from app.services.resources import ResourceService
from app.services.workcache import managed_source_key
from app.storage import datasets_store_or_none, exports_store_or_none
from app.storage.base import ObjectStore

Probe = Callable[[Path | str], Awaitable[ProbeResult]]

# Virtual names are one URL path segment of plain ASCII. The stem excludes dots
# (so ``..`` can never appear) and the suffix is a validated extension.
_UNSAFE = re.compile(r"[^A-Za-z0-9_-]+")
_SUFFIX = re.compile(r"\.[a-z0-9]{1,8}")
_MAX_STEM = 48


@dataclass(frozen=True, slots=True)
class SessionMedia:
    """One source's virtual name and the files it may be served from."""

    name: str
    kind: str
    # The H.264/AAC browser proxy; None when it vanished since the session
    # (in object-store mode the bucket marker is re-resolved per request).
    proxy: Path | None
    # The master file in local/reference mode; None when the managed master
    # lives only in the bucket (Phase 4), served via master_key instead.
    master: Path | None
    master_type: str
    source_id: UUID
    # Bucket master handle (managed masters in s3 mode), resolved fresh at
    # serve time; canonical_paths spellings bind both build eras.
    master_key: str | None = None
    master_store: ObjectStore | None = field(default=None, repr=False, compare=False)
    canonical_paths: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SessionResource:
    """One active show resource under a virtual name.

    ``path`` is the canonical binding path the translation catalog keys on
    (the real blob in local mode; the recorded resources-dir path in store
    mode, where the blob itself only exists as an object). ``served_path``
    is the local file when the store is filesystem-backed, else None.
    """

    name: str
    kind: str
    resource_id: UUID
    path: Path
    media_type: str
    served_path: Path | None = None
    key: str | None = None
    store: ObjectStore | None = field(default=None, repr=False, compare=False)
    size_bytes: int | None = None
    last_modified: datetime | None = None
    # Extra canonical spellings (working-set cache path) a stored revision
    # built in s3 mode may embed for this blob.
    canonical_aliases: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class EditSession:
    """One episode's active editor session, held in process memory only.

    ``media`` and ``resources`` are what the browser may fetch; ``bindings`` is
    the immutable translation manifest built from the base revision, mapping
    each virtual media name back to its canonical item. It is never exposed to
    the browser.
    """

    episode_id: UUID
    session_id: str
    token: str
    expires_at: datetime
    base_revision: int
    media: Mapping[str, SessionMedia]
    resources: Mapping[str, SessionResource]
    bindings: Mapping[str, MediaBinding]

    @property
    def project_etag(self) -> str:
        return f'"rev-{self.base_revision}"'


@dataclass(frozen=True, slots=True)
class ServedFile:
    """A resolved allowlisted blob for the file routes.

    Discriminated like the resource handles: a local ``path``, or a store
    ``key`` resolved at authorize time (generation objects are never
    replaced under an in-flight read).
    """

    path: Path | None
    media_type: str
    key: str | None = None
    store: ObjectStore | None = field(default=None, repr=False, compare=False)
    size_bytes: int | None = None
    last_modified: datetime | None = None


@dataclass(frozen=True, slots=True)
class SessionPreparation:
    """Either a ready session or the sources whose proxy is not usable yet."""

    session: EditSession | None
    missing_source_ids: tuple[UUID, ...] = ()


class EditSessionStore:
    """The active session per episode for this process (v1 has no table).

    Every method is synchronous and awaits nothing, so one asyncio loop cannot
    interleave a read with a replacement. A multi-worker deployment would have
    one store per worker; a session is valid only where it was created, which
    the token check enforces by comparing against the stored value.
    """

    def __init__(self) -> None:
        self._sessions: dict[UUID, EditSession] = {}

    def replace(self, session: EditSession) -> None:
        """Make ``session`` the only active one for its episode."""

        self._prune()
        self._sessions[session.episode_id] = session

    def get(self, episode_id: UUID) -> EditSession | None:
        """The active unexpired session, dropping an expired one."""

        session = self._sessions.get(episode_id)
        if session is None:
            return None
        if session.expires_at <= datetime.now(UTC):
            self._sessions.pop(episode_id, None)
            return None
        return session

    def clear(self) -> None:
        """Drop every session (tests and process shutdown)."""

        self._sessions.clear()

    def _prune(self) -> None:
        now = datetime.now(UTC)
        for episode_id in [
            key for key, value in self._sessions.items() if value.expires_at <= now
        ]:
            self._sessions.pop(episode_id, None)


SESSIONS = EditSessionStore()


class EditSessionService(BaseService):
    def __init__(
        self,
        uow: UnitOfWork,
        *,
        datasets_dir: Path | None = None,
        resources_dir: Path | None = None,
        probe: Probe = probe_async,
        store: EditSessionStore | None = None,
        datasets_store: ObjectStore | None = None,
        exports_store: ObjectStore | None = None,
        resources_store: ObjectStore | None = None,
    ) -> None:
        super().__init__(uow)
        self._datasets_dir = Path(
            settings.datasets_dir if datasets_dir is None else datasets_dir
        )
        self._resources_dir = Path(
            settings.resources_dir if resources_dir is None else resources_dir
        )
        self._probe = probe
        self._store = SESSIONS if store is None else store
        # Per-root object stores threaded to children (the Phase 3 fix for
        # the Task 3 Minor): injected fakes reach EditProjectService and
        # ResourceService instead of settings-default resolution.
        self._datasets_store = datasets_store_or_none(settings, injected=datasets_store)
        self._exports_store = exports_store_or_none(settings, injected=exports_store)
        self._resources_store = resources_store

    # ----------------------------------------------------------------- prepare

    async def prepare(self, episode_id: UUID) -> SessionPreparation:
        """Create or replace the episode's session, or name the missing proxies.

        The project head must exist: there is nothing to edit otherwise, so an
        unknown episode or an episode without a stored revision is a 404. Every
        source must have a proxy that passes the same sidecar gate the proxy
        task uses; when one does not, no session is created and the caller
        enqueues ``filmcraft_proxy`` and answers 409.
        """

        projects = EditProjectService(
            self._uow,
            datasets_dir=self._datasets_dir,
            store=self._datasets_store,
            exports_store=self._exports_store,
        )
        head = await projects.head(episode_id)
        if head is None or head.revision is None:
            raise NotFoundError("edit project", episode_id)
        base_revision = head.head_revision
        # Read the verified base once, inside the read phase: the translation
        # manifest is derived from plain parsed values, never from ORM rows
        # after the transaction is released.
        _, base_content = await projects.read_revision(episode_id, base_revision)
        episode = await self._uow.repository(Episode).require(episode_id)
        show_id = episode.show_id
        sources = await self._uow.repo(SourceRepository).list_for_episode(episode_id)
        # The local workspace root is only needed to name local proxy files:
        # object-store datasets resolve it as scratch, exports-store proxies
        # need no local root at all (masters stay on the media-root FS).
        root: Path | None
        if self._datasets_store is not None:
            prefix = await resolve_workspace_prefix(
                self._datasets_store, episode, sources
            )
            root = scratch_workspace_path(self._datasets_dir, prefix)
        elif self._exports_store is not None:
            root = None
        else:
            root = require_workspace(self._datasets_dir, episode, sources)

        # Copy everything plain before releasing the read transaction: the
        # proxy gate below probes files and must not pin a pooled connection.
        source_refs: list[_SourceRef] = []
        for source in sources:
            try:
                path: Path | None = source_file(self._datasets_dir, source)
            except (InvalidMediaError, InvalidOperationError):
                path = None
            # Tier 2: a master with a bucket object is bucket-backed
            # (the API streams it; it never materializes; converted
            # reference masters included). Its canonical spelling is the
            # working-set cache path a bucket-era build embeds, with the
            # local datasets path as the other-era alias.
            bucket_key: str | None = None
            canonical: list[str] = []
            cache_path = self._cache_canonical(source.path)
            if self._datasets_store is not None:
                key = managed_source_key(source.path)
                if key is not None:
                    try:
                        bucket_head = await self._datasets_store.head(key)
                    except StorageError:
                        bucket_head = None
                    if bucket_head is not None:
                        bucket_key = key
            if bucket_key is not None:
                path = None
                canonical.append(cache_path)
                canonical.append(
                    str(self._datasets_dir.joinpath(*PurePosixPath(source.path).parts))
                )
            elif path is not None:
                canonical.append(str(path))
                if self._datasets_store is not None:
                    canonical.append(cache_path)
            source_refs.append(
                _SourceRef(
                    id=source.id,
                    kind=source.kind,
                    key=source.key,
                    path=path,
                    master_type=_content_type(
                        path if path is not None else Path(source.path)
                    ),
                    stored_path=source.path,
                    bucket_key=bucket_key,
                    canonical_paths=tuple(dict.fromkeys(canonical)),
                )
            )
        resources = await self._resource_files(show_id)
        await self._uow.end_read_transaction()

        missing = [
            ref.id
            for ref in source_refs
            if not await self._proxy_usable(episode_id, ref, root)
        ]
        if missing:
            return SessionPreparation(
                session=None, missing_source_ids=tuple(missing)
            )

        minted = mint(episode_id)
        media: dict[str, SessionMedia] = {}
        for index, ref in enumerate(source_refs):
            master = ref.path
            if master is None and ref.bucket_key is None:
                # pragma: no cover - the gate above returned 409
                raise InvalidOperationError("the source file is not readable")
            proxy: Path | None = None
            if root is not None and self._exports_store is None:
                candidate = proxy_file(root, ref.id, ".mp4")
                proxy = candidate if candidate.is_file() else None
            name = _media_name(
                minted.nonce,
                index + 1,
                ref.key,
                master if master is not None else Path(ref.stored_path),
            )
            media[name] = SessionMedia(
                name=name,
                kind=ref.kind,
                proxy=proxy,
                master=master,
                master_type=ref.master_type,
                source_id=ref.id,
                master_key=ref.bucket_key,
                master_store=self._datasets_store if ref.bucket_key else None,
                canonical_paths=ref.canonical_paths,
            )
        named_resources: dict[str, SessionResource] = {}
        # One running index across both namespaces: a source and a resource can
        # never mint the same /files/ name, whatever their stems and suffixes.
        first_resource = len(source_refs) + 1
        for index, resource_file in enumerate(resources):
            (
                resource_id,
                kind,
                filename,
                path,
                media_type,
                served_path,
                key,
                store,
                size_bytes,
                last_modified,
                canonical_aliases,
            ) = resource_file
            name = _resource_name(minted.nonce, first_resource + index, filename)
            named_resources[name] = SessionResource(
                name=name,
                kind=kind,
                resource_id=resource_id,
                path=path,
                media_type=media_type,
                served_path=served_path,
                key=key,
                store=store,
                size_bytes=size_bytes,
                last_modified=last_modified,
                canonical_aliases=canonical_aliases,
            )
        names = [*media, *named_resources]
        if len(names) != len(set(names)):  # pragma: no cover - the index guarantees it
            raise TranslationError("editor media and resource names are not unique")
        # The manifest is fixed for the session: one name per canonical media
        # item, built from the base bytes read above. Both source masters and
        # resource blobs are translatable media; when two entries share one
        # path the first (sources, then resources in list order) wins.
        catalog: dict[str, tuple[str, str]] = {}
        # Both build eras bind: every canonical spelling (working-set cache
        # path and local path) maps to the same session entry, so a revision
        # built before or after the Tier 2 flip translates identically.
        for spelling_path, bound in (
            *(
                (spelling, (name, media_entry.kind))
                for name, media_entry in media.items()
                for spelling in (
                    media_entry.canonical_paths or (str(media_entry.master),)
                )
            ),
            *(
                (spelling, (name, resource_entry.kind))
                for name, resource_entry in named_resources.items()
                for spelling in (
                    str(resource_entry.path),
                    *resource_entry.canonical_aliases,
                )
            ),
        ):
            catalog.setdefault(str(spelling_path), bound)
        bindings = bind_media(base_content, catalog)
        session = EditSession(
            episode_id=episode_id,
            session_id=minted.nonce,
            token=minted.value,
            expires_at=minted.expires_at,
            base_revision=base_revision,
            media=media,
            resources=named_resources,
            bindings=MappingProxyType(bindings),
        )
        self._store.replace(session)
        return SessionPreparation(session=session)

    # ------------------------------------------------------------------ serve

    def authorize(self, episode_id: UUID, token: str | None) -> EditSession:
        """The active session for this token, or a uniform 401.

        The token must validate on its own (MAC, episode, expiry) *and* be the
        one the store holds for the episode: a newer session, a restart and an
        expiry all fail closed. The failure never distinguishes those cases,
        and never mentions a file.
        """

        if token is None:
            raise _unauthorized()
        # Checks the MAC (constant-time), the episode binding and the expiry
        # even if the store still holds an entry.
        verify(token, episode_id=episode_id)
        session = self._store.get(episode_id)
        if session is None:
            raise _unauthorized()
        # Compare as bytes: compare_digest is constant-time and never raises on
        # a non-ASCII client value the way the str form would.
        if not secrets.compare_digest(
            session.token.encode("utf-8"), token.encode("utf-8")
        ):
            raise _unauthorized()
        return session

    async def media(
        self, episode_id: UUID, name: str, *, token: str | None
    ) -> ServedFile:
        """One allowlisted media blob: the proxy when present, else the master.

        In exports-store mode the proxy generation is resolved through its
        bucket marker at authorize time, so a marker flip never replaces
        bytes under an in-flight read; masters still come from the FS.
        """

        session = self.authorize(episode_id, token)
        entry = session.media.get(name)
        if entry is None:
            raise NotFoundError("edit media", name)
        if self._exports_store is not None:
            served = await self._proxy_from_store(episode_id, entry)
            if served is not None:
                return served
        elif entry.proxy is not None and entry.proxy.is_file():
            return ServedFile(path=entry.proxy, media_type="video/mp4")
        if entry.master_key is not None and entry.master_store is not None:
            # Tier 2 master fallback: stream the bucket master (no cache in
            # the API), resolved fresh at authorize time like the proxies.
            try:
                head = await entry.master_store.head(entry.master_key)
            except StorageNotFoundError:
                head = None
            if head is None:
                raise NotFoundError("edit media", name)
            return ServedFile(
                path=None,
                media_type=entry.master_type,
                key=entry.master_key,
                store=entry.master_store,
                size_bytes=head.size_bytes,
                last_modified=head.last_modified,
            )
        if entry.master is None or not entry.master.is_file():
            raise NotFoundError("edit media", name)
        return ServedFile(path=entry.master, media_type=entry.master_type)

    async def _export_proxy_marker(
        self, episode_id: UUID, source_id: UUID
    ) -> dict[str, object] | None:
        """The bucket proxy sidecar document, or None when absent/malformed."""

        store = self._exports_store
        assert store is not None  # narrowed by callers
        try:
            streamed = await store.get_stream(
                proxy_marker_key(episode_id, source_id)
            )
        except StorageNotFoundError:
            return None
        try:
            raw = await anyio.to_thread.run_sync(
                partial(_read_limited, streamed.stream, 1024 * 1024)
            )
        finally:
            with anyio.CancelScope(shield=True), suppress(Exception):
                await anyio.to_thread.run_sync(streamed.stream.close)
        try:
            marker = json.loads(raw)
        except ValueError:
            return None
        return marker if isinstance(marker, dict) else None

    async def _proxy_from_store(
        self, episode_id: UUID, entry: SessionMedia
    ) -> ServedFile | None:
        """The bucket proxy generation behind the marker, or None (master)."""

        store = self._exports_store
        assert store is not None  # narrowed by media()
        marker = await self._export_proxy_marker(episode_id, entry.source_id)
        if marker is None:
            return None
        generation = marker.get("generation")
        if not is_generation_id(generation):
            return None
        assert isinstance(generation, str)
        key = proxy_media_key(episode_id, entry.source_id, generation)
        try:
            head = await store.head(key)
        except StorageNotFoundError:
            head = None
        if head is None:
            return None
        return ServedFile(
            path=None,
            media_type="video/mp4",
            key=key,
            store=store,
            size_bytes=head.size_bytes,
            last_modified=head.last_modified,
        )

    async def resource(
        self, episode_id: UUID, name: str, *, token: str | None
    ) -> ServedFile:
        """One allowlisted active resource blob (store-resolved when applicable)."""

        session = self.authorize(episode_id, token)
        entry = session.resources.get(name)
        if entry is None:
            raise NotFoundError("edit resource", name)
        if entry.store is not None and entry.key is not None:
            try:
                head = await entry.store.head(entry.key)
            except StorageNotFoundError:
                head = None
            if head is None:
                raise NotFoundError("edit resource", name)
            return ServedFile(
                path=entry.served_path,
                media_type=entry.media_type,
                key=entry.key,
                store=entry.store,
                size_bytes=head.size_bytes,
                last_modified=head.last_modified,
            )
        if not entry.path.is_file():
            raise NotFoundError("edit resource", name)
        return ServedFile(path=entry.path, media_type=entry.media_type)

    # ----------------------------------------------------------------- helpers

    def _cache_canonical(self, stored_path: str) -> str:
        """The working-set cache spelling of a managed source path."""

        key = managed_source_key(stored_path)
        if key is None:
            return str(
                settings.storage_cache_dir.joinpath(
                    *PurePosixPath(stored_path).parts
                )
            )
        return str(
            settings.storage_cache_dir.joinpath(*PurePosixPath(key).parts)
        )

    async def _proxy_usable(
        self, episode_id: UUID, ref: _SourceRef, root: Path | None
    ) -> bool:
        """The Task 15 gate for one source's proxy pair, without a DB row."""

        if ref.path is None:
            # Tier 2: a bucket-backed master is never probed in the API (no
            # cache mount); the gate reconstructs the source facts from the
            # proxy sidecar and freshly probes the proxy bytes instead.
            if ref.bucket_key is not None:
                return await self._proxy_usable_bucket(episode_id, ref, root)
            return False
        try:
            source_probe = await self._probe(ref.path)
        except MediaError:
            return False
        store = self._exports_store
        if store is not None:
            return await proxy_pair_matches_store(
                self._probe,
                store=store,
                marker_key=proxy_marker_key(episode_id, ref.id),
                media_key_for_generation=lambda generation: proxy_media_key(
                    episode_id, ref.id, generation
                ),
                source_probe=source_probe,
                source_id=ref.id,
                max_width=settings.proxy_max_width,
            )
        assert root is not None  # local mode resolved the workspace above
        return await proxy_pair_matches(
            self._probe,
            source_probe=source_probe,
            target=proxy_file(root, ref.id, ".mp4"),
            sidecar=proxy_file(root, ref.id, ".json"),
            source_id=ref.id,
            max_width=settings.proxy_max_width,
        )

    async def _proxy_usable_bucket(
        self, episode_id: UUID, ref: _SourceRef, root: Path | None
    ) -> bool:
        """The proxy gate for a bucket-backed master (no master probe here).

        The proxy bytes are freshly probed (store temp or local file) and
        gated against the source facts the sidecar recorded at encode time;
        the master itself is immutable and digest-verified at ingest, so
        the recorded facts cannot drift from it without the sidecar saying
        so. Any missing/malformed piece is simply "not usable" (409 path).
        """

        if self._exports_store is not None:
            marker = await self._export_proxy_marker(episode_id, ref.id)
            if marker is None:
                return False
            source_probe = _probe_from_facts(marker.get("source"))
            if source_probe is None:
                return False
            return await proxy_pair_matches_store(
                self._probe,
                store=self._exports_store,
                marker_key=proxy_marker_key(episode_id, ref.id),
                media_key_for_generation=lambda generation: proxy_media_key(
                    episode_id, ref.id, generation
                ),
                source_probe=source_probe,
                source_id=ref.id,
                max_width=settings.proxy_max_width,
            )
        if root is None:
            return False
        sidecar = proxy_file(root, ref.id, ".json")
        try:
            document = await anyio.to_thread.run_sync(
                partial(_read_json_file, sidecar)
            )
        except (OSError, ValueError):
            return False
        if not isinstance(document, dict):
            return False
        source_probe = _probe_from_facts(document.get("source"))
        if source_probe is None:
            return False
        return await proxy_pair_matches(
            self._probe,
            source_probe=source_probe,
            target=proxy_file(root, ref.id, ".mp4"),
            sidecar=sidecar,
            source_id=ref.id,
            max_width=settings.proxy_max_width,
        )

    async def _resource_files(
        self, show_id: UUID
    ) -> list[
        tuple[
            UUID,
            str,
            str,
            Path,
            str,
            Path | None,
            str | None,
            ObjectStore | None,
            int | None,
            datetime | None,
            tuple[str, ...],
        ]
    ]:
        """Every active resource with a readable blob, as plain values.

        Object-store blobs keep their canonical binding path
        (``resources_dir/<storage_path>`` - the string a canonical project
        recorded) plus the store handle the resource route streams through,
        closing the Phase 1 editor-session omission.
        """

        service = ResourceService(
            self._uow,
            resources_dir=self._resources_dir,
            store=self._resources_store,
        )
        listed = await service.list(
            show_id, limit=settings.resources_max_per_show
        )
        files: list[
            tuple[
                UUID,
                str,
                str,
                Path,
                str,
                Path | None,
                str | None,
                ObjectStore | None,
                int | None,
                datetime | None,
                tuple[str, ...],
            ]
        ] = []
        for row in listed.items:
            try:
                handle = await service.resolve_file(show_id, row.id)
            except (InvalidOperationError, NotFoundError):
                # A row whose blob is gone or unresolvable simply has no
                # session URL; the file route would 404 for it anyway.
                continue
            aliases: tuple[str, ...] = ()
            if handle.path is not None:
                canonical = handle.path
                served_path: Path | None = handle.path
            elif handle.key is not None:
                canonical = self._resources_dir.joinpath(
                    *PurePosixPath(handle.key).parts
                )
                served_path = None
                # A Tier 2 build embeds the working-set cache spelling.
                aliases = (
                    str(
                        settings.storage_cache_dir.joinpath(
                            "resources", *PurePosixPath(handle.key).parts
                        )
                    ),
                )
            else:  # pragma: no cover - resolve_file always carries one
                continue
            files.append(
                (
                    row.id,
                    row.kind,
                    row.filename,
                    canonical,
                    handle.mime,
                    served_path,
                    handle.key,
                    handle.store,
                    handle.size_bytes,
                    handle.last_modified,
                    aliases,
                )
            )
        return files


@dataclass(frozen=True, slots=True)
class _SourceRef:
    """The plain source fields a probe needs after the read transaction."""

    id: UUID
    kind: str
    key: str
    path: Path | None
    master_type: str
    # Tier 2 additions: the stored source path, its bucket key when the
    # managed master lives in the bucket, and every canonical spelling a
    # stored revision may embed for it (cache path and local path).
    stored_path: str = ""
    bucket_key: str | None = None
    canonical_paths: tuple[str, ...] = ()


def _read_json_file(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def _fact_int(value: object) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, (int, float)):
        return int(value)
    return 0


def _fact_float(value: object) -> float:
    if isinstance(value, bool):
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    return 0.0


def _probe_from_facts(facts: object) -> ProbeResult | None:
    """A probe reconstructed from a proxy sidecar's recorded source facts."""

    if not isinstance(facts, Mapping):
        return None
    video_raw = facts.get("video")
    audio_raw = facts.get("audio")
    if video_raw is not None and not isinstance(video_raw, Mapping):
        return None
    if audio_raw is not None and not isinstance(audio_raw, Mapping):
        return None
    video = None
    if isinstance(video_raw, Mapping):
        video = VideoInfo(
            index=0,
            codec=str(video_raw.get("codec") or "unknown"),
            width=_fact_int(video_raw.get("width")),
            height=_fact_int(video_raw.get("height")),
            fps=_fact_float(video_raw.get("fps")),
            start_s=_fact_float(video_raw.get("start_s")),
            pix_fmt=str(video_raw.get("pix_fmt") or ""),
        )
    audio = None
    if isinstance(audio_raw, Mapping):
        audio = AudioInfo(
            index=1,
            codec=str(audio_raw.get("codec") or "unknown"),
            sample_rate=_fact_int(audio_raw.get("sample_rate")),
            channels=_fact_int(audio_raw.get("channels")),
            start_s=_fact_float(audio_raw.get("start_s")),
        )
    return ProbeResult(
        path=Path("source"),
        format_name=str(facts.get("format") or ""),
        duration_s=_fact_float(facts.get("duration_s")),
        size_bytes=0,
        video=video,
        audio=audio,
    )


def _media_name(session_id: str, number: int, key: str, master: Path) -> str:
    """``ds-<session>-<n>-<safe>``: stable for the session, no host path."""

    return (
        f"ds-{session_id}-{number}-"
        f"{_safe_stem(key, fallback='media')}{_safe_suffix(master)}"
    )


def _resource_name(session_id: str, number: int, filename: str) -> str:
    """One virtual resource name derived from the display filename only."""

    path = Path(filename)
    return (
        f"ds-{session_id}-{number}-"
        f"{_safe_stem(path.stem, fallback='resource')}{_safe_suffix(path)}"
    )


def _safe_stem(text: str, *, fallback: str) -> str:
    """A dot-free ASCII stem: no separator, ``..``, drive or control char."""

    cleaned = _UNSAFE.sub("-", text).strip("-_")[:_MAX_STEM].strip("-_")
    return cleaned or fallback


def _safe_suffix(path: Path) -> str:
    """The lowercase extension when it is short and plain, else nothing."""

    suffix = path.suffix.lower()
    return suffix if _SUFFIX.fullmatch(suffix) else ""


def _content_type(path: Path) -> str:
    """The master's media type, guessed from its extension only."""

    return mimetypes.guess_type(path.name)[0] or "application/octet-stream"


def _read_limited(stream: BinaryIO, limit: int) -> bytes:
    """Read at most ``limit`` bytes (worker thread); a longer object fails JSON."""

    chunks: list[bytes] = []
    remaining = limit + 1
    while remaining > 0:
        chunk = stream.read(min(64 * 1024, remaining))
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _unauthorized() -> UnauthorizedError:
    return UnauthorizedError("the edit token is missing, invalid or expired")


__all__ = [
    "SESSIONS",
    "EditSession",
    "EditSessionService",
    "EditSessionStore",
    "ServedFile",
    "SessionMedia",
    "SessionPreparation",
    "SessionResource",
]
