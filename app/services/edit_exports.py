"""FilmCraft render, export and proxy use cases for one episode.

Transport-free: the ``edit`` queue tasks call these methods and the API only
downloads what they publish. Every method resolves the episode workspace and
the exact stored revision, releases the read transaction, then lets a long CLI
or ffmpeg run happen off the event loop while the revision stays untouched.

Outputs are staged beside their target, validated (PNG header, ``ffprobe``,
sidecar gate) and published with ``os.replace``; a failure or cancellation
removes the staging and publishes nothing. Errors are domain errors carrying
file names and counts only, never a host path.

Object-store mode (``storage_backend_exports=s3``, Phase 3) keeps the render
and encode on local scratch - FilmCraft and ffmpeg need seekable files -
then publishes marker-last behind ``storage_backend_exports``:

* media bytes are PUT to a unique generation key
  (``exports/<episode>/<revision>/generations/<gen>/<name>``);
* the sidecar JSON is PUT at the final key **last**, carrying the
  generation id, and is the publish marker: readers resolve only through
  it, so media without a sidecar is invisible (404) in both modes.

Export no-overwrite arbitration (the invented arbiter, used while the real
endpoint's conditional PUT is UNVERIFIED - ``put_conditional`` raises
``StorageUnsupportedError`` on S3): the media is staged to its generation
key outside any transaction, then a short transaction takes the episode's
edit-project row lock (``lock_head``), HEADs the final marker key inside
the transaction (present = conflict, the loser deletes its generation
object shielded and never touches the marker), PUTs the marker, and
commits. When a backend *does* verify conditional PUT
(``capabilities.conditional_put``), the marker PUT is conditional instead
and no transaction is needed. Proxies use the same generation+marker
shape with replace semantics: the unconditional marker PUT flips the
generation a reader resolves, and the previous generation object is left
behind for in-flight readers and the listing GC phase.
"""

from __future__ import annotations

import io
import json
import os
import shutil
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Protocol
from uuid import UUID, uuid4

import anyio

from app.config import settings
from app.core.exceptions import (
    ConflictError,
    InvalidMediaError,
    InvalidOperationError,
    NotFoundError,
    StorageAlreadyExistsError,
    StorageError,
)
from app.core.redact import redact_paths
from app.edit import proxy as proxy_edit
from app.edit.errors import FilmCraftError
from app.edit.export import (
    ExportError,
    ExportRunner,
    Probe,
    SequenceFacts,
    read_sequence,
    run_export,
    validate_export,
)
from app.edit.inputs import utc_now
from app.edit.proxy import proxy_pair_matches, proxy_pair_matches_store
from app.edit.qc import QcError, StillRunner
from app.edit.render import RenderedStill, default_times, render_frames, requested_times
from app.edit.runner import FilmCraftRunner
from app.media.probe import MediaError, ProbeResult, probe_async
from app.media.storage import safe_relative_path, sha256_file_async, slugify
from app.models.episode import Episode
from app.models.source import Source
from app.repositories.edit_project import EditProjectRepository
from app.repositories.episode import SourceRepository
from app.repositories.resource import ResourceRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import BaseService
from app.services.edit_projects import EditProjectService
from app.services.exporting import fsync_directory, fsync_file, publish_directory
from app.services.paths import (
    edit_dir,
    export_marker_key,
    export_media_key,
    job_dir,
    proxy_file,
    proxy_marker_key,
    proxy_media_key,
    qc_current_key,
    qc_dir,
    qc_file_key,
    qc_manifest_key,
    require_workspace,
    resolve_workspace_prefix,
    scratch_workspace_path,
)
from app.services.workcache import (
    pin_resources,
    pin_sources,
    working_set_cache,
)
from app.storage import (
    datasets_store_or_none,
    exports_store_or_none,
    put_stream_file,
    resources_store_or_none,
)
from app.storage.base import ObjectStore
from app.storage.cache import WorkingSetCache

Progress = Callable[[float, str], Awaitable[None]]

# A deliverable name is one component with a media extension; the sidecar is
# ``<name>.json`` and must never be requested as the export itself.
_EXPORT_SUFFIXES = frozenset({".mp4", ".mov", ".m4v"})
_MAX_NAME_LENGTH = 128


class FilmCraftTaskRunner(ExportRunner, StillRunner, Protocol):
    """The runner surface render and export share (real or fake)."""


@dataclass(frozen=True, slots=True)
class ExportOutcome:
    """What one published export records about itself."""

    revision: int
    name: str
    sha256: str
    size_bytes: int
    duration_s: float
    width: int
    height: int
    fps: float
    video_codec: str
    audio_codec: str | None


@dataclass(frozen=True, slots=True)
class RenderOutcome:
    """One published still set: the workspace-relative directory and stills."""

    revision: int
    directory: str
    stills: tuple[RenderedStill, ...]
    # Object-store mode: the published generation id (directory is the
    # logical workspace-relative name in both modes).
    generation: str | None = None


@dataclass(frozen=True, slots=True)
class ProxyItem:
    """One source's proxy result (no host path)."""

    source_id: UUID
    reused: bool


@dataclass(frozen=True, slots=True)
class ProxyOutcome:
    """Every proxy considered in one run."""

    items: tuple[ProxyItem, ...]

    @property
    def generated(self) -> int:
        return sum(1 for item in self.items if not item.reused)

    @property
    def reused(self) -> int:
        return sum(1 for item in self.items if item.reused)


@dataclass(frozen=True, slots=True)
class _SourceRef:
    """The plain source fields a long encode needs after the read phase."""

    id: UUID
    key: str
    path: str
    root: str
    sha256: str = ""

    @classmethod
    def of(cls, source: Source) -> _SourceRef:
        return cls(
            id=source.id,
            key=source.key,
            path=source.path,
            root=source.root,
            sha256=source.sha256 or "",
        )


@dataclass(frozen=True, slots=True)
class _ResourceRef:
    """The plain resource fields a revision's media pin set needs."""

    id: UUID
    storage_path: str
    sha256: str
    archived: bool = False


@dataclass(frozen=True, slots=True)
class _Revision:
    """A verified stored revision plus the facts its export needs."""

    root: Path
    title: str
    content: bytes
    facts: SequenceFacts
    sha256: str
    # The datasets workspace prefix in object-store mode (QC stills publish
    # under it); None in local mode.
    prefix: str | None = None
    # Phase 4 pin set: every episode source and show resource the stored
    # revision may reference, resolved before the CLI opens it.
    source_refs: tuple[_SourceRef, ...] = ()
    resource_refs: tuple[_ResourceRef, ...] = ()


class EditExportService(BaseService):
    def __init__(
        self,
        uow: UnitOfWork,
        *,
        datasets_dir: Path | None = None,
        exports_dir: Path | None = None,
        resources_dir: Path | None = None,
        runner: FilmCraftTaskRunner | None = None,
        ffmpeg_runner: proxy_edit.ProcessRunner | None = None,
        probe: Probe = probe_async,
        store: ObjectStore | None = None,
        exports_store: ObjectStore | None = None,
        resources_store: ObjectStore | None = None,
        cache: WorkingSetCache | None = None,
    ) -> None:
        super().__init__(uow)
        self._datasets_dir = Path(
            settings.datasets_dir if datasets_dir is None else datasets_dir
        )
        self._exports_dir = Path(
            settings.exports_dir if exports_dir is None else exports_dir
        )
        self._resources_dir = Path(
            settings.resources_dir if resources_dir is None else resources_dir
        )
        self._runner = runner
        self._ffmpeg_runner = ffmpeg_runner
        self._probe = probe
        # The datasets twin (revision reads, QC stills) forwarded to every
        # EditProjectService child, and the deliverables twin (exports,
        # proxies) this service publishes through. None keeps local mode.
        self._store = datasets_store_or_none(settings, injected=store)
        self._exports_store = exports_store_or_none(settings, injected=exports_store)
        self._resources_store = resources_store_or_none(
            settings, injected=resources_store
        )
        # Stored revisions embed cache paths for bucket masters/resources;
        # render/export re-materialize that pin set before opening them.
        self._cache = working_set_cache(
            self._store or self._resources_store, cache
        )

    # ------------------------------------------------------------------ render

    async def render(
        self,
        episode_id: UUID,
        revision: int,
        *,
        seconds: Sequence[float] | None = None,
        name: str | None = None,
        job_id: UUID | None = None,
        progress: Progress | None = None,
    ) -> RenderOutcome:
        """Render validated QC stills of one stored revision.

        ``seconds`` picks the frames; without it, one still per (sampled) cut
        boundary plus evenly spaced frames are rendered. ``name`` labels the
        published set (``qc/<revision>/<name>/``, default ``render``), so a
        re-render replaces only its own set and never the build's QC gate
        stills. The revision is opened read-only and never mutated.
        """

        await _report(progress, 0.02, "loading the stored revision")
        stored = await self._revision(episode_id, revision)
        label = "render" if name is None else _require_component(name)
        try:
            times = (
                default_times(stored.facts, max_stills=settings.render_max_stills)
                if seconds is None
                else requested_times(
                    seconds, stored.facts, max_stills=settings.render_max_stills
                )
            )
        except ValueError as exc:
            raise InvalidOperationError(f"invalid render times: {exc}") from exc

        staging = edit_dir(stored.root) / ".staging" / f"{uuid4().hex}.fcproj"
        target = qc_dir(stored.root, revision) / label
        temporary = qc_dir(stored.root, revision) / f".tmp-{uuid4().hex}"
        log_path = (
            job_dir(stored.root, job_id) / "filmcraft.log" if job_id else None
        )
        pinned = await self._pin_revision_media(stored)
        try:
            await anyio.to_thread.run_sync(
                partial(_stage_project, staging, stored.content)
            )
            runner = self._runner or FilmCraftRunner(settings.filmcraft_cli_path)
            await _report(progress, 0.10, f"rendering {len(times)} still(s)")
            try:
                rendered = await render_frames(
                    runner,
                    project=staging,
                    times=times,
                    directory=temporary,
                    timeout_s=settings.render_still_timeout_s,
                    log_path=log_path,
                )
            except QcError as exc:
                raise InvalidOperationError(
                    f"the FilmCraft render failed: {exc}"
                ) from exc
            except FilmCraftError as exc:
                raise InvalidOperationError("the FilmCraft render failed") from exc
            await _report(progress, 0.90, "publishing the stills")
            directory = target.relative_to(stored.root).as_posix()
            generation: str | None = None
            if self._store is not None and stored.prefix is not None:
                generation = await publish_qc_stills_to_store(
                    self._store,
                    stored.prefix,
                    revision,
                    label,
                    temporary,
                    stills=rendered.stills,
                )
            else:
                await anyio.to_thread.run_sync(
                    partial(publish_directory, temporary, target)
                )
            await _report(progress, 1.0, "stills published")
            return RenderOutcome(
                revision=revision,
                directory=directory,
                stills=rendered.stills,
                generation=generation,
            )
        finally:
            await _cleanup(staging, temporary)
            await self._release_pins(pinned)

    # ------------------------------------------------------------------ export

    async def export(
        self,
        episode_id: UUID,
        revision: int,
        *,
        name: str | None = None,
        job_id: UUID | None = None,
        progress: Progress | None = None,
    ) -> ExportOutcome:
        """Render one stored revision into ``exports_dir`` and publish it.

        The default name is ``<episode-slug>-<revision>.mp4``. An existing
        export (or its sidecar) of the same name is never overwritten: v1 has
        no replace, so a collision is a conflict. The file is written to a
        sibling temporary, probed, and only then moved into place with its
        JSON manifest.
        """

        await _report(progress, 0.02, "loading the stored revision")
        stored = await self._revision(episode_id, revision)
        chosen = (
            _default_export_name(stored.title, revision) if name is None else name
        )
        _require_export_name(chosen)

        directory = self._exports_dir / str(episode_id) / str(revision)
        target = directory / chosen
        sidecar = directory / f"{chosen}.json"
        staging = edit_dir(stored.root) / ".staging" / f"{uuid4().hex}.fcproj"
        # Keep the media extension: FilmCraft chooses its muxer from the suffix.
        temporary = directory / f".{target.stem}.tmp-{uuid4().hex}{target.suffix}"
        log_path = (
            job_dir(stored.root, job_id) / "filmcraft.log" if job_id else None
        )
        pinned = await self._pin_revision_media(stored)
        try:
            if self._exports_store is not None:
                # Fast-fail on an existing marker, then stage on local
                # scratch: the temp media file lives beside the staged
                # project, never under the exports root (see module doc).
                if (
                    await self._exports_store.head(
                        export_marker_key(episode_id, revision, chosen)
                    )
                    is not None
                ):
                    raise ConflictError(
                        f"an export named {chosen!r} already exists for this revision"
                    )
                await anyio.to_thread.run_sync(
                    partial(_stage_project, staging, stored.content)
                )
                temporary = (
                    staging.parent
                    / f".{target.stem}.tmp-{uuid4().hex}{target.suffix}"
                )
            else:
                await anyio.to_thread.run_sync(
                    partial(
                        _prepare_export,
                        staging,
                        stored.content,
                        directory,
                        target,
                        sidecar,
                    )
                )
            runner = self._runner or FilmCraftRunner(settings.filmcraft_cli_path)
            await _report(progress, 0.10, "exporting the sequence")
            try:
                await run_export(
                    runner,
                    project=staging,
                    target=temporary,
                    facts=stored.facts,
                    timeout_s=settings.export_timeout_s,
                    log_path=log_path,
                )
            except ExportError as exc:
                raise InvalidOperationError(
                    f"the FilmCraft export failed: {redact_paths(str(exc), staging, temporary)}"
                ) from exc
            except FilmCraftError as exc:
                raise InvalidOperationError("the FilmCraft export failed") from exc

            await _report(progress, 0.75, "validating the export")
            try:
                result = await validate_export(
                    temporary,
                    stored.facts,
                    max_bytes=settings.export_max_bytes,
                    probe=self._probe,
                )
            except ExportError as exc:
                raise InvalidOperationError(
                    f"the export failed validation: {redact_paths(str(exc), temporary)}"
                ) from exc
            sha256 = await sha256_file_async(temporary)
            manifest = _export_manifest(
                episode_id=episode_id,
                revision=revision,
                name=chosen,
                project_sha256=stored.sha256,
                sha256=sha256,
                result=result,
                facts=stored.facts,
            )
            await _report(progress, 0.95, "publishing the export")
            if self._exports_store is not None:
                await self._publish_export_to_store(
                    episode_id,
                    revision,
                    chosen,
                    temporary,
                    sha256,
                    manifest,
                )
            else:
                await anyio.to_thread.run_sync(
                    partial(
                        _publish_export,
                        temporary,
                        target,
                        sidecar,
                        _manifest_bytes(manifest),
                    )
                )
            await _report(progress, 1.0, "export published")
            return ExportOutcome(
                revision=revision,
                name=chosen,
                sha256=sha256,
                size_bytes=result.size_bytes,
                duration_s=result.duration_s,
                width=result.video.width if result.video else stored.facts.width,
                height=result.video.height if result.video else stored.facts.height,
                fps=result.video.fps if result.video else stored.facts.fps,
                video_codec=result.video.codec if result.video else "",
                audio_codec=result.audio.codec if result.audio else None,
            )
        finally:
            await _cleanup(staging, temporary)
            await self._release_pins(pinned)

    async def _publish_export_to_store(
        self,
        episode_id: UUID,
        revision: int,
        name: str,
        temporary: Path,
        sha256: str,
        manifest: Mapping[str, Any],
    ) -> None:
        """Marker-last publish on the object store (see the module docstring)."""

        store = self._exports_store
        assert store is not None  # narrowed by export()
        generation = uuid4().hex
        media_key = export_media_key(episode_id, revision, name, generation)
        marker_key = export_marker_key(episode_id, revision, name)
        stored = await put_stream_file(store, media_key, temporary)
        if stored.sha256 != sha256:
            await _delete_quietly(store, media_key)
            raise StorageError("object storage operation failed")
        marker = _manifest_bytes({**dict(manifest), "generation": generation})
        conflict = ConflictError(
            f"an export named {name!r} already exists for this revision"
        )
        try:
            if store.capabilities.conditional_put:
                try:
                    await store.put_conditional(
                        marker_key, io.BytesIO(marker), size_hint=len(marker)
                    )
                except StorageAlreadyExistsError:
                    raise conflict from None
            else:
                async with self._uow.transaction():
                    locked = await self._uow.repo(
                        EditProjectRepository
                    ).lock_head(episode_id)
                    if locked is None:
                        raise conflict
                    if await store.head(marker_key) is not None:
                        raise conflict
                    await store.put_stream(
                        marker_key, io.BytesIO(marker), size_hint=len(marker)
                    )
        except ConflictError:
            await _delete_quietly(store, media_key)
            raise

    # ------------------------------------------------------------------ proxy

    async def proxy(
        self,
        episode_id: UUID,
        *,
        source_ids: Sequence[UUID] | None = None,
        job_id: UUID | None = None,
        progress: Progress | None = None,
    ) -> ProxyOutcome:
        """Ensure a validated browser proxy for each requested source.

        Existing proxies whose sidecar still matches the source and the proxy
        are reused; a missing, stale or mismatched one is re-encoded into a
        temporary file and swapped in only after the gate passes. A failed
        encode or gate publishes nothing, and the first failure aborts the run.
        """

        episode = await self._uow.repository(Episode).require(episode_id)
        sources = await self._uow.repo(SourceRepository).list_for_episode(episode_id)
        if self._store is not None:
            prefix = await resolve_workspace_prefix(self._store, episode, sources)
            root = scratch_workspace_path(self._datasets_dir, prefix)
        else:
            root = require_workspace(self._datasets_dir, episode, sources)
        wanted = _select_sources(sources, source_ids)
        refs = [_SourceRef.of(source) for source in wanted]
        await self._uow.end_read_transaction()

        log_path = job_dir(root, job_id) / "ffmpeg.log" if job_id else None
        await anyio.to_thread.run_sync(
            partial((edit_dir(root) / "proxies").mkdir, parents=True, exist_ok=True)
        )
        items: list[ProxyItem] = []
        for index, ref in enumerate(refs):
            await _report(
                progress,
                0.05 + 0.9 * index / max(1, len(refs)),
                f"proxy {index + 1}/{len(refs)}",
            )
            items.append(await self._one_proxy(episode_id, ref, root, log_path))
        await _report(progress, 1.0, "proxies ready")
        return ProxyOutcome(items=tuple(items))

    async def _one_proxy(
        self, episode_id: UUID, source: _SourceRef, root: Path, log_path: Path | None
    ) -> ProxyItem:
        source_paths, pinned = await pin_sources(
            self._store, self._cache, self._datasets_dir, [source]
        )
        source_path = source_paths[source.id]
        try:
            try:
                source_probe = await self._probe(source_path)
            except MediaError as exc:
                raise InvalidMediaError(
                    f"the source {source.key!r} cannot be read as media"
                ) from exc
            target = proxy_file(root, source.id, ".mp4")
            sidecar = proxy_file(root, source.id, ".json")

            if await self._reusable(
                episode_id, source_probe, target, sidecar, source.id
            ):
                return ProxyItem(source_id=source.id, reused=True)

            temporary = proxy_file(root, source.id, f".tmp-{uuid4().hex}.mp4")
            try:
                runner = self._ffmpeg_runner or FilmCraftRunner(Path("ffmpeg"))
                try:
                    await proxy_edit.encode_proxy(
                        runner,
                        source=source_path,
                        target=temporary,
                        probe=source_probe,
                        max_width=settings.proxy_max_width,
                        crf=settings.proxy_crf,
                        audio_bitrate_k=settings.proxy_audio_bitrate_k,
                        timeout_s=settings.proxy_timeout_s,
                        log_path=log_path,
                    )
                except FilmCraftError as exc:
                    raise InvalidOperationError("the ffmpeg proxy run failed") from exc
                try:
                    proxy_probe = await self._probe(temporary)
                except MediaError as exc:
                    raise InvalidMediaError(
                        "the generated proxy cannot be read as media"
                    ) from exc
                proxy_edit.check_proxy(
                    source_probe, proxy_probe, max_width=settings.proxy_max_width
                )
                document = proxy_edit.sidecar_document(
                    source_id=source.id,
                    source=source_probe,
                    proxy=proxy_probe,
                    max_width=settings.proxy_max_width,
                    created_at=utc_now(),
                )
                if self._exports_store is not None:
                    await self._publish_proxy_to_store(episode_id, source.id, temporary, document)
                else:
                    await anyio.to_thread.run_sync(
                        partial(
                            _publish_export,
                            temporary,
                            target,
                            sidecar,
                            proxy_edit.sidecar_bytes(document),
                            replace=True,
                        )
                    )
            except proxy_edit.ProxyError as exc:
                raise InvalidOperationError(
                    f"the proxy failed its gate: {exc}"
                ) from exc
            finally:
                await _cleanup(temporary)
            return ProxyItem(source_id=source.id, reused=False)
        finally:
            await self._release_pins(pinned)

    # ------------------------------------------------------------------ helpers

    async def _revision(self, episode_id: UUID, revision: int) -> _Revision:
        """Resolve the workspace and the exact verified revision bytes."""

        episode = await self._uow.repository(Episode).require(episode_id)
        sources = await self._uow.repo(SourceRepository).list_for_episode(episode_id)
        source_refs = tuple(_SourceRef.of(source) for source in sources)
        resource_rows = await self._uow.repo(ResourceRepository).list_for_show(
            episode.show_id, limit=settings.resources_max_per_show
        )
        resource_refs = tuple(
            _ResourceRef(
                id=row.id,
                storage_path=row.storage_path,
                sha256=row.sha256 or "",
                archived=row.archived_at is not None,
            )
            for row in resource_rows
        )
        prefix: str | None = None
        if self._store is not None:
            prefix = await resolve_workspace_prefix(self._store, episode, sources)
            root = scratch_workspace_path(self._datasets_dir, prefix)
        else:
            root = require_workspace(self._datasets_dir, episode, sources)
        projects = EditProjectService(
            self._uow,
            datasets_dir=self._datasets_dir,
            exports_dir=self._exports_dir,
            store=self._store,
            exports_store=self._exports_store,
        )
        row, content = await projects.read_revision(episode_id, revision)
        title = episode.title
        sha256 = row.sha256
        await self._uow.end_read_transaction()
        try:
            # Parsing a project of up to 64 MiB must not block the event loop.
            facts = await anyio.to_thread.run_sync(read_sequence, content)
        except ExportError as exc:
            raise InvalidOperationError(
                f"the stored revision is not exportable: {exc}"
            ) from exc
        return _Revision(
            root=root,
            title=title,
            content=content,
            facts=facts,
            sha256=sha256,
            prefix=prefix,
            source_refs=source_refs,
            resource_refs=resource_refs,
        )

    async def _pin_revision_media(self, stored: _Revision) -> list[Path]:
        """Preflight + pin every media file a stored revision may open.

        The pin set is the episode's sources plus the show's resources - a
        superset of the imported set, bounded by the whole-episode cache -
        materialized at the exact cache paths the revision embeds. Failure
        here (over capacity, missing object) aborts before any CLI launch.
        """

        pinned: list[Path] = []
        try:
            if self._store is not None:
                _paths, pins = await pin_sources(
                    self._store,
                    self._cache,
                    self._datasets_dir,
                    list(stored.source_refs),
                )
                pinned.extend(pins)
            if self._resources_store is not None:
                _paths, pins = await pin_resources(
                    self._resources_store,
                    self._cache,
                    self._resources_dir,
                    list(stored.resource_refs),
                )
                pinned.extend(pins)
        except BaseException:
            if pinned and self._cache is not None:
                self._cache.unpin(pinned)
            raise
        return pinned

    async def _release_pins(self, pinned: list[Path]) -> None:
        """Unpin a revision pin set shielded, then evict (job-end sweep)."""

        if pinned and self._cache is not None:
            self._cache.unpin(pinned)
            with anyio.CancelScope(shield=True), suppress(Exception):
                await anyio.to_thread.run_sync(self._cache.evict)

    async def _publish_proxy_to_store(
        self,
        episode_id: UUID,
        source_id: UUID,
        temporary: Path,
        document: dict[str, Any],
    ) -> None:
        """Generation media first, sidecar marker last (replace semantics)."""

        store = self._exports_store
        assert store is not None  # narrowed by _one_proxy
        generation = uuid4().hex
        await put_stream_file(
            store, proxy_media_key(episode_id, source_id, generation), temporary
        )
        marker = proxy_edit.sidecar_bytes({**document, "generation": generation})
        await store.put_stream(
            proxy_marker_key(episode_id, source_id),
            io.BytesIO(marker),
            size_hint=len(marker),
        )

    async def _reusable(
        self,
        episode_id: UUID,
        source_probe: ProbeResult,
        target: Path,
        sidecar: Path,
        source_id: UUID,
    ) -> bool:
        """Whether an existing proxy and sidecar still pass the gate."""

        store = self._exports_store
        if store is not None:
            return await proxy_pair_matches_store(
                self._probe,
                store=store,
                marker_key=proxy_marker_key(episode_id, source_id),
                media_key_for_generation=lambda generation: proxy_media_key(
                    episode_id, source_id, generation
                ),
                source_probe=source_probe,
                source_id=source_id,
                max_width=settings.proxy_max_width,
            )
        return await proxy_pair_matches(
            self._probe,
            source_probe=source_probe,
            target=target,
            sidecar=sidecar,
            source_id=source_id,
            max_width=settings.proxy_max_width,
        )


# ---------------------------------------------------------------------- names


def _default_export_name(title: str, revision: int) -> str:
    """``<episode-slug>-<revision>.mp4``; the slug is path- and unicode-safe."""

    return f"{slugify(title, fallback='episode')}-{revision}.mp4"


def _require_export_name(name: str) -> None:
    """Reject anything that is not one plain media file name.

    Reuses the upload validator (no separators, drive letters, ``..``,
    control/Windows-reserved characters), then requires a single component,
    a media extension and no leading dot so the sidecar and temporary names
    cannot collide with it.
    """

    try:
        relative = safe_relative_path(name)
    except ValueError as exc:
        raise InvalidOperationError("the export name is not a safe file name") from exc
    if relative.parent != Path("."):
        raise InvalidOperationError("the export name must be a single file name")
    if relative.name.startswith("."):
        raise InvalidOperationError("the export name must not start with a dot")
    if relative.suffix.lower() not in _EXPORT_SUFFIXES:
        raise InvalidOperationError(
            f"the export name must end with one of {sorted(_EXPORT_SUFFIXES)}"
        )
    if len(name) > _MAX_NAME_LENGTH:
        raise InvalidOperationError(
            f"the export name is longer than {_MAX_NAME_LENGTH} characters"
        )


def _require_component(name: str) -> str:
    """One safe directory component for the still-set label."""

    try:
        relative = safe_relative_path(name)
    except ValueError as exc:
        raise InvalidOperationError("the render name is not a safe name") from exc
    if relative.parent != Path(".") or relative.name.startswith("."):
        raise InvalidOperationError("the render name must be one plain name")
    if len(name) > _MAX_NAME_LENGTH:
        raise InvalidOperationError(
            f"the render name is longer than {_MAX_NAME_LENGTH} characters"
        )
    return relative.name


def _select_sources(
    sources: Sequence[Source], source_ids: Sequence[UUID] | None
) -> list[Source]:
    """Every source, or the requested subset in the episode's stored order."""

    if source_ids is None:
        return list(sources)
    known = {source.id for source in sources}
    wanted = list(dict.fromkeys(source_ids))
    missing = [source_id for source_id in wanted if source_id not in known]
    if missing:
        raise NotFoundError("source", str(missing[0]))
    selected = set(wanted)
    return [source for source in sources if source.id in selected]


# ---------------------------------------------------------------------- files


def _stage_project(staging: Path, content: bytes) -> None:
    staging.parent.mkdir(parents=True, exist_ok=True)
    staging.write_bytes(content)


def _prepare_export(
    staging: Path,
    content: bytes,
    directory: Path,
    target: Path,
    sidecar: Path,
) -> None:
    """Write the project copy and refuse a name that is already taken."""

    directory.mkdir(parents=True, exist_ok=True)
    if target.exists() or sidecar.exists():
        raise ConflictError(
            f"an export named {target.name!r} already exists for this revision"
        )
    _stage_project(staging, content)


def _publish_export(
    temporary: Path,
    target: Path,
    sidecar: Path,
    manifest: bytes,
    *,
    replace: bool = False,
) -> None:
    """Fsync and move media then sidecar into place; no partial pair remains.

    A proxy replacement may rename over the previous file (the swap is the
    replacement). An export never replaces: the target and its sidecar are
    re-checked here, after the long render, so a concurrent writer is a
    conflict rather than a silent overwrite.
    """

    if not replace and (target.exists() or sidecar.exists()):
        raise ConflictError(
            f"an export named {target.name!r} already exists for this revision"
        )
    sidecar_temporary = sidecar.with_name(f".{sidecar.name}.tmp-{uuid4().hex}")
    try:
        with sidecar_temporary.open("wb") as handle:
            handle.write(manifest)
            handle.flush()
            os.fsync(handle.fileno())
        fsync_file(temporary)
        os.replace(temporary, target)
        try:
            os.replace(sidecar_temporary, sidecar)
        except BaseException:
            # Never leave media without the manifest that describes it.
            target.unlink(missing_ok=True)
            if replace:
                sidecar.unlink(missing_ok=True)
            raise
        fsync_directory(target.parent)
    except BaseException:
        sidecar_temporary.unlink(missing_ok=True)
        raise


async def publish_qc_stills_to_store(
    store: ObjectStore,
    prefix: str,
    revision: int,
    label: str | None,
    directory: Path,
    *,
    stills: Sequence[RenderedStill] | None = None,
) -> str:
    """Publish one still set as a QC generation (Task 3 labels pattern).

    Still files land under ``generations/<gen>/`` first, ``manifest.json``
    (per-file digests) next, and the ``current`` pointer object last - a
    torn generation is invisible and the previous one stays current.
    Returns the generation id.
    """

    generation = uuid4().hex
    files = await anyio.to_thread.run_sync(
        partial(sorted, (path for path in directory.iterdir() if path.is_file()))
    )
    digests: dict[str, Any] = {}
    for path in files:
        result = await put_stream_file(
            store, qc_file_key(prefix, revision, label, generation, path.name), path
        )
        digests[path.name] = {"sha256": result.sha256, "bytes": result.size_bytes}
    payload: dict[str, Any] = {
        "version": 1,
        "generation": generation,
        "revision": revision,
        "label": label,
        "files": digests,
    }
    if stills is not None:
        payload["stills"] = [
            {
                "seconds": still.seconds,
                "name": still.name,
                "width": still.width,
                "height": still.height,
                "bytes": still.size_bytes,
            }
            for still in stills
        ]
    manifest = _manifest_bytes(payload)
    await store.put_stream(
        qc_manifest_key(prefix, revision, label, generation),
        io.BytesIO(manifest),
        size_hint=len(manifest),
    )
    pointer = generation.encode("utf-8")
    await store.put_stream(
        qc_current_key(prefix, revision, label),
        io.BytesIO(pointer),
        size_hint=len(pointer),
    )
    return generation


async def _delete_quietly(store: ObjectStore, key: str) -> None:
    """Best-effort generation cleanup; never masks the publish outcome."""

    with anyio.CancelScope(shield=True), suppress(Exception):
        await store.delete(key)


async def _cleanup(*paths: Path) -> None:
    """Remove staging paths even while the task is being cancelled."""

    with anyio.CancelScope(shield=True):
        await anyio.to_thread.run_sync(partial(_remove, *paths))


def _remove(*paths: Path) -> None:
    for path in paths:
        try:
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink(missing_ok=True)
        except OSError:  # pragma: no cover - best effort cleanup
            pass


# ---------------------------------------------------------------------- manifest


def _manifest_bytes(document: Mapping[str, Any]) -> bytes:
    """Stable UTF-8 JSON for a sidecar (sorted keys, trailing newline)."""

    return (
        json.dumps(dict(document), sort_keys=True, indent=2, ensure_ascii=False)
        + "\n"
    ).encode("utf-8")


def _export_manifest(
    *,
    episode_id: UUID,
    revision: int,
    name: str,
    project_sha256: str,
    sha256: str,
    result: ProbeResult,
    facts: SequenceFacts,
) -> dict[str, Any]:
    """The sidecar manifest: content facts only, no host path."""

    video = result.video
    return {
        "version": 1,
        "episode_id": str(episode_id),
        "revision": revision,
        "name": name,
        "project_sha256": project_sha256,
        "sha256": sha256,
        "size_bytes": result.size_bytes,
        "duration_s": result.duration_s,
        "video": (
            None
            if video is None
            else {
                "codec": video.codec,
                "width": video.width,
                "height": video.height,
                "fps": video.fps,
            }
        ),
        "audio": (
            None
            if result.audio is None
            else {
                "codec": result.audio.codec,
                "sample_rate": result.audio.sample_rate,
                "channels": result.audio.channels,
            }
        ),
        "sequence": {
            "duration_s": facts.duration_s,
            "fps": facts.fps,
        },
        "created_at": utc_now(),
    }


async def _report(
    progress: Progress | None, value: float, message: str
) -> None:
    if progress is not None:
        await progress(value, message)


__all__ = [
    "EditExportService",
    "ExportOutcome",
    "FilmCraftTaskRunner",
    "Progress",
    "ProxyItem",
    "ProxyOutcome",
    "RenderOutcome",
]
