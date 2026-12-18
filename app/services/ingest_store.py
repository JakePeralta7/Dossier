"""Store-mode ingest for IngestService: PUT masters to the bucket, then persist.

Stage collaborator of the IngestService facade (app.services.ingest);
objects land first, rows second, unchanged. _write_bytes_file is routed
through the facade host property so patching
app.services.ingest._write_bytes_file keeps landing here.
"""

from __future__ import annotations

import io
import logging
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import UUID

import anyio
from sqlalchemy.exc import IntegrityError

from app.core.enums import EpisodeStatus, SourceKind
from app.core.exceptions import (
    DomainError,
    InvalidMediaError,
    InvalidOperationError,
)
from app.media.bundle import (
    Bundle,
    BundleError,
    BundleSource,
)
from app.media.probe import MediaError
from app.media.storage import (
    sha256_file,
    slugify,
    write_episode_toml,
)
from app.models.episode import Episode
from app.models.show import Show
from app.repositories.episode import EpisodeRepository
from app.services.paths import (
    episode_toml_key,
    workspace_prefix_for,
)
from app.storage import put_stream_file

if TYPE_CHECKING:
    from app.services.ingest import IngestService

logger = logging.getLogger("dossier.ingest")
_EPISODE_FOLDERS = {SourceKind.ANGLE: "angles", SourceKind.MIC: "audio", SourceKind.MIXED: "audio"}


@dataclass(frozen=True, slots=True)
class _StoredSource:
    source: BundleSource
    relative: str
    sha256: str


class IngestStore:
    """Store-mode stage collaborator of IngestService."""

    def __init__(self, host: IngestService) -> None:
        self._host = host
        self._uow = host._uow
        self._store = host._store
        self._datasets_dir = host._datasets_dir

    async def _run_into_store(
        self,
        episode_key: UUID,
        bundle: Bundle,
        *,
        show: Show,
        episode_title: str,
        source_hash: str,
    ) -> tuple[Episode, bool]:
        """PUT a managed bundle's masters to the bucket, then persist (Phase 4).

        Staging/discovery/probe/hash already happened on the local staged
        tree; only the materialize step changes: one streaming PUT per file
        to ``datasets/<workspace>/…`` mirroring today's managed layout, with
        each file's SHA-256 captured during the PUT stream (no post-copy
        re-read). The DB persist order is unchanged - objects land first,
        rows second - so a failure mid-PUT leaves no DB-visible episode.
        ``episode.toml`` is PUT as an object and mirrored locally for
        training discovery parity, exactly as Phase 2 left it.
        """

        # Capture before any await/rollback: the IntegrityError handler
        # below runs after rollback expires ORM state, where touching
        # show.id would raise MissingGreenlet instead of deduping.
        show_id = show.id
        store = self._store
        workspace = _store_workspace(show.name, episode_title, episode_key)
        prefix = workspace_prefix_for(workspace)
        local_dir = self._datasets_dir.joinpath(*workspace.split("/"))
        await self._host._set_status(episode_key, EpisodeStatus.INGESTING)
        try:
            stored: list[_StoredSource] = []
            digests: dict[str, str] = {}
            stored_paths: dict[Path, str] = {}
            used: set[str] = set()
            for source in bundle.sources:
                relative = stored_paths.get(source.path)
                if relative is None:
                    folder = _EPISODE_FOLDERS[source.kind]
                    filename = _unique_filename(source.key, source.path.suffix, folder, used)
                    relative = f"{folder}/{filename}"
                    result = await put_stream_file(store, f"{prefix}/{relative}", source.path)
                    digests[relative] = result.sha256
                    stored_paths[source.path] = relative
                sha = "" if source.stream_index is not None else digests[relative]
                stored.append(_StoredSource(source=source, relative=relative, sha256=sha))

            toml_bytes = await anyio.to_thread.run_sync(
                partial(
                    _render_manifest_bytes,
                    bundle,
                    stored,
                    title=episode_title,
                    language=bundle.language or show.language,
                )
            )
            await store.put_stream(
                episode_toml_key(prefix),
                io.BytesIO(toml_bytes),
                size_hint=len(toml_bytes),
            )
            await anyio.to_thread.run_sync(
                partial(self._host._write_bytes_file, local_dir / "episode.toml", toml_bytes)
            )
            await self._host._persist(
                episode_key,
                stored,
                workspace,
                bundle,
                source_hash,
                workspace=workspace,
            )
        except IntegrityError:
            await self._host._cleanup_store(episode_key, prefix, local_dir)
            other = await self._uow.repo(EpisodeRepository).get_by_source_hash(show_id, source_hash)
            if other is not None:
                return await self._host._detail(other.id), True
            raise InvalidOperationError(
                "this source is already attached to another episode"
            ) from None
        except DomainError:
            await self._host._cleanup_store(episode_key, prefix, local_dir)
            raise
        except (OSError, BundleError, MediaError, ValueError) as exc:
            await self._host._cleanup_store(episode_key, prefix, local_dir)
            raise InvalidMediaError(str(exc)) from exc
        except BaseException:
            await self._host._cleanup_store(episode_key, prefix, local_dir)
            raise
        return await self._host._detail(episode_key), False

    async def _cleanup_store(self, episode_id: UUID, prefix: str, local_dir: Path) -> None:
        """List-and-delete a failed PUT prefix, remove the local mirror.

        Exhausts the prefix listing before deleting (a listing failure
        deletes nothing further and never masks the original error); the
        episode is then marked failed exactly like the local path. Orphaned
        objects from a crash between PUT and this cleanup are reaped by the
        datasets-prefix GC phase.
        """

        store = self._store
        with anyio.CancelScope(shield=True), suppress(Exception):
            keys: list[str] = []
            async for entry in store.list_objects(f"{prefix}/"):
                if not entry.is_prefix:
                    keys.append(entry.key)
            for key in keys:
                await store.delete(key)
        with anyio.CancelScope(shield=True), suppress(Exception):
            await anyio.to_thread.run_sync(shutil.rmtree, local_dir, True)
        try:
            await self._uow.rollback_if_idle()
        except Exception:  # noqa: BLE001 - cleanup must still try to mark failed
            logger.warning("could not roll back the failed ingest session", exc_info=True)
        await self._host._mark_failed(episode_id)


def _staged_known_digests(temp_root: Path, digests: Mapping[str, str]) -> dict[Path, str]:
    """Map staged digests (by upload-relative path) to staged file paths.

    Both the staged path and its resolved form are keyed so bundle sources
    (which discovery resolves) hit without further filesystem access here.
    """

    known: dict[Path, str] = {}
    for relative, digest in digests.items():
        staged = temp_root / relative
        known[staged] = digest
        known[staged.resolve()] = digest
    return known


def _hash_in_place(bundle: Bundle, root: Path) -> tuple[_StoredSource, ...]:
    digests: dict[str, str] = {}
    stored: list[_StoredSource] = []
    for source in bundle.sources:
        relative = source.relative_path
        digest = digests.get(relative)
        if digest is None:
            digest = sha256_file(root / relative)
            digests[relative] = digest
        sha = "" if source.stream_index is not None else digest
        stored.append(_StoredSource(source=source, relative=relative, sha256=sha))
    return tuple(stored)


def _store_workspace(show_name: str, episode_title: str, episode_id: UUID) -> str:
    """The bucket workspace for one managed episode: slug + episode UUID.

    Slug-collision arbitration without a mkdir loop: the pending episode row
    already exists before any PUT, so its UUID makes the prefix unique per
    episode - same-slug concurrent ingests (different rows) can never
    interleave into one prefix. Re-ingesting the same failed row reuses its
    prefix, so its PUTs are idempotent overwrites of the same keys.
    """

    show_slug = slugify(show_name, fallback="show")
    episode_slug = slugify(episode_title, fallback="episode")
    return f"shows/{show_slug}/{episode_slug}-{episode_id.hex}"


def _render_manifest_bytes(
    bundle: Bundle,
    stored: Sequence[_StoredSource],
    *,
    title: str,
    language: str,
) -> bytes:
    """The ``episode.toml`` bytes for a store-mode ingest (via a temp dir)."""

    with tempfile.TemporaryDirectory(prefix="dossier-manifest-") as temporary:
        directory = Path(temporary)
        _write_manifest(bundle, directory, stored, title=title, language=language)
        return (directory / "episode.toml").read_bytes()


def _write_bytes_file(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def _unlink_if_present(path: Path) -> None:
    path.unlink(missing_ok=True)


def _write_manifest(
    bundle: Bundle,
    episode_dir: Path,
    stored: Sequence[_StoredSource],
    *,
    title: str,
    language: str,
) -> None:
    angles = [
        (entry.source.key, entry.relative, entry.source.role or "angle")
        for entry in stored
        if entry.source.kind == SourceKind.ANGLE
    ]
    audio = [
        (
            entry.source.key,
            entry.relative,
            0.0,
            entry.source.stream_index,
        )
        for entry in stored
        if entry.source.kind in (SourceKind.MIC, SourceKind.MIXED)
    ]
    write_episode_toml(
        episode_dir,
        kind=bundle.kind,
        language=language,
        title=title,
        angles=angles,
        audio=audio,
    )


def _unique_filename(key: str, suffix: str, folder: str, used: set[str]) -> str:
    stem = slugify(key, fallback="source", max_length=60)
    extension = (suffix or ".bin").lower()
    name = f"{stem}{extension}"
    index = 2
    while f"{folder}/{name}" in used:
        name = f"{stem}-{index}{extension}"
        index += 1
    used.add(f"{folder}/{name}")
    return name
