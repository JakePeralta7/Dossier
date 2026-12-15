"""Audio-cache stage: FLAC extraction, sidecar validation, materialization.

Stage collaborator of ``TrackService`` (app.services.tracks): the facade
owns construction and delegates here. The logger keeps the
``dossier.tracks`` name so log patch points keep hitting.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
from collections import defaultdict
from collections.abc import Sequence
from contextlib import suppress
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, cast
from uuid import UUID, uuid4

import anyio

from app.config import settings
from app.core.exceptions import (
    InvalidOperationError,
    StorageNotFoundError,
)
from app.media.audio import (
    extract_audio_stream,
    extract_audio_streams,
)
from app.media.storage import sha256_file_async
from app.services.paths import (
    audio_cache_file,
    audio_cache_key,
    audio_cache_sidecar_key,
)
from app.services.track_asd_math import (
    ASD_SCORER_CODE_VERSION as ASD_SCORER_CODE_VERSION,
)
from app.services.track_asd_math import (
    _aggregate_asd_scores as _aggregate_asd_scores,
)
from app.services.track_asd_math import (
    _compete_asd_scores as _compete_asd_scores,
)
from app.services.track_asd_math import (
    _smooth_asd_scores as _smooth_asd_scores,
)
from app.services.track_faces_math import (
    _NormalisedDetection as _NormalisedDetection,
)
from app.services.track_refs import (
    _get_store_text,
    _SourceRef,
)
from app.services.track_voice_math import (
    _voice_windows as _voice_windows,
)
from app.services.track_voice_math import (
    _window_dbfs as _window_dbfs,
)
from app.services.workcache import (
    managed_source_key,
    pinned_source_paths,
)
from app.storage.base import ObjectStore

if TYPE_CHECKING:
    from app.services.tracks import TrackService

logger = logging.getLogger("dossier.tracks")


async def _read_flac_sidecar(
    store: ObjectStore, workspace_prefix: str, source_id: UUID
) -> dict[str, Any] | None:
    """Parse the FLAC sidecar; missing or malformed reads as stale (None)."""

    key = audio_cache_sidecar_key(workspace_prefix, source_id)
    try:
        text = await _get_store_text(store, key)
        payload = json.loads(text)
    except StorageNotFoundError, ValueError, UnicodeDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    sha256 = payload.get("sha256")
    size = payload.get("size_bytes")
    if not isinstance(sha256, str) or not sha256 or not isinstance(size, int) or size < 0:
        return None
    return {"sha256": sha256, "size_bytes": size}


def _copy_stream_to_file(stream: BinaryIO, target: Path) -> str:
    """Copy a store stream to ``target`` via a sibling temp + replace.

    Returns the SHA-256 of the copied bytes, computed while streaming, so the
    caller can verify the bucket object against its sidecar digest before the
    local copy is ever handed to a decoder.
    """

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.stem}.tmp-{uuid4().hex}{target.suffix}")
    digest = hashlib.sha256()
    try:
        with temporary.open("wb") as handle:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
                handle.write(chunk)
        temporary.replace(target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return digest.hexdigest()


def _file_size(path: Path) -> int:
    return path.stat().st_size


class TrackAudio:
    """Audio-cache stage: FLAC extraction, sidecar validation, materialization."""

    def __init__(self, host: TrackService) -> None:
        self._host = host
        self._uow = host._uow
        self._store = host._store
        self._cache = host._cache
        self._datasets_dir = host._datasets_dir

    async def _ensure_audio_caches(
        self,
        root: Path,
        sources: Sequence[_SourceRef],
        *,
        workspace_prefix: str | None = None,
        digest_sources: Sequence[_SourceRef] | None = None,
    ) -> None:
        """Extract every missing embedded speaker stream in one pass per file.

        ``digest_sources`` is the full episode source list when ``sources``
        is a subset (e.g. the mics): embedded-stream rows carry no file
        digest, so bucket-master SHA verification needs the sibling angle
        row that owns the multitrack file's digest.
        """

        if not settings.audio_cache:
            return
        if workspace_prefix is None:
            raise InvalidOperationError("the episode has no workspace prefix")
        await self._ensure_audio_caches_s3(
            root, sources, workspace_prefix, digest_sources=digest_sources
        )

    async def _ensure_audio_caches_s3(
        self,
        root: Path,
        sources: Sequence[_SourceRef],
        workspace_prefix: str,
        *,
        digest_sources: Sequence[_SourceRef] | None = None,
    ) -> None:
        """Object-store twin of the bulk FLAC pre-extraction.

        A stream whose bucket object matches its sidecar (HEAD size) and whose
        local scratch copy matches the sidecar digest is left alone; a bucket
        object passing the HEAD pre-check with a stale/missing scratch copy is
        re-materialized by digest-verified download; anything else - including
        a same-size corrupt bucket object whose downloaded bytes fail the
        sidecar digest - is extracted (grouped per container, one ffmpeg pass)
        and PUT with its sidecar, repairing the bucket pair.
        """

        downloads: list[tuple[_SourceRef, str]] = []
        extract_refs: list[tuple[_SourceRef, Path]] = []
        for source in sources:
            if source.stream_index is None:
                continue
            local = audio_cache_file(root, source.id)
            sidecar = await self._flac_sidecar_if_bucket_valid(workspace_prefix, source.id)
            if sidecar is not None:
                if await self._local_flac_matches(local, sidecar["sha256"]):
                    continue
                downloads.append((source, sidecar["sha256"]))
                continue
            extract_refs.append((source, local))
        for source_ref, expected_sha256 in downloads:
            local = audio_cache_file(root, source_ref.id)
            if await self._download_flac(workspace_prefix, source_ref.id, local, expected_sha256):
                continue
            extract_refs.append((source_ref, local))
        if not extract_refs:
            return
        # Masters materialize pinned from the bucket (the workcache is
        # bucket-only; a missing object fails visibly) for the extraction
        # passes, grouped per container.
        async with pinned_source_paths(
            self._store,
            self._cache,
            [source for source, _local in extract_refs],
            digest_sources=sources if digest_sources is None else digest_sources,
        ) as resolved:
            pending: dict[Path, dict[int, Path]] = defaultdict(dict)
            pending_source: dict[Path, UUID] = {}
            for source, local in extract_refs:
                stream_index = source.stream_index
                assert stream_index is not None  # narrowed above
                pending[resolved[source.id]][stream_index] = local
                pending_source[local] = source.id
            for path, destinations in pending.items():
                await anyio.to_thread.run_sync(partial(extract_audio_streams, path, destinations))
                for local in destinations.values():
                    await self._put_flac(workspace_prefix, pending_source[local], local)

    async def _audio_input(
        self,
        root: Path,
        source: _SourceRef,
        *,
        workspace_prefix: str | None = None,
        master_path: Path | None = None,
    ) -> tuple[Path, int | None]:
        """Return the file and stream to decode for one source.

        Embedded speaker streams are extracted once into the workspace cache;
        subsequent VAD and embedding runs read the small local FLAC instead of
        reopening an 11 GB network file for every speaker. In s3 mode the cache
        object lives in the bucket once (see :meth:`_materialize_flac`); the
        returned path is its validated local working copy. ``master_path`` is
        the caller's pinned working-set resolution of the master (the pin
        must cover the decode); without it the master is resolved here for
        extraction only, and the returned FLAC scratch copy stays valid.
        """

        path = master_path if master_path is not None else await self._master_for_extraction(source)
        if source.stream_index is None:
            return path, None
        if not settings.audio_cache:
            return path, source.stream_index
        if workspace_prefix is None:
            raise InvalidOperationError("the episode has no workspace prefix")
        local = await self._materialize_flac(workspace_prefix, source, root, master_path=path)
        return local, None

    async def _master_for_extraction(self, source: _SourceRef) -> Path:
        """The master's local file for a one-shot extraction (unpinned).

        The bucket master materializes into the working-set cache
        (HEAD + row-digest validated); a missing bucket object fails
        visibly. Decode callers pass their own pinned ``master_path``
        instead - this is only the extraction fallback.
        """

        store = self._store
        cache = self._cache
        key = managed_source_key(source.path)
        if key is None:
            raise StorageNotFoundError("object was not found in object storage")
        return await cache.materialize(
            store,
            key,
            expect_sha256=str(getattr(source, "sha256", "") or "") or None,
        )

    async def _materialize_flac(
        self,
        workspace_prefix: str,
        source: _SourceRef,
        root: Path,
        *,
        master_path: Path | None = None,
    ) -> Path:
        """Validate (or create) one speaker FLAC and return its local copy.

        Validity is never existence-only: the bucket object's HEAD size must
        match the ``<file>.flac.json`` sidecar, the local working copy's
        SHA-256 must match the sidecar digest, and bytes downloaded from the
        bucket are hashed and digest-checked before use (HEAD size alone
        cannot catch a same-size corrupt object). Only a fully verified copy
        is returned; anything stale, torn or corrupt re-extracts with ffmpeg
        to a local temp and PUTs object then sidecar, repairing the bucket
        pair (a racing pair can only mismatch, which the next validation
        rejects and repairs).
        """

        stream_index = source.stream_index
        assert stream_index is not None  # narrowed by _audio_input
        local = audio_cache_file(root, source.id)
        sidecar = await self._flac_sidecar_if_bucket_valid(workspace_prefix, source.id)
        if sidecar is not None:
            if await self._local_flac_matches(local, sidecar["sha256"]):
                return local
            if await self._download_flac(workspace_prefix, source.id, local, sidecar["sha256"]):
                return local
            # Same-size corrupt bucket object: fall through to re-extract.
        media_path = (
            master_path if master_path is not None else await self._master_for_extraction(source)
        )
        await anyio.to_thread.run_sync(
            partial(
                extract_audio_stream,
                media_path,
                local,
                stream_index=stream_index,
            )
        )
        await self._put_flac(workspace_prefix, source.id, local)
        return local

    async def _flac_sidecar_if_bucket_valid(
        self, workspace_prefix: str, source_id: UUID
    ) -> dict[str, Any] | None:
        """The sidecar when HEAD(size) agrees with it, else None (stale cache).

        This is only the cheap pre-check: callers must still digest-verify the
        bytes they actually use (local working copy or fresh download) against
        the sidecar before decoding.
        """

        store = self._store
        sidecar = await _read_flac_sidecar(store, workspace_prefix, source_id)
        if sidecar is None:
            return None
        head = await store.head(audio_cache_key(workspace_prefix, source_id))
        if head is None or head.size_bytes != sidecar["size_bytes"]:
            return None
        return sidecar

    async def _local_flac_matches(self, local: Path, sha256: str) -> bool:
        exists = await anyio.to_thread.run_sync(local.is_file)
        if not exists:
            return False
        return await sha256_file_async(local) == sha256

    async def _put_flac(self, workspace_prefix: str, source_id: UUID, local: Path) -> None:
        """PUT one extracted FLAC, then its ``{sha256, size_bytes}`` sidecar."""

        store = self._store
        size = await anyio.to_thread.run_sync(partial(_file_size, local))
        handle = cast(
            BinaryIO,
            await anyio.to_thread.run_sync(partial(Path.open, local, "rb")),
        )
        try:
            result = await store.put_stream(
                audio_cache_key(workspace_prefix, source_id),
                handle,
                size_hint=size,
            )
        finally:
            with anyio.CancelScope(shield=True), suppress(Exception):
                await anyio.to_thread.run_sync(handle.close)
        sidecar = {"sha256": result.sha256, "size_bytes": result.size_bytes}
        body = (json.dumps(sidecar, sort_keys=True) + "\n").encode("utf-8")
        await store.put_stream(
            audio_cache_sidecar_key(workspace_prefix, source_id),
            io.BytesIO(body),
            size_hint=len(body),
        )

    async def _download_flac(
        self,
        workspace_prefix: str,
        source_id: UUID,
        local: Path,
        expected_sha256: str,
    ) -> bool:
        """Materialize a bucket FLAC to its local working copy, digest-checked.

        The downloaded bytes are SHA-256-hashed while streaming and compared to
        the sidecar digest: HEAD size alone cannot catch a same-size corrupt
        object. On mismatch the downloaded copy is removed and False is
        returned, so the caller falls through to re-extraction (which also
        repairs the bucket object via :meth:`_put_flac`) instead of handing
        bad audio to a decoder - or re-downloading the same corrupt object on
        every later call.
        """

        store = self._store
        streamed = await store.get_stream(audio_cache_key(workspace_prefix, source_id))
        try:
            downloaded_sha = await anyio.to_thread.run_sync(
                partial(_copy_stream_to_file, streamed.stream, local)
            )
        finally:
            with anyio.CancelScope(shield=True), suppress(Exception):
                await anyio.to_thread.run_sync(streamed.stream.close)
        if downloaded_sha != expected_sha256:
            with anyio.CancelScope(shield=True), suppress(Exception):
                await anyio.to_thread.run_sync(partial(Path.unlink, local, missing_ok=True))
            return False
        return True
