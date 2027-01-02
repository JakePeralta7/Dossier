"""Face detection stage: per-angle sampling, tracklet clustering, thumbnails.

Stage collaborator of ``TrackService`` (app.services.tracks): the facade
owns construction and delegates here. The logger keeps the
``dossier.tracks`` name so log patch points keep hitting.
"""

from __future__ import annotations

import io
import logging
import math
import shutil
import tempfile
from collections.abc import Awaitable, Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any
from uuid import UUID

import anyio

from app.config import settings
from app.core.enums import SourceKind
from app.core.exceptions import (
    InvalidOperationError,
    StorageError,
)
from app.core.ids import new_uuid7
from app.core.protocols import (
    FaceDetection,
    FaceDetector,
    Frame,
)
from app.media.thumbnails import ThumbnailError
from app.models.episode import Episode
from app.models.face_track import FaceTrack
from app.models.source import Source
from app.repositories.track import (
    FaceTrackRepository,
)
from app.repositories.unit_of_work import UnitOfWork
from app.services.paths import (
    analysis_key,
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
    _agglomerate,
    _associate_tracklets,
    _median,
    _normalise_detections,
    _Tracklet,
)
from app.services.track_faces_math import (
    _NormalisedDetection as _NormalisedDetection,
)
from app.services.track_reads import TrackReads
from app.services.track_refs import (
    _noop_progress,
    _SourceRef,
    _TrackDraft,
)
from app.services.track_voice_math import (
    _voice_windows as _voice_windows,
)
from app.services.track_voice_math import (
    _window_dbfs as _window_dbfs,
)
from app.services.workcache import (
    pin_sources,
    presigned_source_url,
)
from app.storage.base import ObjectStore
from app.storage.cache import WorkingSetCache

logger = logging.getLogger("dossier.tracks")

Progress = Callable[[float, str], Awaitable[None]]


def _face_sampling(duration_s: float | None) -> tuple[float, int]:
    """Pick a sample interval that covers the whole reel, not just its intro.

    The configured interval is kept while it fits inside ``face_max_frames``.
    Longer media widen the interval so the last sample still lands near the
    end, capped at ``face_max_coverage_frames`` samples per angle.
    """

    every = settings.face_sample_every_s
    limit = settings.face_max_frames
    if not duration_s or duration_s <= every * limit:
        return every, limit
    ceiling = max(limit, settings.face_max_coverage_frames)
    frames = min(ceiling, max(limit, math.ceil(duration_s / every)))
    return round(duration_s / frames, 3), frames


class TrackFaces:
    """Face detection stage: per-angle sampling, tracklet clustering, thumbnails."""

    def __init__(
        self,
        uow: UnitOfWork,
        *,
        store: ObjectStore,
        cache: WorkingSetCache,
        reads: TrackReads,
        workspace_ref: Callable[[Episode, Sequence[Source]], Awaitable[tuple[Path, str]]],
        make_detector: Callable[[], FaceDetector],
        sample_frames: Callable[..., Any],
        write_thumbnail: Callable[..., Any],
    ) -> None:
        self._uow = uow
        self._store = store
        self._cache = cache
        self._reads = reads
        self._workspace_ref = workspace_ref
        self._make_detector = make_detector
        self._sample_frames = sample_frames
        self._write_thumbnail = write_thumbnail

    async def detect_faces(
        self,
        episode_id: UUID,
        source_id: UUID | None = None,
        progress: Progress | None = None,
    ) -> list[FaceTrack]:
        """Sample each angle, cluster faces by ``cx`` and replace its tracks."""

        report = progress or _noop_progress
        episode = await self._reads._episode(episode_id)
        sources = await self._reads._sources(episode.id)
        targets = self._angle_targets(sources, source_id)
        if not targets:
            raise InvalidOperationError("the episode has no angle sources to detect")
        root, prefix = await self._workspace_ref(episode, sources)
        every_s, max_frames = _face_sampling(episode.duration_s)
        episode_key = episode.id
        target_refs = [_SourceRef.of(source) for source in targets]
        await self._uow.end_read_transaction()

        detector = self._make_detector()
        drafts: list[_TrackDraft] = []
        await report(0.05, "sampling angle frames")
        # Face sampling decodes direct from S3 via mint-per-use presigned
        # URLs (minted just before each source is sampled) when the store
        # can mint them; capability-off sources are pinned as a subset for
        # the phase. URLs are bearer credentials: in memory only, never
        # logged. Thumbnails below mint fresh URLs (Task 2) with fallback
        # to any pinned path.
        pinned_paths: dict[UUID, Path] = {}
        pinned: list[Path] = []
        if not self._store.capabilities.presigned_get:
            pinned_paths, pinned = await pin_sources(
                self._store, self._cache, target_refs, digest_sources=target_refs
            )
        try:
            for index, source in enumerate(target_refs):
                locator: Path | str | None = pinned_paths.get(source.id)
                if locator is None:
                    try:
                        url = await presigned_source_url(self._store, source)
                    except StorageError:
                        url = None
                    if url is not None:
                        locator = url
                    else:
                        # The store lost the capability after the subset
                        # pin above; pin this source on demand.
                        on_demand, newly_pinned = await pin_sources(
                            self._store,
                            self._cache,
                            [source],
                            digest_sources=target_refs,
                        )
                        pinned_paths.update(on_demand)
                        pinned.extend(path for path in newly_pinned if path not in pinned)
                        locator = on_demand[source.id]
                frames = await self._sample_frames(
                    locator,
                    sample_every_s=every_s,
                    max_frames=max_frames,
                    source_id=source.id,
                )
                if not frames:
                    logger.warning("no frames sampled from %s", source.path)
                    continue
                detections = await detector.detect(frames)
                # Patch target: TrackFaces._cluster_source (stage class).
                drafts.extend(self._cluster_source(source, frames, detections, every_s=every_s))
                await report(
                    0.05 + 0.7 * (index + 1) / len(target_refs),
                    f"detected {source.key}",
                )

            await report(0.8, "writing thumbnails")
            # Mint a fresh presigned URL at thumbnail time, only for
            # sources that produced drafts (the URLs are bearer
            # credentials: in memory only, never logged); a store that
            # cannot mint, or a transient mint failure, falls back to the
            # pinned path when one exists, else the thumbnail is skipped.
            locators: dict[UUID, Path | str] = {}
            if drafts:
                needed = {draft.source_id for draft in drafts}
                for source in target_refs:
                    if source.id not in needed:
                        continue
                    try:
                        url = await presigned_source_url(self._store, source)
                    except StorageError:
                        url = None
                    if url is not None:
                        locators[source.id] = url
                    elif source.id in pinned_paths:
                        locators[source.id] = pinned_paths[source.id]
                    else:
                        logger.warning(
                            "no thumbnail locator for source %s; skipping thumbnails",
                            source.key,
                        )
            await self._write_thumbnails(root, drafts, locators, workspace_prefix=prefix)
        finally:
            if pinned:
                self._cache.unpin(pinned)
                with anyio.CancelScope(shield=True):
                    await anyio.to_thread.run_sync(self._cache.evict)
        await report(0.95, "storing tracks")

        rows: list[FaceTrack] = []
        tracks = self._uow.repo(FaceTrackRepository)
        async with self._uow.transaction():
            await tracks.delete_for_sources(episode_key, [source.id for source in target_refs])
            for draft in drafts:
                row = FaceTrack(
                    id=draft.id,
                    episode_id=episode_key,
                    source_id=draft.source_id,
                    start_s=draft.start_s,
                    end_s=draft.end_s,
                    cx=draft.cx,
                    cy=draft.cy,
                    w=draft.w,
                    h=draft.h,
                    cluster=draft.cluster,
                    quality=draft.quality,
                    landmarks=draft.landmarks,
                    detections=draft.detections,
                )
                rows.append(await tracks.add(row))
        await report(0.99, f"stored {len(rows)} tracks")
        return rows

    @staticmethod
    def _cluster_source(
        source: Source | _SourceRef,
        frames: Sequence[Frame],
        detections: Sequence[FaceDetection],
        *,
        every_s: float,
    ) -> list[_TrackDraft]:
        """Turn one angle's detections into face tracks.

        Tracklets follow a face frame to frame; agglomeration then joins
        tracklets that never co-existed in time. Same-frame detections can
        never share a tracklet, and overlapping tracklets never merge.
        """

        normalised = _normalise_detections(frames, detections)
        tracklets = _associate_tracklets(normalised, every_s)
        clusters = _agglomerate(tracklets)

        accepted: list[list[_Tracklet]] = []
        for cluster in clusters:
            count = sum(len(tracklet.detections) for tracklet in cluster)
            # A single detection is a track only when it is the whole source;
            # otherwise it is a spurious one-frame face.
            if count >= 2 or (count == 1 and len(normalised) == 1):
                accepted.append(cluster)
        accepted.sort(
            key=lambda cluster: (
                _median(d.cx for tracklet in cluster for d in tracklet.detections),
                min(d.ts for tracklet in cluster for d in tracklet.detections),
            )
        )

        drafts: list[_TrackDraft] = []
        for number, cluster in enumerate(accepted, start=1):
            members = [d for tracklet in cluster for d in tracklet.detections]
            # Score picks the representative; ties go to the earliest frame so
            # landmarks and frame size are deterministic.
            representative = max(members, key=lambda d: (d.score, -d.ts))
            ordered = sorted(members, key=lambda d: d.ts)
            drafts.append(
                _TrackDraft(
                    id=new_uuid7(),
                    source_id=source.id,
                    cluster=f"{source.key}:c{number}",
                    start_s=min(d.ts for d in members),
                    end_s=max(d.ts for d in members),
                    cx=_median(d.cx for d in members),
                    cy=_median(d.cy for d in members),
                    w=_median(d.w for d in members),
                    h=_median(d.h for d in members),
                    quality=min(1.0, max(0.0, max(d.score for d in members))),
                    frame_width=representative.frame_width,
                    frame_height=representative.frame_height,
                    landmarks=representative.landmarks,
                    detections=[
                        {
                            "ts": float(d.ts),
                            "cx": float(d.cx),
                            "cy": float(d.cy),
                            "w": float(d.w),
                            "h": float(d.h),
                            "score": float(d.score),
                            "landmarks": d.landmarks,
                        }
                        for d in ordered
                    ],
                )
            )
        return drafts

    async def _write_thumbnails(
        self,
        root: Path,
        drafts: Sequence[_TrackDraft],
        locators: dict[UUID, Path | str],
        *,
        workspace_prefix: str | None = None,
    ) -> None:
        if not drafts:
            return
        if workspace_prefix is None:
            raise InvalidOperationError("the episode has no workspace prefix")
        await self._write_thumbnails_to_store(workspace_prefix, drafts, locators)

    async def _write_thumbnails_to_store(
        self,
        workspace_prefix: str,
        drafts: Sequence[_TrackDraft],
        locators: dict[UUID, Path | str],
    ) -> None:
        """Render each thumbnail to a local temp, then PUT it as one object.

        A locator is a pinned local path or a mint-per-use presigned URL
        (bearer credential: never logged - the warning below carries the
        track id only); the JPEG is small, so it is rendered into a temp
        directory, PUT to ``analysis/thumbs/<track>.jpg``
        and the temp tree is removed in shielded cleanup. A failed render or
        PUT leaves no thumbnail object for that track (the API 404s it until
        the next run), exactly like a failed local write.
        """

        store = self._store
        temp_dir = Path(
            await anyio.to_thread.run_sync(partial(tempfile.mkdtemp, prefix="dossier-thumbs-"))
        )
        try:
            for draft in drafts:
                locator = locators.get(draft.source_id)
                if locator is None:
                    logger.warning(
                        "no locator for source %s; skipping thumbnail for track %s",
                        draft.source_id,
                        draft.id,
                    )
                    continue
                target = temp_dir / f"{draft.id}.jpg"
                try:
                    await self._write_thumbnail(
                        locator,
                        target,
                        timestamp_s=(draft.start_s + draft.end_s) / 2.0,
                        width=draft.frame_width,
                        height=draft.frame_height,
                        cx=draft.cx,
                        cy=draft.cy,
                        w=draft.w,
                        h=draft.h,
                    )
                    data = await anyio.to_thread.run_sync(target.read_bytes)
                    await store.put_stream(
                        analysis_key(workspace_prefix, f"thumbs/{draft.id}.jpg"),
                        io.BytesIO(data),
                        size_hint=len(data),
                    )
                except (ThumbnailError, OSError, StorageError) as exc:
                    # Detection remains useful without a thumbnail, exactly
                    # like a failed local write (the API 404s that track).
                    # Never log exc_info / the locator: it may be a presigned
                    # URL (bearer credential) with query secrets.
                    logger.warning(
                        "could not write thumbnail for track %s (%s)",
                        draft.id,
                        type(exc).__name__,
                    )
                    continue
        finally:
            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(partial(shutil.rmtree, temp_dir, ignore_errors=True))

    @staticmethod
    def _angle_targets(sources: Sequence[Source], source_id: UUID | None) -> list[Source]:
        angles = [source for source in sources if source.kind == SourceKind.ANGLE]
        if source_id is None:
            return angles
        for source in angles:
            if source.id == source_id:
                return [source]
        raise InvalidOperationError(f"source {source_id} is not an angle of this episode")
