"""Face-embedding stage: quality-gated crops pooled into track embeddings.

Stage collaborator of ``TrackService`` (app.services.tracks): the facade
owns construction and delegates here. The logger keeps the
``dossier.tracks`` name so log patch points keep hitting.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from functools import partial
from pathlib import Path
from typing import Any
from uuid import UUID

import anyio
import numpy as np

from app.checks import embedder_dimension_errors
from app.config import settings
from app.core.exceptions import (
    InvalidOperationError,
)
from app.core.protocols import (
    FaceDetector,
    Frame,
)
from app.repositories.track import (
    FaceTrackRepository,
)
from app.repositories.unit_of_work import UnitOfWork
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
    _best_detection,
    _face_sample_quality,
    _pool_face_vectors,
    _sample_timestamps,
)
from app.services.track_faces_math import (
    _NormalisedDetection as _NormalisedDetection,
)
from app.services.track_reads import TrackReads
from app.services.track_refs import (
    _noop_progress,
    _SourceRef,
    _TrackRef,
)
from app.services.track_voice_math import (
    _voice_windows as _voice_windows,
)
from app.services.track_voice_math import (
    _window_dbfs as _window_dbfs,
)
from app.services.workcache import (
    pinned_source_paths,
)
from app.storage.base import ObjectStore
from app.storage.cache import WorkingSetCache

logger = logging.getLogger("dossier.tracks")

Progress = Callable[[float, str], Awaitable[None]]


class TrackFaceEmbed:
    """Face-embedding stage: quality-gated crops pooled into track embeddings."""

    def __init__(
        self,
        uow: UnitOfWork,
        *,
        store: ObjectStore,
        cache: WorkingSetCache,
        reads: TrackReads,
        make_face_embedder: Callable[[], Any],
        make_detector: Callable[[], FaceDetector],
        read_frame: Callable[..., Any],
        face_crop: Callable[..., Any],
        laplacian_variance: Callable[..., Any],
    ) -> None:
        self._uow = uow
        self._store = store
        self._cache = cache
        self._reads = reads
        self._make_face_embedder = make_face_embedder
        self._make_detector = make_detector
        self._read_frame = read_frame
        self._face_crop = face_crop
        self._laplacian_variance = laplacian_variance

    async def embed_faces(self, episode_id: UUID, progress: Progress | None = None) -> list[UUID]:
        """Populate ``face_track.embedding`` from quality-gated crops.

        Each track is sampled at up to ``settings.face_embed_samples``
        evenly spaced timestamps (one for a zero-length track). Every
        sample is detected again, the detection with the best IoU against
        the track box is kept when its score clears the floor and its
        aligned crop is sharp enough, and the accepted crops are pooled
        with the same robust trimmed quality-weighted mean as voice
        windows (see :func:`_pool_face_vectors`): each accepted sample's
        weight is its composite quality (detector score x blur factor x
        size factor, :func:`_face_sample_quality`). The stored row also
        records provenance: ``embedding_model`` is the configured backend
        and ``embedding_dim`` its raw output width before storage padding
        (128 for SFace, 512 for ArcFace). A track without an accepted
        sample keeps its stored embedding untouched.
        """

        report = progress or _noop_progress
        if not settings.face_embed_backend:
            raise InvalidOperationError(
                "face identity is not enabled; set DOSSIER_FACE_EMBED_BACKEND "
                "and DOSSIER_FACE_EMBED_MODEL_PATH to use embed_faces"
            )
        episode = await self._reads._episode(episode_id)
        sources = await self._reads._sources(episode.id)
        tracks = await self._uow.repo(FaceTrackRepository).list_for_episode(episode.id)
        source_refs = [_SourceRef.of(source) for source in sources]
        track_refs = [_TrackRef.of(track) for track in tracks]
        await self._uow.end_read_transaction()
        embedder = self._make_face_embedder()
        dimension = int(getattr(embedder, "dimension", 0) or 0)
        errors = embedder_dimension_errors("face", dimension)
        if errors:
            raise InvalidOperationError("; ".join(errors))
        if not track_refs:
            return []
        detector = self._make_detector()
        total = max(1, len(track_refs))

        updates: list[tuple[UUID, list[float] | None, str | None, int | None]] = []
        embedded_ids: list[UUID] = []
        async with pinned_source_paths(self._store, self._cache, source_refs) as source_paths:
            for index, track in enumerate(track_refs):
                path = source_paths.get(track.source_id)
                if path is None:
                    logger.warning("no source media for face track %s", track.id)
                    continue
                timestamps = _sample_timestamps(
                    track.start_s,
                    track.end_s,
                    settings.face_embed_samples,
                )
                crops: list[np.ndarray] = []
                qualities: list[float] = []
                detected = 0
                for timestamp_s in timestamps:
                    image = await anyio.to_thread.run_sync(
                        partial(self._read_frame, path, timestamp_s)
                    )
                    if image is None:
                        continue
                    frame = Frame(
                        image=image,
                        timestamp_s=timestamp_s,
                        source_id=track.source_id,
                    )
                    detections = await detector.detect([frame])
                    if not detections:
                        continue
                    detected += 1
                    best = _best_detection(detections, track, image)
                    if best is None or best.score < settings.face_score_floor:
                        continue
                    crop = await anyio.to_thread.run_sync(partial(self._face_crop, image, best))
                    variance = await anyio.to_thread.run_sync(
                        partial(self._laplacian_variance, crop)
                    )
                    if variance < settings.face_blur_min_variance:
                        continue
                    crops.append(crop)
                    qualities.append(
                        _face_sample_quality(
                            score=float(best.score),
                            laplacian=float(variance),
                            blur_min_variance=settings.face_blur_min_variance,
                            width_px=float(best.w),
                            height_px=float(best.h),
                        )
                    )

                if not crops:
                    # No acceptable sample: clear any stale embedding/provenance so a
                    # previous (possibly different-model) vector is never reused silently.
                    # Counts only: never log vectors or other biometric values.
                    logger.info(
                        "clearing face track %s embedding: sampled=%d detected=%d accepted=0",
                        track.id,
                        len(timestamps),
                        detected,
                    )
                    updates.append((track.id, None, None, None))
                else:
                    vectors = [
                        np.asarray(vector, dtype=np.float32)
                        for vector in await embedder.embed(crops)
                    ]
                    if any(vector.size != dimension for vector in vectors):
                        raise InvalidOperationError(
                            "the face embedder returned vectors that do not match "
                            f"dimension {dimension}"
                        )
                    pooled = _pool_face_vectors(vectors, qualities)
                    # Raw width before any storage padding, as exposed by
                    # the embedder (128 SFace / 512 ArcFace); embedders
                    # that only report the storage width fall back to it.
                    raw_dimension = int(getattr(embedder, "output_dimension", 0) or dimension)
                    updates.append(
                        (
                            track.id,
                            pooled.tolist(),
                            settings.face_embed_backend,
                            raw_dimension,
                        )
                    )
                    embedded_ids.append(track.id)
                await report(
                    0.05 + 0.9 * (index + 1) / total,
                    f"embedded {track.id}" if crops else f"cleared {track.id}",
                )

        # Embeddings/provenance are applied in the write phase. Tracks with no
        # acceptable sample have their embedding cleared (never silently reused).
        async with self._uow.transaction():
            repository = self._uow.repo(FaceTrackRepository)
            for track_id, embedding, embedding_model, embedding_dim in updates:
                row = await repository.require(track_id)
                row.embedding = embedding
                row.embedding_model = embedding_model
                row.embedding_dim = embedding_dim
        return embedded_ids

    async def _face_identity_available(self) -> bool:
        """Whether a face-identity backend and its artifact are configured."""

        if not settings.face_embed_backend or settings.face_embed_model_path is None:
            return False
        path = Path(settings.face_embed_model_path)
        return bool(await anyio.to_thread.run_sync(path.is_file))
