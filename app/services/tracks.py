"""Analysis orchestration: face tracks, diarization, voiceprints and ASD.

The transport-neutral service the queue tasks call. It resolves the configured
backends from their registries, does all media/model work off the event loop,
and writes database rows only in short transactions at the end. Thumbnails and
``analysis/*.json`` files are produced here, never by the API process, because
the API image has no OpenCV and must stay able to import ``app.main``.
"""

from __future__ import annotations

import json
import logging
import math
import statistics
from collections import defaultdict
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, cast
from uuid import UUID

import anyio
import numpy as np

from app.checks import embedder_dimension_errors
from app.config import settings
from app.core.exceptions import (
    InvalidMediaError,
    InvalidOperationError,
    NotFoundError,
)
from app.core.ids import new_uuid7
from app.core.protocols import (
    ActiveSpeakerDetector,
    Diarizer,
    FaceDetection,
    FaceDetector,
    FaceTrackData,
    Frame,
    SpeakerTurnData,
)
from app.detect.faces import filter_detections
from app.detect.registry import ASD_BACKENDS, DIARIZERS, FACE_DETECTORS
from app.embed.registry import FACE_EMBEDDERS, VOICE_EMBEDDERS
from app.media.audio import (
    decode_audio,
    energy_vad,
    extract_audio_stream,
    extract_audio_streams,
)
from app.media.crops import (
    FACE_SIZE,
    _crop,
    _read_frame,
    align_face,
    laplacian_variance,
    make_track_crop_provider,
)
from app.media.frames import sample_frames_async
from app.media.thumbnails import ThumbnailError, write_thumbnail_async
from app.models.episode import Episode
from app.models.face_track import FaceTrack
from app.models.source import Source
from app.models.speaker_turn import SpeakerTurn
from app.repositories.episode import SourceRepository
from app.repositories.track import FaceTrackRepository, SpeakerTurnRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import BaseService, PageResult
from app.services.paths import (
    analysis_dir,
    analysis_file,
    audio_cache_file,
    require_workspace,
    source_file,
    thumbnail_file,
)

logger = logging.getLogger("dossier.tracks")

Progress = Callable[[float, str], Awaitable[None]]

CLUSTER_CX_TOLERANCE = 0.035
CLUSTER_MIN_SUPPORT = 0.25
VOICE_UTTERANCE_S = 8.0
VOICE_MAX_UTTERANCES = 12
FACE_SAMPLE_COUNT = 5

# One accepted detection after normalisation: timestamp, cx, cy, w, h, score,
# frame width, frame height and the normalised five-point landmarks.
_NormalisedDetection = tuple[
    float, float, float, float, float, float, int, int, list[list[float]] | None
]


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


@dataclass(frozen=True, slots=True)
class _TrackDraft:
    id: UUID
    source: Source
    cluster: str
    start_s: float
    end_s: float
    cx: float
    cy: float
    w: float
    h: float
    quality: float
    frame_width: int
    frame_height: int
    landmarks: list[list[float]] | None = None


class TrackService(BaseService):
    """Detect and cluster faces, diarize, embed voices and score active speakers."""

    def __init__(self, uow: UnitOfWork, *, datasets_dir: Path | None = None) -> None:
        super().__init__(uow)
        self._datasets_dir = Path(
            settings.datasets_dir if datasets_dir is None else datasets_dir
        )

    # ------------------------------------------------------------------ pipeline

    async def analyze(
        self,
        episode_id: UUID,
        *,
        include_asd: bool = False,
        progress: Progress | None = None,
    ) -> dict[str, Any]:
        """Run the review-ready pipeline: faces, turns, voiceprints, optional ASD."""

        report = progress or _noop_progress
        episode = await self._episode(episode_id)
        sources = await self._sources(episode.id)
        has_angles = any(source.kind == "angle" for source in sources)

        tracks: list[FaceTrack] = []
        if has_angles:
            tracks = await self.detect_faces(
                episode.id, progress=_segment(report, 0.0, 0.30)
            )
        else:
            await report(0.30, "no angles to detect faces")
        turns = await self.diarize(
            episode.id, progress=_segment(report, 0.30, 0.60)
        )
        voices = await self.embed_voices(
            episode.id, progress=_segment(report, 0.60, 0.95)
        )
        scored: list[dict[str, Any]] = []
        if include_asd and has_angles and turns:
            scored = await self.detect_asd(
                episode.id, progress=_segment(report, 0.95, 0.99)
            )
        return {
            "episode_id": str(episode.id),
            "track_count": len(tracks),
            "turn_count": len(turns),
            "voice_count": len(voices),
            "asd_count": len(scored),
        }

    # ------------------------------------------------------------------ faces

    async def detect_faces(
        self,
        episode_id: UUID,
        source_id: UUID | None = None,
        progress: Progress | None = None,
    ) -> list[FaceTrack]:
        """Sample each angle, cluster faces by ``cx`` and replace its tracks."""

        report = progress or _noop_progress
        episode = await self._episode(episode_id)
        sources = await self._sources(episode.id)
        targets = self._angle_targets(sources, source_id)
        if not targets:
            raise InvalidOperationError("the episode has no angle sources to detect")
        root = require_workspace(self._datasets_dir, episode, sources)
        detector = self._make_detector()

        drafts: list[_TrackDraft] = []
        paths: dict[UUID, Path] = {}
        every_s, max_frames = _face_sampling(episode.duration_s)
        await report(0.05, "sampling angle frames")
        for index, source in enumerate(targets):
            path = source_file(self._datasets_dir, source)
            paths[source.id] = path
            frames = await sample_frames_async(
                path,
                sample_every_s=every_s,
                max_frames=max_frames,
                source_id=source.id,
            )
            if not frames:
                logger.warning("no frames sampled from %s", source.path)
                continue
            detections = await detector.detect(frames)
            drafts.extend(self._cluster_source(source, frames, detections))
            await report(
                0.05 + 0.7 * (index + 1) / len(targets),
                f"detected {source.key}",
            )

        await report(0.8, "writing thumbnails")
        await self._write_thumbnails(root, drafts, paths)
        await report(0.95, "storing tracks")

        rows: list[FaceTrack] = []
        tracks = self._uow.repo(FaceTrackRepository)
        async with self._uow.transaction():
            await tracks.delete_for_sources(
                episode.id, [source.id for source in targets]
            )
            for draft in drafts:
                row = FaceTrack(
                    id=draft.id,
                    episode_id=episode.id,
                    source_id=draft.source.id,
                    start_s=draft.start_s,
                    end_s=draft.end_s,
                    cx=draft.cx,
                    cy=draft.cy,
                    w=draft.w,
                    h=draft.h,
                    cluster=draft.cluster,
                    quality=draft.quality,
                    landmarks=draft.landmarks,
                )
                rows.append(await tracks.add(row))
        await report(0.99, f"stored {len(rows)} tracks")
        return rows

    def _cluster_source(
        self, source: Source, frames: Sequence[Frame], detections: Sequence[FaceDetection]
    ) -> list[_TrackDraft]:
        by_frame: dict[tuple[int, float], list[FaceDetection]] = defaultdict(list)
        for detection in detections:
            key = (detection.frame.index, round(detection.frame.timestamp_s, 6))
            by_frame[key].append(detection)

        normalised: list[_NormalisedDetection] = []
        for frame in frames:
            image = np.asarray(frame.image)
            if image.ndim < 2:
                continue
            height, width = int(image.shape[0]), int(image.shape[1])
            raw = by_frame.get((frame.index, round(frame.timestamp_s, 6)), [])
            kept = filter_detections(
                raw,
                frame_width=width,
                frame_height=height,
                score_floor=settings.face_score_floor,
                min_width_ratio=settings.face_min_width,
                max_cy_ratio=settings.face_max_cy,
                min_aspect=settings.face_min_aspect,
                max_aspect=settings.face_max_aspect,
            )
            for detection in kept:
                normalised.append(
                    (
                        frame.timestamp_s,
                        detection.cx / width,
                        detection.cy / height,
                        detection.w / width,
                        detection.h / height,
                        detection.score,
                        width,
                        height,
                        _normalise_landmarks(detection.landmarks, width, height),
                    )
                )

        clusters: list[list[_NormalisedDetection]] = []
        for item in sorted(normalised, key=lambda entry: entry[0]):
            cx = item[1]
            best = _nearest_cluster(clusters, cx, CLUSTER_CX_TOLERANCE)
            if best is None:
                clusters.append([item])
            else:
                clusters[best].append(item)

        total_frames = max(1, len(frames))
        accepted = [
            cluster
            for cluster in clusters
            if len({round(item[0], 6) for item in cluster}) / total_frames
            >= CLUSTER_MIN_SUPPORT
        ]
        accepted.sort(key=lambda cluster: statistics.median(item[1] for item in cluster))

        drafts: list[_TrackDraft] = []
        for number, cluster in enumerate(accepted, start=1):
            first = cluster[0]
            # Score picks the representative detection; on a tie the earliest
            # timestamp wins, so the landmark choice is deterministic.
            representative = max(cluster, key=lambda item: (item[5], -item[0]))
            drafts.append(
                _TrackDraft(
                    id=new_uuid7(),
                    source=source,
                    cluster=f"{source.key}:c{number}",
                    start_s=min(item[0] for item in cluster),
                    end_s=max(item[0] for item in cluster),
                    cx=_median(item[1] for item in cluster),
                    cy=_median(item[2] for item in cluster),
                    w=_median(item[3] for item in cluster),
                    h=_median(item[4] for item in cluster),
                    quality=min(1.0, max(0.0, _median(item[5] for item in cluster))),
                    frame_width=first[6],
                    frame_height=first[7],
                    landmarks=representative[8],
                )
            )
        return drafts

    async def _write_thumbnails(
        self,
        root: Path,
        drafts: Sequence[_TrackDraft],
        paths: dict[UUID, Path],
    ) -> None:
        if not drafts:
            return
        thumbs = analysis_dir(root) / "thumbs"
        await anyio.to_thread.run_sync(partial(thumbs.mkdir, parents=True, exist_ok=True))
        for draft in drafts:
            source_path = paths.get(draft.source.id)
            if source_path is None:
                continue
            try:
                await write_thumbnail_async(
                    source_path,
                    thumbnail_file(root, draft.id),
                    timestamp_s=(draft.start_s + draft.end_s) / 2.0,
                    width=draft.frame_width,
                    height=draft.frame_height,
                    cx=draft.cx,
                    cy=draft.cy,
                    w=draft.w,
                    h=draft.h,
                )
            except (ThumbnailError, OSError):
                # Detection remains useful without a thumbnail; the API answers
                # 404 for that track until the next CPU run succeeds.
                logger.warning(
                    "could not write thumbnail for track %s", draft.id, exc_info=True
                )

    # ------------------------------------------------------------------ diarization

    async def diarize(
        self, episode_id: UUID, progress: Progress | None = None
    ) -> list[SpeakerTurn]:
        """Produce speaker turns, one cluster per physical mic when possible."""

        report = progress or _noop_progress
        episode = await self._episode(episode_id)
        sources = await self._sources(episode.id)
        mics = [source for source in sources if source.kind == "mic"]
        turns: list[SpeakerTurnData] = []

        if len(mics) >= 2:
            root = require_workspace(self._datasets_dir, episode, sources)
            await self._ensure_audio_caches(root, mics)
            for index, source in enumerate(mics):
                path, stream_index = await self._audio_input(root, source)
                try:
                    samples = await anyio.to_thread.run_sync(
                        partial(decode_audio, stream_index=stream_index), path
                    )
                except (OSError, ValueError) as exc:
                    raise InvalidMediaError(str(exc)) from exc
                for start_s, end_s in energy_vad(samples):
                    turns.append(
                        SpeakerTurnData(
                            cluster=f"mic:{source.key}",
                            start_s=start_s,
                            end_s=end_s,
                            confidence=1.0,
                        )
                    )
                await report(
                    0.1 + 0.8 * (index + 1) / len(mics),
                    f"vad on {source.key}",
                )
        else:
            source = self._diarization_source(sources)
            path = source_file(self._datasets_dir, source)
            diarizer = self._make_diarizer()
            await report(0.2, f"diarizing {source.key}")
            turns = list(await diarizer.turns(path))
            await report(0.9, "diarization finished")

        rows: list[SpeakerTurn] = []
        repository = self._uow.repo(SpeakerTurnRepository)
        async with self._uow.transaction():
            await repository.delete_for_episode(episode.id)
            for turn in turns:
                if turn.end_s < turn.start_s:
                    continue
                rows.append(
                    await repository.add(
                        SpeakerTurn(
                            episode_id=episode.id,
                            cluster=turn.cluster,
                            start_s=float(turn.start_s),
                            end_s=float(turn.end_s),
                            origin="model",
                            confidence=min(1.0, max(0.0, float(turn.confidence))),
                        )
                    )
                )
        return rows

    # ------------------------------------------------------------------ voiceprints

    async def embed_voices(
        self, episode_id: UUID, progress: Progress | None = None
    ) -> list[dict[str, Any]]:
        """Average up to 12 unit-normalised utterances per cluster."""

        report = progress or _noop_progress
        episode = await self._episode(episode_id)
        sources = await self._sources(episode.id)
        turns = await self._uow.repo(SpeakerTurnRepository).list_for_episode(episode.id)
        entries: list[dict[str, Any]] = []
        if not turns:
            root = require_workspace(self._datasets_dir, episode, sources)
            await _write_json(root, "voiceprints.json", entries)
            await report(1.0, "no speaker turns to embed")
            return entries

        root = require_workspace(self._datasets_dir, episode, sources)
        await self._ensure_audio_caches(root, sources)
        embedder = self._make_voice_embedder()
        dimension = int(getattr(embedder, "dimension", 0) or 0)
        errors = embedder_dimension_errors("voice", dimension)
        if errors:
            raise InvalidOperationError("; ".join(errors))
        model = str(getattr(embedder, "name", "") or settings.voice_backend)

        grouped: dict[str, list[SpeakerTurn]] = defaultdict(list)
        for turn in turns:
            grouped[turn.cluster].append(turn)

        decoded: dict[UUID, np.ndarray] = {}
        total = max(1, len(grouped))
        for index, (cluster, cluster_turns) in enumerate(sorted(grouped.items())):
            source = self._source_for_cluster(sources, cluster)
            if source is None:
                logger.warning("no audio source for cluster %s", cluster)
                continue
            try:
                samples = decoded.get(source.id)
                if samples is None:
                    path, stream_index = await self._audio_input(root, source)
                    loaded = await anyio.to_thread.run_sync(
                        partial(decode_audio, stream_index=stream_index), path
                    )
                    samples = np.asarray(loaded, dtype=np.float32)
                    decoded[source.id] = samples
            except (OSError, ValueError) as exc:
                logger.warning("cannot decode audio for cluster %s: %s", cluster, exc)
                continue

            utterances: list[np.ndarray] = []
            total_speech = 0.0
            for turn in sorted(
                cluster_turns, key=lambda item: float(cast(Any, item.start_s))
            ):
                cursor = float(cast(Any, turn.start_s))
                end = float(cast(Any, turn.end_s))
                while cursor < end and len(utterances) < VOICE_MAX_UTTERANCES:
                    end_s = min(cursor + VOICE_UTTERANCE_S, end)
                    start_index = max(0, int(round(cursor * 16_000)))
                    end_index = min(samples.size, int(round(end_s * 16_000)))
                    if end_index - start_index >= 3_200:
                        utterances.append(samples[start_index:end_index].copy())
                        total_speech += (end_index - start_index) / 16_000
                    cursor = end_s
                if len(utterances) >= VOICE_MAX_UTTERANCES:
                    break
            if not utterances:
                continue

            vectors = [np.asarray(vector, dtype=np.float32) for vector in await embedder.embed(utterances)]
            if any(vector.size != dimension for vector in vectors):
                raise InvalidOperationError(
                    f"{model} returned vectors that do not match dimension {dimension}"
                )
            mean = np.mean(
                [vector / _norm(vector) for vector in vectors], axis=0
            ).astype(np.float32)
            mean /= _norm(mean)
            entries.append(
                {
                    "cluster": cluster,
                    "model": model,
                    "dim": dimension,
                    "quality": round(min(1.0, total_speech / VOICE_UTTERANCE_S), 4),
                    "vector": mean.tolist(),
                }
            )
            await report(
                0.05 + 0.9 * (index + 1) / total,
                f"embedded {cluster}",
            )

        entries.sort(key=lambda entry: str(entry["cluster"]))
        await _write_json(root, "voiceprints.json", entries)
        return entries

    # ------------------------------------------------------------------ active speaker

    async def detect_asd(
        self, episode_id: UUID, progress: Progress | None = None
    ) -> list[dict[str, Any]]:
        """Score face tracks with Light-ASD and write ``analysis/asd.json``."""

        report = progress or _noop_progress
        episode = await self._episode(episode_id)
        sources = await self._sources(episode.id)
        tracks = await self._uow.repo(FaceTrackRepository).list_for_episode(episode.id)
        root = require_workspace(self._datasets_dir, episode, sources)
        if not tracks:
            await _write_json(root, "asd.json", {"scores": []})
            await report(1.0, "no face tracks to score")
            return []

        angle_ids = {source.id for source in sources if source.kind == "angle"}
        scored = next((track for track in tracks if track.source_id in angle_ids), None)
        if scored is None:
            await _write_json(root, "asd.json", {"scores": []})
            return []
        source = next(source for source in sources if source.id == scored.source_id)
        path = source_file(self._datasets_dir, source)
        scored_tracks = [track for track in tracks if track.source_id == source.id]
        track_data = [
            FaceTrackData(
                source_id=track.source_id,
                start_s=track.start_s,
                end_s=track.end_s,
                cx=track.cx,
                cy=track.cy,
                w=track.w,
                h=track.h,
                quality=track.quality,
            )
            for track in scored_tracks
        ]
        await report(0.1, "scoring active speakers")
        scorer = self._make_asd_scorer(path)
        scores = await scorer.scores(track_data, path)
        entries: list[dict[str, Any]] = [
            {"track_id": str(track.id), "score": float(score)}
            for track, score in zip(scored_tracks, scores, strict=True)
        ]
        payload: dict[str, Any] = {
            "source_id": str(source.id),
            "fps": 25,
            "scores": entries,
        }
        await _write_json(root, "asd.json", payload)
        await report(0.95, f"scored {len(scores)} tracks")
        return entries

    # ------------------------------------------------------------------ optional face identity

    async def embed_faces(
        self, episode_id: UUID, progress: Progress | None = None
    ) -> list[UUID]:
        """Populate ``face_track.embedding`` from up to five quality-gated crops.

        Each track is sampled at five evenly spaced timestamps (one for a
        zero-length track). Every sample is detected again, the detection with
        the best IoU against the track box is kept when its score clears the
        floor and its aligned crop is sharp enough, and the accepted crops are
        L2-normalised, averaged and normalised once more. A track without an
        accepted sample keeps a NULL embedding.
        """

        report = progress or _noop_progress
        if not settings.face_embed_backend:
            raise InvalidOperationError(
                "face identity is not enabled; set DOSSIER_FACE_EMBED_BACKEND "
                "and DOSSIER_FACE_EMBED_MODEL_PATH to use embed_faces"
            )
        episode = await self._episode(episode_id)
        sources = await self._sources(episode.id)
        tracks = await self._uow.repo(FaceTrackRepository).list_for_episode(episode.id)
        source_paths = {
            source.id: source_file(self._datasets_dir, source) for source in sources
        }
        embedder = self._make_face_embedder()
        dimension = int(getattr(embedder, "dimension", 0) or 0)
        errors = embedder_dimension_errors("face", dimension)
        if errors:
            raise InvalidOperationError("; ".join(errors))
        if not tracks:
            return []
        detector = self._make_detector()
        total = max(1, len(tracks))

        updated: list[UUID] = []
        for index, track in enumerate(tracks):
            path = source_paths.get(track.source_id)
            if path is None:
                logger.warning("no source media for face track %s", track.id)
                continue
            timestamps = _sample_timestamps(track.start_s, track.end_s)
            crops: list[np.ndarray] = []
            detected = 0
            for timestamp_s in timestamps:
                image = await anyio.to_thread.run_sync(
                    partial(_read_frame, path, timestamp_s)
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
                crop = await anyio.to_thread.run_sync(
                    partial(_face_crop, image, best)
                )
                variance = await anyio.to_thread.run_sync(
                    partial(laplacian_variance, crop)
                )
                if variance < settings.face_blur_min_variance:
                    continue
                crops.append(crop)

            if not crops:
                # Counts only: never log vectors or other biometric values.
                logger.info(
                    "skipping face track %s: sampled=%d detected=%d accepted=0",
                    track.id,
                    len(timestamps),
                    detected,
                )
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
                mean = np.mean(
                    [vector / _norm(vector) for vector in vectors], axis=0
                ).astype(np.float32)
                mean /= _norm(mean)
                track.embedding = mean.tolist()
                updated.append(track.id)
            await report(
                0.05 + 0.9 * (index + 1) / total,
                f"embedded {track.id}" if crops else f"skipped {track.id}",
            )

        async with self._uow.transaction():
            await self._uow.session.flush()
        return updated

    # ------------------------------------------------------------------ reads

    async def list_tracks(
        self,
        episode_id: UUID,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> PageResult[FaceTrack]:
        await self._episode(episode_id)
        tracks = await self._uow.repo(FaceTrackRepository).list_for_episode(episode_id)
        return PageResult(items=tracks[offset : offset + limit], total=len(tracks))

    async def list_turns(
        self,
        episode_id: UUID,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> PageResult[SpeakerTurn]:
        await self._episode(episode_id)
        turns = await self._uow.repo(SpeakerTurnRepository).list_for_episode(episode_id)
        return PageResult(items=turns[offset : offset + limit], total=len(turns))

    async def thumbnail_path(self, track_id: UUID) -> Path:
        """Resolve an existing thumbnail; the API never generates one."""

        track = await self._uow.repo(FaceTrackRepository).require(track_id)
        episode = await self._episode(track.episode_id)
        sources = await self._sources(track.episode_id)
        root = require_workspace(self._datasets_dir, episode, sources)
        path = thumbnail_file(root, track.id)
        exists = await anyio.to_thread.run_sync(path.is_file)
        if not exists:
            raise NotFoundError("thumbnail", track_id)
        return path

    # ------------------------------------------------------------------ helpers

    async def _episode(self, episode_id: UUID) -> Episode:
        return await self._uow.repository(Episode).require(episode_id)

    async def _sources(self, episode_id: UUID) -> list[Source]:
        return list(
            await self._uow.repo(SourceRepository).list_for_episode(episode_id)
        )

    async def _ensure_audio_caches(
        self, root: Path, sources: Sequence[Source]
    ) -> None:
        """Extract every missing embedded speaker stream in one pass per file."""

        if not settings.audio_cache:
            return
        pending: dict[Path, dict[int, Path]] = defaultdict(dict)
        for source in sources:
            if source.stream_index is None:
                continue
            cache = audio_cache_file(root, source.id)
            exists = await anyio.to_thread.run_sync(cache.is_file)
            if exists:
                continue
            path = source_file(self._datasets_dir, source)
            pending[path][source.stream_index] = cache
        for path, destinations in pending.items():
            await anyio.to_thread.run_sync(
                partial(extract_audio_streams, path, destinations)
            )

    async def _audio_input(
        self, root: Path, source: Source
    ) -> tuple[Path, int | None]:
        """Return the file and stream to decode for one source.

        Embedded speaker streams are extracted once into the workspace cache;
        subsequent VAD and embedding runs read the small local FLAC instead of
        reopening an 11 GB network file for every speaker.
        """

        path = source_file(self._datasets_dir, source)
        if source.stream_index is None:
            return path, None
        if not settings.audio_cache:
            return path, source.stream_index
        cache = audio_cache_file(root, source.id)
        exists = await anyio.to_thread.run_sync(cache.is_file)
        if not exists:
            await anyio.to_thread.run_sync(
                partial(
                    extract_audio_stream,
                    path,
                    cache,
                    stream_index=source.stream_index,
                )
            )
        return cache, None

    @staticmethod
    def _angle_targets(
        sources: Sequence[Source], source_id: UUID | None
    ) -> list[Source]:
        angles = [source for source in sources if source.kind == "angle"]
        if source_id is None:
            return angles
        for source in angles:
            if source.id == source_id:
                return [source]
        raise InvalidOperationError(f"source {source_id} is not an angle of this episode")

    @staticmethod
    def _diarization_source(sources: Sequence[Source]) -> Source:
        audio = [
            source
            for source in sources
            if source.kind in ("mic", "mixed") and (source.sample_rate or 0) > 0
        ]
        if audio:
            # A mixed file is the complete soundtrack; prefer it over one mic.
            return min(audio, key=lambda source: (0 if source.kind == "mixed" else 1, source.key))
        angles = [source for source in sources if source.kind == "angle"]
        if angles:
            return min(angles, key=lambda source: source.key)
        if sources:
            return sources[0]
        raise InvalidOperationError("the episode has no source media to diarize")

    @staticmethod
    def _source_for_cluster(sources: Sequence[Source], cluster: str) -> Source | None:
        if cluster.startswith("mic:"):
            key = cluster.removeprefix("mic:")
            for source in sources:
                if source.kind == "mic" and source.key == key:
                    return source
            return None
        return TrackService._diarization_source(sources)

    def _make_detector(self) -> FaceDetector:
        kind = FACE_DETECTORS.get(settings.face_backend)
        detector = kind(
            settings.face_model_path,
            score_floor=settings.face_score_floor,
            min_width_ratio=settings.face_min_width,
            max_cy_ratio=settings.face_max_cy,
            min_aspect=settings.face_min_aspect,
            max_aspect=settings.face_max_aspect,
        )
        return cast(FaceDetector, detector)

    def _make_diarizer(self) -> Diarizer:
        kind = DIARIZERS.get(settings.diarizer_backend)
        diarizer = kind(
            settings.diarization_segmentation_model,
            settings.diarization_embedding_model,
            num_speakers=None,
        )
        return cast(Diarizer, diarizer)

    def _make_voice_embedder(self) -> Any:
        kind = VOICE_EMBEDDERS.get(settings.voice_backend)
        return kind(settings.voice_model_path)

    def _make_face_embedder(self) -> Any:
        if not settings.face_embed_backend:
            raise InvalidOperationError("face identity is not enabled")
        kind = FACE_EMBEDDERS.get(settings.face_embed_backend)
        return kind(settings.face_embed_model_path)

    def _make_asd_scorer(self, path: Path) -> ActiveSpeakerDetector:
        kind = ASD_BACKENDS.get(settings.asd_backend)
        provider = make_track_crop_provider(path, fps=25.0)
        scorer = kind(
            settings.asd_model_path,
            device="0",
            crop_provider=provider,
        )
        return cast(ActiveSpeakerDetector, scorer)


def _nearest_cluster(
    clusters: Sequence[Sequence[_NormalisedDetection]],
    cx: float,
    tolerance: float,
) -> int | None:
    best: int | None = None
    distance = tolerance
    for index, cluster in enumerate(clusters):
        centroid = statistics.fmean(item[1] for item in cluster)
        current = abs(centroid - cx)
        if current <= distance:
            best = index
            distance = current
    return best


def _median(values: Any) -> float:
    return float(statistics.median(values))


def _sample_timestamps(
    start_s: float, end_s: float, count: int = FACE_SAMPLE_COUNT
) -> list[float]:
    """Evenly spaced timestamps across a track, clamped to >= 0.

    ``np.linspace`` repeats the same value for a zero-length interval;
    deduplicating keeps that case at exactly one sample.
    """

    return list(
        dict.fromkeys(
            max(0.0, float(value))
            for value in np.linspace(float(start_s), float(end_s), count)
        )
    )


def _normalise_landmarks(
    landmarks: Sequence[tuple[float, float]] | None,
    width: int,
    height: int,
) -> list[list[float]] | None:
    """Five pixel landmarks as clamped 0..1 points, or ``None`` when unusable."""

    if landmarks is None or len(landmarks) != 5 or width <= 0 or height <= 0:
        return None
    points: list[list[float]] = []
    for x, y in landmarks:
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        points.append(
            [
                min(1.0, max(0.0, float(x) / width)),
                min(1.0, max(0.0, float(y) / height)),
            ]
        )
    return points


def _iou(first: Sequence[float], second: Sequence[float]) -> float:
    """Intersection over union of two ``(x, y, w, h)`` boxes."""

    ax2, ay2 = first[0] + first[2], first[1] + first[3]
    bx2, by2 = second[0] + second[2], second[1] + second[3]
    intersection_w = max(0.0, min(ax2, bx2) - max(first[0], second[0]))
    intersection_h = max(0.0, min(ay2, by2) - max(first[1], second[1]))
    intersection = intersection_w * intersection_h
    union = (
        max(0.0, first[2]) * max(0.0, first[3])
        + max(0.0, second[2]) * max(0.0, second[3])
        - intersection
    )
    return intersection / union if union > 0.0 else 0.0


def _best_detection(
    detections: Sequence[FaceDetection], track: FaceTrack, image: np.ndarray
) -> FaceDetection | None:
    """The detection overlapping the track box most, ties by score."""

    height, width = image.shape[:2]
    if width <= 0 or height <= 0:
        return None
    track_box = (track.cx - track.w / 2.0, track.cy - track.h / 2.0, track.w, track.h)
    best: FaceDetection | None = None
    best_key = (-1.0, -1.0)
    for detection in detections:
        box = (
            detection.x / width,
            detection.y / height,
            detection.w / width,
            detection.h / height,
        )
        key = (_iou(box, track_box), detection.score)
        if best is None or key > best_key:
            best = detection
            best_key = key
    return best


def _face_crop(
    image: np.ndarray,
    detection: FaceDetection,
    size: tuple[int, int] = FACE_SIZE,
) -> np.ndarray:
    """Align on five landmarks, else resize the detection's own box."""

    height, width = image.shape[:2]
    if detection.landmarks is not None and len(detection.landmarks) == 5:
        return align_face(image, detection.landmarks, size=size)
    return _crop(
        image,
        cx=detection.cx / width,
        cy=detection.cy / height,
        w=detection.w / width,
        h=detection.h / height,
        size=size,
        scale=1.0,
    )


def _norm(vector: np.ndarray) -> float:
    value = float(np.linalg.norm(vector))
    if value == 0.0:
        raise InvalidOperationError("the embedder returned a zero vector")
    return value


async def _write_json(root: Path, name: str, payload: Any) -> Path:
    target = analysis_file(root, name)
    body = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    return await anyio.to_thread.run_sync(
        partial(_write_text, target, body)
    )


def _write_text(target: Path, body: str) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(body, encoding="utf-8", newline="\n")
    temporary.replace(target)
    return target


def _segment(progress: Progress, start: float, end: float) -> Progress:
    async def report(value: float, message: str = "") -> None:
        await progress(start + (end - start) * float(value), message)

    return report


async def _noop_progress(_value: float, _message: str) -> None:
    return None


__all__ = [
    "CLUSTER_CX_TOLERANCE",
    "CLUSTER_MIN_SUPPORT",
    "TrackService",
]
