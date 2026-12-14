"""Analysis orchestration: face tracks, diarization, voiceprints and ASD.

The transport-neutral service the queue tasks call. It resolves the configured
backends from their registries, does all media/model work off the event loop,
and writes database rows only in short transactions at the end. Thumbnails and
``analysis/*.json`` files are produced here, never by the API process, because
the API image has no OpenCV and must stay able to import ``app.main``.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import shutil
import statistics
import tempfile
from collections import defaultdict
from collections.abc import Awaitable, Callable, Iterable, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any, BinaryIO, Literal, cast
from uuid import UUID, uuid4

import anyio
import numpy as np
from sqlalchemy.exc import IntegrityError

from app.annotate.srt import build_cues, format_srt
from app.checks import embedder_dimension_errors
from app.config import settings
from app.core.exceptions import (
    InvalidMediaError,
    InvalidOperationError,
    NotFoundError,
    StorageError,
    StorageNotFoundError,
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
from app.core.redact import redact_paths
from app.detect.faces import filter_detections
from app.detect.registry import ASD_BACKENDS, DIARIZERS, FACE_DETECTORS
from app.embed.registry import FACE_EMBEDDERS, VOICE_EMBEDDERS
from app.media.audio import (
    DEFAULT_SAMPLE_RATE,
    decode_audio,
    decode_audio_async,
    extract_audio_stream,
    extract_audio_streams,
)
from app.media.crops import (
    FACE_SIZE,
    ClusterChunk,
    _crop,
    _read_frame,
    align_face,
    laplacian_variance,
    make_track_cluster_provider,
)
from app.media.frames import sample_frames_async
from app.media.probe import probe_async
from app.media.storage import sha256_file_async
from app.media.thumbnails import ThumbnailError, write_thumbnail_async
from app.media.vad import speech_intervals
from app.models.episode import Episode
from app.models.face_track import FaceTrack
from app.models.source import Source
from app.models.speaker_audit import EpisodeSpeakerAudit
from app.models.speaker_evidence import TurnSpeakerEvidence
from app.models.speaker_turn import SpeakerTurn
from app.repositories.episode import EpisodeRepository, SourceRepository
from app.repositories.person import MicRepository, PersonRepository, VoiceprintRepository
from app.repositories.track import (
    EpisodeSpeakerAuditRepository,
    FaceIdentityMatchRepository,
    FaceTrackRepository,
    PersonMatchRepository,
    SpeakerTurnRepository,
    TurnSpeakerEvidenceRepository,
)
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import BaseService, PageResult
from app.services.paths import (
    analysis_file,
    analysis_key,
    audio_cache_file,
    audio_cache_key,
    audio_cache_sidecar_key,
    captions_key,
    resolve_workspace_prefix,
    scratch_workspace_path,
    transcript_key,
    workspace_relative,
)
from app.services.speaker_evidence import (
    ASD_CORROBORATION_FLOOR,
    MANUAL_CONFIDENCE,
    PRECEDENCE,
    UNATTRIBUTED_KIND,
    UNKNOWN_SPEAKER,
    ResolvedTurnRef,
    TurnDecision,
    asd_assessment,
    attribute_segments,
    decide_turn,
    face_voice_assessment,
    face_voice_fractions,
    manual_assessment,
    mic_assessment,
    pool_window_vectors,
    voiceprint_assessment,
)
from app.services.thresholds import resolve_match_thresholds
from app.services.voiceprints import load_voiceprint_entries_from_store
from app.services.workcache import (
    managed_source_key,
    pin_sources,
    pinned_source_path,
    pinned_source_paths,
    presigned_source_url,
    working_set_cache,
)
from app.storage import datasets_store
from app.storage.base import ObjectStore
from app.storage.cache import WorkingSetCache

logger = logging.getLogger("dossier.tracks")

Progress = Callable[[float, str], Awaitable[None]]

# Tracklet association. A detection joins an open tracklet only when the gap
# since its last detection is at most this many sampling intervals.
TRACKLET_MAX_GAP_FACTOR = 2.0
# Association cost weights: overlap (IoU) and normalised centre distance.
TRACKLET_IOU_WEIGHT = 0.5
TRACKLET_CENTER_WEIGHT = 0.5
# Centre distance at which the centre term saturates at 1.0.
TRACKLET_CENTER_SCALE = 0.5
# A detection joins a tracklet only when its association cost is at most this.
TRACKLET_MAX_COST = 0.6
# Average-linkage distance below which two non-overlapping tracklets merge.
AGGLOMERATION_MAX_DISTANCE = 0.20

# Pooling weight for a window cut from a turn another cluster speaks over
# (cross-mic bleed): such a window still counts, at this fraction.
VOICE_OVERLAP_WEIGHT = 0.35
# ASD frame timeline: Light-ASD scores 25 fps crops, so frame ``i`` of a track
# sits at ``track.start_s + i / ASD_FPS``. Turn boundaries compare with a
# small tolerance so an endpoint frame is not dropped by float noise.
ASD_FPS = 25.0
ASD_TIME_EPSILON = 1e-6
# Two turns from different clusters overlap when they share more than this
# much airtime. Both turns are kept; overlap is a signal, not a dedupe rule.
OVERLAP_MIN_S = 0.05
# A voice-window cut may move this far to land on a VAD pause boundary
# (a constituent turn edge inside a joined segment) instead of cutting
# mid-word at the exact window target.
VOICE_WINDOW_SNAP_S = 1.0
# Speech seconds at or above which the speaker audit counts a person as
# detected; below it a speaker is low-activity (or lost when expected
# speech is above the floor and nothing was detected).
AUDIT_MIN_DETECTED_SPEECH_S = 10.0
# Bump when speech_intervals semantics change: part of the mic-truth
# cache fingerprint, so stale intervals can never be read back.
MIC_TRUTH_CACHE_VERSION = 1


@dataclass(frozen=True, slots=True)
class _NormalisedDetection:
    """One accepted detection in normalised frame coordinates."""

    ts: float
    cx: float
    cy: float
    w: float
    h: float
    score: float
    frame_width: int
    frame_height: int
    landmarks: list[list[float]] | None

    @property
    def box(self) -> tuple[float, float, float, float]:
        """The box as ``(x, y, w, h)`` for IoU."""

        return (self.cx - self.w / 2.0, self.cy - self.h / 2.0, self.w, self.h)


@dataclass(slots=True)
class _Tracklet:
    """A temporally ordered run of detections that may be one face."""

    index: int
    detections: list[_NormalisedDetection]

    @property
    def start_s(self) -> float:
        return self.detections[0].ts

    @property
    def end_s(self) -> float:
        return self.detections[-1].ts

    @property
    def last(self) -> _NormalisedDetection:
        return self.detections[-1]

    def feature(self) -> tuple[float, float, float, float]:
        """Median ``(cx, cy, w, h)`` over the tracklet's detections."""

        return _feature(self.detections)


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
class _SourceRef:
    """Plain snapshot of a ``Source`` row, safe after the read phase ends."""

    id: UUID
    key: str
    kind: str
    role: str
    path: str
    stream_index: int | None
    sample_rate: int | None
    # Row digest for working-set SHA verification ("" on stream rows; the
    # sibling angle/mixed row for the same file supplies it - see
    # digest_sources at the pin call sites).
    sha256: str = ""

    @classmethod
    def of(cls, source: Source) -> _SourceRef:
        return cls(
            id=source.id,
            key=source.key,
            kind=source.kind,
            role=source.role,
            path=source.path,
            stream_index=source.stream_index,
            sample_rate=source.sample_rate,
            sha256=source.sha256 or "",
        )


@dataclass(frozen=True, slots=True)
class _TrackRef:
    """Plain snapshot of a ``FaceTrack`` row used across the inference phase."""

    id: UUID
    source_id: UUID
    start_s: float
    end_s: float
    cx: float
    cy: float
    w: float
    h: float
    quality: float
    # ``face_track.detections`` (normalised, timestamp order); ``None`` on
    # legacy rows, where tracked crops fall back to the median box above.
    detections: list[dict[str, Any]] | None = None

    @classmethod
    def of(cls, track: FaceTrack) -> _TrackRef:
        detections = getattr(track, "detections", None)
        return cls(
            id=track.id,
            source_id=track.source_id,
            start_s=track.start_s,
            end_s=track.end_s,
            cx=track.cx,
            cy=track.cy,
            w=track.w,
            h=track.h,
            quality=track.quality,
            detections=list(detections) if detections else None,
        )


@dataclass(frozen=True, slots=True)
class _TrackDraft:
    id: UUID
    source_id: UUID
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
    detections: list[dict[str, Any]] | None = None


@dataclass(frozen=True, slots=True)
class ThumbnailHandle:
    """A resolved face-track thumbnail: a local path, or a store object."""

    path: Path | None
    key: str | None = None
    size_bytes: int | None = None
    store: ObjectStore | None = field(default=None, repr=False, compare=False)
    last_modified: datetime | None = None


@dataclass(frozen=True, slots=True)
class SpeakerResolutionOutcome:
    """Counts from one resolution run: materialised kinds across turns."""

    run_id: UUID
    total_turns: int
    by_kind: dict[str, int]
    unattributed: int


@dataclass(frozen=True, slots=True)
class TurnSpeakerOverrideOutcome:
    """One manual override as written by assign_turn_speaker."""

    turn_id: UUID
    person_id: UUID
    person_name: str
    kind: str
    score: float
    confidence: float
    resolved_at: datetime


@dataclass(frozen=True, slots=True)
class _CaptionSegment:
    start_s: float
    end_s: float
    text: str


class TrackService(BaseService):
    """Detect and cluster faces, diarize, embed voices and score active speakers."""

    def __init__(
        self,
        uow: UnitOfWork,
        *,
        datasets_dir: Path | None = None,
        store: ObjectStore | None = None,
        cache: WorkingSetCache | None = None,
    ) -> None:
        super().__init__(uow)
        self._datasets_dir = Path(
            settings.datasets_dir if datasets_dir is None else datasets_dir
        )
        # Analysis JSON, thumbnails and the FLAC cache live in the bucket;
        # managed masters materialize into the working-set cache for
        # OpenCV/ffmpeg, and the FLAC decode still reads a validated local
        # working copy (see the FLAC helpers below).
        self._store = datasets_store(settings, injected=store)
        self._cache = working_set_cache(self._store, cache)

    # ------------------------------------------------------------------ pipeline

    async def analyze(
        self,
        episode_id: UUID,
        *,
        include_asd: bool | None = None,
        progress: Progress | None = None,
    ) -> dict[str, Any]:
        """Run the review-ready pipeline: faces, face identity, turns, voices, ASD.

        Face identity and active-speaker scoring are best-effort: when a
        backend is configured and its artifact exists it runs, and any failure
        is recorded in ``face_embed_error``/``asd_error`` instead of aborting
        the rest of the analysis. A failed ASD pass also clears the turns'
        stored scores so an old result is never shown as current. Explicit
        :meth:`embed_faces` and :meth:`detect_asd` calls stay fail-fast.

        ``include_asd`` resolves to ``settings.include_asd`` when omitted.
        """

        report = progress or _noop_progress
        asd_enabled = settings.include_asd if include_asd is None else include_asd
        episode = await self._episode(episode_id)
        episode_key = episode.id
        sources = await self._sources(episode_key)
        has_angles = any(source.kind == "angle" for source in sources)

        tracks: list[FaceTrack] = []
        if has_angles:
            tracks = await self.detect_faces(
                episode_key, progress=_segment(report, 0.0, 0.25)
            )
        else:
            await report(0.25, "no angles to detect faces")

        face_embed_count = 0
        face_embed_error: str | None = None
        if tracks and await self._face_identity_available():
            try:
                embedded = await self.embed_faces(
                    episode_key, progress=_segment(report, 0.25, 0.40)
                )
            except Exception as exc:  # noqa: BLE001 - analysis continues without identity
                # Backend load errors embed the model path; the recorded
                # error and the log line carry the redacted form only. The
                # known artifact path is passed so a path containing spaces
                # is removed whole, not just up to the first space.
                face_embed_error = (
                    f"{type(exc).__name__}: "
                    f"{redact_paths(str(exc), settings.face_embed_model_path)}"
                )
                logger.warning(
                    "face embedding failed; continuing without face identity: %s",
                    face_embed_error,
                )
            else:
                face_embed_count = len(embedded)

        turns = await self.diarize(
            episode_key, progress=_segment(report, 0.40, 0.62)
        )
        voices = await self.embed_voices(
            episode_key, progress=_segment(report, 0.62, 0.95)
        )
        # Publish mic/voiceprint attribution before the ASD tail, mirroring
        # the standalone embed_voices task. Resolution is recompute-from-
        # evidence (idempotent, and the mic/voiceprint tiers need no ASD
        # artifact), so this is safe mid-pipeline: voiceprint-tier rows are
        # visible even if ASD then fails or runs long. The final refresh
        # below still re-resolves once ASD scores exist.
        await self.refresh_speaker_resolution(episode_key)
        asd_count = 0
        asd_error: str | None = None
        if asd_enabled and has_angles and turns:
            try:
                scored = await self.detect_asd(
                    episode_key, progress=_segment(report, 0.95, 0.99)
                )
            except Exception as exc:  # noqa: BLE001 - analysis continues without ASD
                detail = redact_paths(str(exc), settings.asd_model_path)
                asd_error = f"{type(exc).__name__}: {detail}"
                logger.warning(
                    "active-speaker scoring failed; continuing without ASD: %s",
                    asd_error,
                )
                await self._record_asd_failure(
                    episode_key,
                    episode=episode,
                    sources=sources,
                    error_type=type(exc).__name__,
                    message=detail,
                )
            else:
                asd_count = len(scored)
        # Diarize resolved mid-pipeline, before embed_voices and ASD:
        # re-resolve now that voices and ASD scores exist, or fresh
        # episodes would keep pre-embedding/pre-ASD attribution forever.
        await self.refresh_speaker_resolution(episode_key)
        return {
            "episode_id": str(episode_key),
            "track_count": len(tracks),
            "face_embed_count": face_embed_count,
            "face_embed_error": face_embed_error,
            "turn_count": len(turns),
            "voice_count": len(voices),
            "asd_count": asd_count,
            "asd_error": asd_error,
        }

    async def _record_asd_failure(
        self,
        episode_id: UUID,
        *,
        episode: Episode,
        sources: Sequence[Source],
        error_type: str,
        message: str,
    ) -> None:
        """Best-effort error payload plus stale-score clearing after an ASD failure.

        Neither cleanup may replace the original ``asd_error``: both are logged
        and swallowed. The turns are cleared in one transaction so a partial
        failure cannot leave some turns showing an old score as current.
        """

        # Cleanup failures are logged with the redacted exception message
        # only, never exc_info: a traceback's frames carry workspace paths
        # into the worker log (the known paths are named so a path with
        # spaces is removed whole).
        root: Path | None = None
        try:
            # Refresh the caller's snapshots: a publish rollback (e.g. a
            # fuse failure inside detect_asd) expires ORM state, and
            # resolving the workspace from expired objects would fail
            # the write below outside a greenlet.
            await self._uow.session.refresh(episode)
            for source in sources:
                await self._uow.session.refresh(source)
            root, prefix = await self._workspace_ref(episode, sources)
            await self._write_analysis(
                "asd.json",
                {
                    "error": {"type": error_type, "message": message},
                    "scores": [],
                    "tracks": [],
                },
                root=root,
                workspace_prefix=prefix,
            )
        except Exception as exc:  # noqa: BLE001 - the original ASD error is the result
            logger.warning(
                "could not write the ASD error payload for episode %s: %s",
                episode_id,
                redact_paths(str(exc), root, self._datasets_dir, settings.asd_model_path),
            )
        try:
            async with self._uow.transaction():
                turns = await self._uow.repo(
                    SpeakerTurnRepository
                ).list_for_episode(episode_id)
                for turn in turns:
                    turn.asd_score = None
                    turn.face_track_id = None
        except Exception as exc:  # noqa: BLE001 - keep the original ASD error
            logger.warning(
                "could not clear stale ASD scores for episode %s: %s",
                episode_id,
                redact_paths(str(exc), root, self._datasets_dir, settings.asd_model_path),
            )
            try:
                # A driver-level failure can leave the session unusable; reset
                # it so a later step in this unit still has a chance.
                await self._uow.rollback_if_idle()
            except Exception as exc:  # noqa: BLE001 - cleanup never masks the ASD error
                logger.warning(
                    "could not reset the session after the ASD cleanup failure: %s",
                    redact_paths(str(exc), root, self._datasets_dir, settings.asd_model_path),
                )

    async def _face_identity_available(self) -> bool:
        """Whether a face-identity backend and its artifact are configured."""

        if not settings.face_embed_backend or settings.face_embed_model_path is None:
            return False
        path = Path(settings.face_embed_model_path)
        return bool(await anyio.to_thread.run_sync(path.is_file))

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
                frames = await sample_frames_async(
                    locator,
                    sample_every_s=every_s,
                    max_frames=max_frames,
                    source_id=source.id,
                )
                if not frames:
                    logger.warning("no frames sampled from %s", source.path)
                    continue
                detections = await detector.detect(frames)
                drafts.extend(
                    self._cluster_source(source, frames, detections, every_s=every_s)
                )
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
            await tracks.delete_for_sources(
                episode_key, [source.id for source in target_refs]
            )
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

    def _cluster_source(
        self,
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
            await anyio.to_thread.run_sync(
                partial(tempfile.mkdtemp, prefix="dossier-thumbs-")
            )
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
                    await write_thumbnail_async(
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
                except (ThumbnailError, OSError, StorageError):
                    # Detection remains useful without a thumbnail, exactly
                    # like a failed local write (the API 404s that track).
                    logger.warning(
                        "could not write thumbnail for track %s", draft.id, exc_info=True
                    )
                    continue
        finally:
            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(
                    partial(shutil.rmtree, temp_dir, ignore_errors=True)
                )

    # ------------------------------------------------------------------ diarization

    async def diarize(
        self, episode_id: UUID, progress: Progress | None = None
    ) -> list[SpeakerTurn]:
        """Produce speaker turns, one cluster per physical mic when possible."""

        report = progress or _noop_progress
        episode = await self._episode(episode_id)
        sources = await self._sources(episode.id)
        source_refs = [_SourceRef.of(source) for source in sources]
        mics = [source for source in source_refs if source.kind == "mic"]
        episode_key = episode.id
        turns: list[SpeakerTurnData] = []
        mic_truth: dict[str, list[tuple[float, float]]] | None = None

        if len(mics) >= 2:
            root, prefix = await self._workspace_ref(episode, sources)
            await self._uow.end_read_transaction()
            await self._ensure_audio_caches(
                root, mics, workspace_prefix=prefix, digest_sources=source_refs
            )
            for index, source in enumerate(mics):
                async with pinned_source_path(
                    self._store,
                    self._cache,
                    [source],
                    source.id,
                    digest_sources=source_refs,
                ) as master:
                    path, stream_index = await self._audio_input(
                        root, source, workspace_prefix=prefix, master_path=master
                    )
                    try:
                        samples = await anyio.to_thread.run_sync(
                            partial(decode_audio, stream_index=stream_index), path
                        )
                    except (OSError, ValueError) as exc:
                        raise InvalidMediaError(str(exc)) from exc
                intervals = speech_intervals(samples)
                if mic_truth is None:
                    mic_truth = {}
                mic_truth[source.key] = [(float(s), float(e)) for s, e in intervals]
                for start_s, end_s in intervals:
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
            turns = _mark_overlaps(turns)
        else:
            source = self._diarization_source(source_refs)
            await self._uow.end_read_transaction()
            diarizer = self._make_diarizer()
            await report(0.2, f"diarizing {source.key}")
            # The mic count is the known speaker count for a shared mix; with
            # no mics the diarizer clusters on its own.
            async with pinned_source_path(
                self._store,
                self._cache,
                [source],
                source.id,
                digest_sources=source_refs,
            ) as path:
                turns = list(
                    await diarizer.turns(path, speakers=len(mics) if mics else None)
                )
            await report(0.9, "diarization finished")

        rows: list[SpeakerTurn] = []
        repository = self._uow.repo(SpeakerTurnRepository)
        async with self._uow.transaction():
            await repository.delete_for_episode(episode_key)
            for turn in turns:
                if turn.end_s < turn.start_s:
                    continue
                rows.append(
                    await repository.add(
                        SpeakerTurn(
                            episode_id=episode_key,
                            cluster=turn.cluster,
                            start_s=float(turn.start_s),
                            end_s=float(turn.end_s),
                            origin="model",
                            confidence=min(1.0, max(0.0, float(turn.confidence))),
                            overlap=bool(turn.overlap),
                        )
                    )
                )
        try:
            await self.audit_episode_speakers(episode_key, mic_truth=mic_truth)
        except Exception:
            # Turns are already committed above; an audit failure (e.g. a
            # mic that no longer decodes) must not fail the diarization
            # job. The next confirmation/diarize trigger recomputes.
            logger.exception(
                "speaker audit failed after diarization of episode %s", episode_key
            )
        await self.refresh_speaker_resolution(episode_key)
        return rows

    # ------------------------------------------------------------------ speaker audit

    async def audit_episode_speakers(
        self,
        episode_id: UUID,
        *,
        mic_truth: dict[str, list[tuple[float, float]]] | None = None,
    ) -> list[EpisodeSpeakerAudit]:
        """Recompute expected-vs-detected speech rows for the show roster.

        Expected speech is independent mic truth: per-mic VAD recomputed
        from mic source audio with the same speech_intervals helper the
        per-mic diarization uses (or intervals passed in by diarize, which
        computed them this run and avoids a second decode). A person's
        expected intervals come from mic sources linked by Mic rows
        (track_title equals the mic source key) or by a confirmed
        mic:<key> match. Detected speech is the union of materialised
        turn time in clusters confirmed-matched to the person;
        unconfirmed matches never attribute detected speech. Because
        expected does not derive from materialised turns, lost (expected
        at or above the floor, nothing detected) genuinely fires when a
        diarizer or a missing match drops a speaker. Bleed note: per-mic
        VAD on lav sources is an upper bound on solo speech, not solo
        speech itself.

        Cost: without passed-in intervals this decodes every mic source
        of the episode once (the diarize mic branch already pays this;
        confirmation-time recomputes pay it again). Episodes without mic
        sources skip audio entirely.
        """

        episode = await self._episode(episode_id)
        sources = await self._sources(episode.id)
        turns = await self._uow.repo(SpeakerTurnRepository).list_for_episode(
            episode.id
        )
        matches = await self._uow.repo(PersonMatchRepository).list_for_episode(
            episode.id
        )
        persons = await self._uow.repo(PersonRepository).list_by_show(
            episode.show_id
        )
        mic_rows = await self._uow.repo(MicRepository).list_for_show(episode.show_id)
        cluster_person: dict[str, UUID] = {
            match.cluster: match.person_id
            for match in matches
            if match.confirmed and match.person_id is not None
        }
        mic_keys_by_person: dict[UUID, set[str]] = defaultdict(set)
        for mic_row in mic_rows:
            mic_keys_by_person[mic_row.person_id].add(mic_row.track_title)
        for cluster, matched_person in cluster_person.items():
            if cluster.startswith("mic:"):
                mic_keys_by_person[matched_person].add(cluster.removeprefix("mic:"))
        detected_map: dict[UUID, list[tuple[float, float]]] = defaultdict(list)
        for turn in turns:
            person_id = cluster_person.get(turn.cluster)
            if person_id is None:
                continue
            detected_map[person_id].append(
                (float(cast(Any, turn.start_s)), float(cast(Any, turn.end_s)))
            )
        # Snapshot ids before any read-transaction end expires ORM state.
        episode_id_value = episode.id
        person_ids = [person.id for person in persons]
        if mic_truth is None:
            await self._uow.end_read_transaction()
            mic_truth = await self._mic_truth_intervals(episode, sources)
        else:
            # Intervals computed by the caller (diarize) this run: cache
            # them for confirmation-time audits. Best-effort only — the
            # intervals are already truthful, caching must not fail here.
            await self._store_mic_truth_cache(episode, sources, mic_truth)
        rows: list[EpisodeSpeakerAudit] = []
        for person_id in person_ids:
            expected_intervals = [
                interval
                for key in mic_keys_by_person.get(person_id, ())
                for interval in mic_truth.get(key, ())
            ]
            expected_s = _union_speech_s(expected_intervals)
            detected_s = _union_speech_s(detected_map.get(person_id, []))
            detected_flag, reason = _audit_reason(expected_s, detected_s)
            rows.append(
                EpisodeSpeakerAudit(
                    episode_id=episode_id_value,
                    person_id=person_id,
                    expected_speech_s=expected_s,
                    detected_speech_s=detected_s,
                    detected=detected_flag,
                    reason=reason,
                )
            )
        repository = self._uow.repo(EpisodeSpeakerAuditRepository)
        async with self._uow.transaction():
            await repository.delete_for_episode(episode_id_value)
            for row in rows:
                await repository.add(row)
        return rows

    def _mic_truth_cache_key(self, prefix: str, source_id: UUID) -> str:
        return analysis_key(prefix, f"audio/{source_id}.mictruth.json")

    async def _mic_identity(
        self,
        prefix: str,
        source: _SourceRef,
        digest_sources: Sequence[_SourceRef],
    ) -> str | None:
        """Content identity for one mic source, for cache keying.

        Prefers the extracted-FLAC bucket pair (sidecar SHA-256 plus the
        object HEAD etag/size); falls back to the master file row digest
        (the same digest the pinned-source machinery verifies) plus one
        HEAD etag/size probe of the master object. The identity is
        best-effort content evidence, not a proof: a re-PUT that
        preserves digest, etag and size would not change it. Returns
        None when no trustworthy identity exists: callers then compute
        intervals uncached rather than risk serving stale ones.
        """

        sidecar = await self._flac_sidecar_if_bucket_valid(prefix, source.id)
        if sidecar is not None and sidecar.get("sha256"):
            head = await self._store.head(audio_cache_key(prefix, source.id))
            etag = head.etag if head is not None else None
            size = head.size_bytes if head is not None else sidecar.get("size_bytes")
            return f"flac:{sidecar['sha256']}:{etag}:{size}"
        digests: dict[str, str] = {}
        for ref in digest_sources:
            digest = str(getattr(ref, "sha256", "") or "")
            if digest and ref.path not in digests:
                digests[ref.path] = digest
        master_digest = digests.get(source.path)
        if master_digest:
            # One HEAD probe folds the object's current etag/size into the
            # fallback identity, so a re-PUT of the master changes it too.
            # Best-effort: an unreachable object degrades to digest+path.
            try:
                head = await self._store.head(source.path)
            except Exception:  # noqa: BLE001 - probe is best-effort
                head = None
            etag = head.etag if head is not None else ""
            size = head.size_bytes if head is not None else ""
            return f"master:{master_digest}:{source.path}:{etag}:{size}"
        return None

    async def _read_mic_truth_cache(
        self, prefix: str, source_id: UUID, fingerprint: str
    ) -> list[tuple[float, float]] | None:
        """Cached intervals when the fingerprint matches exactly, else None.

        A missing or corrupt cache object is a miss, never an error:
        the caller recomputes from audio.
        """

        try:
            handle = await self._store.get_stream(
                self._mic_truth_cache_key(prefix, source_id)
            )
            payload = json.loads(handle.stream.read())
            if not isinstance(payload, dict) or payload.get("fingerprint") != fingerprint:
                return None
            raw = payload.get("intervals")
            if not isinstance(raw, list):
                return None
            intervals: list[tuple[float, float]] = []
            for item in raw:
                if not isinstance(item, list) or len(item) != 2:
                    return None
                start_s = float(item[0])
                end_s = float(item[1])
                if not (math.isfinite(start_s) and math.isfinite(end_s)):
                    return None
                if end_s < start_s:
                    return None
                intervals.append((start_s, end_s))
        except Exception:
            # Corrupt cache entry (bad JSON, non-numeric or non-finite
            # bounds): a miss the caller recomputes, never a wedge.
            return None
        return intervals

    async def _write_mic_truth_cache(
        self,
        prefix: str,
        source_id: UUID,
        fingerprint: str,
        intervals: Sequence[tuple[float, float]],
    ) -> None:
        body = (
            json.dumps(
                {
                    "fingerprint": fingerprint,
                    "intervals": [[s, e] for s, e in intervals],
                },
                sort_keys=True,
            )
            + "\n"
        ).encode("utf-8")
        await self._store.put_stream(
            self._mic_truth_cache_key(prefix, source_id),
            io.BytesIO(body),
            size_hint=len(body),
        )

    async def _store_mic_truth_cache(
        self,
        episode: Episode,
        sources: Sequence[Source],
        mic_truth: dict[str, list[tuple[float, float]]],
    ) -> None:
        """Best-effort caching of caller-computed mic intervals."""

        try:
            _root, prefix = await self._workspace_ref(episode, sources)
            vad_fingerprint = await anyio.to_thread.run_sync(_vad_fingerprint)
            source_refs = [_SourceRef.of(source) for source in sources]
            for source in source_refs:
                if source.kind != "mic" or source.key not in mic_truth:
                    continue
                identity = await self._mic_identity(prefix, source, source_refs)
                if identity is None:
                    continue
                await self._write_mic_truth_cache(
                    prefix,
                    source.id,
                    _mic_truth_fingerprint(identity, vad_fingerprint),
                    mic_truth[source.key],
                )
        except Exception:
            logger.warning(
                "speaker audit: cannot cache mic truth for episode %s",
                episode.id,
                exc_info=True,
            )

    async def _compute_mic_intervals(
        self,
        root: Path,
        prefix: str,
        source: _SourceRef,
        source_refs: Sequence[_SourceRef],
    ) -> list[tuple[float, float]]:
        """Decode one mic source and run the shared VAD helper over it."""

        try:
            async with pinned_source_path(
                self._store,
                self._cache,
                [source],
                source.id,
                digest_sources=source_refs,
            ) as master:
                path, stream_index = await self._audio_input(
                    root, source, workspace_prefix=prefix, master_path=master
                )
                samples = await anyio.to_thread.run_sync(
                    partial(decode_audio, stream_index=stream_index), path
                )
            return [
                (float(start_s), float(end_s))
                for start_s, end_s in speech_intervals(samples)
            ]
        except Exception as exc:
            raise InvalidOperationError(
                f"speaker audit: mic truth failed for mic {source.key}: {exc}"
            ) from exc

    async def _mic_truth_intervals(
        self, episode: Episode, sources: Sequence[Source]
    ) -> dict[str, list[tuple[float, float]]]:
        """Per-mic VAD intervals keyed by mic source key (audit mic truth).

        Reuses the per-mic diarization path (audio caches, pinned source,
        decode, speech_intervals). Intervals are cached in the bucket per
        mic source, keyed by a fingerprint of source content identity
        plus the full VAD configuration, so a warm audit is arithmetic
        only and a stale entry is rejected by fingerprint mismatch
        (identity is best-effort content evidence; see _mic_identity).
        Any mic
        failure raises: callers must never write audit rows from partial
        truth (a failed mic reads as expected=0 and would disguise a
        genuinely lost speaker as no_speech).
        """

        source_refs = [_SourceRef.of(source) for source in sources]
        mics = [ref for ref in source_refs if ref.kind == "mic"]
        if not mics:
            return {}
        root, prefix = await self._workspace_ref(episode, sources)
        vad_fingerprint = await anyio.to_thread.run_sync(_vad_fingerprint)
        truth: dict[str, list[tuple[float, float]]] = {}
        pending: list[tuple[_SourceRef, str | None]] = []
        for source in mics:
            identity = await self._mic_identity(prefix, source, source_refs)
            cached = None
            if identity is not None:
                cached = await self._read_mic_truth_cache(
                    prefix,
                    source.id,
                    _mic_truth_fingerprint(identity, vad_fingerprint),
                )
            if cached is not None:
                truth[source.key] = cached
            else:
                pending.append((source, identity))
        if pending:
            await self._ensure_audio_caches(
                root,
                [source for source, _identity in pending],
                workspace_prefix=prefix,
                digest_sources=source_refs,
            )
            for source, identity in pending:
                intervals = await self._compute_mic_intervals(
                    root, prefix, source, source_refs
                )
                truth[source.key] = intervals
                store_identity = identity
                if store_identity is None:
                    store_identity = await self._mic_identity(
                        prefix, source, source_refs
                    )
                if store_identity is not None:
                    try:
                        await self._write_mic_truth_cache(
                            prefix,
                            source.id,
                            _mic_truth_fingerprint(store_identity, vad_fingerprint),
                            intervals,
                        )
                    except Exception:
                        logger.warning(
                            "speaker audit: cannot cache mic truth for %s",
                            source.key,
                            exc_info=True,
                        )
        return truth
    async def list_speaker_audit(
        self, episode_id: UUID, *, limit: int = 100, offset: int = 0
    ) -> PageResult[dict[str, Any]]:
        """Stored audit rows for one episode, person name attached."""

        episode = await self._episode(episode_id)
        detailed = await self._uow.repo(
            EpisodeSpeakerAuditRepository
        ).list_for_episode_detailed(episode.id)
        items = [
            {
                "person_id": row.person_id,
                "person_name": name,
                "expected_speech_s": float(cast(Any, row.expected_speech_s)),
                "detected_speech_s": float(cast(Any, row.detected_speech_s)),
                "detected": bool(row.detected),
                "reason": row.reason,
            }
            for row, name in detailed[offset : offset + limit]
        ]
        return PageResult(items=items, total=len(detailed))
    # ------------------------------------------------------------------ program mix

    async def ensure_program_mix(self, episode_id: UUID) -> Source | None:
        """Create the synthesized program mix when the bundle has none.

        A container with isolated microphones and no derived mix has no
        program audio of its own: taking one microphone as the program track
        would transcribe (and cut) one speaker only. The mix is the normalized
        sum of the microphone tracks, cached under ``analysis/audio`` and
        registered as a ``mixed`` source so the same audio feeds ASR and the
        rough cut. Returns the new row, or ``None`` when a mix already exists
        or there are fewer than two microphones.
        """

        episode = await self._episode(episode_id)
        sources = await self._sources(episode.id)
        existing_mix = next(
            (source for source in sources if source.kind == "mixed"), None
        )
        if existing_mix is not None:
            # The row is written only after a successful PUT, but an object can
            # still disappear (a partial failure, an operator deleting the key,
            # an older build writing it under the wrong prefix). A missing
            # object must not strand the episode on a source that cannot be
            # read: drop the row and synthesize it again.
            root, prefix = await self._workspace_ref(episode, sources)
            object_key = analysis_key(prefix, "audio/program-mix.wav")
            if await self._store.head(object_key) is not None:
                return None
            logger.warning(
                "the stored program mix for episode %s is missing; rebuilding it",
                episode.id,
            )
            async with self._uow.transaction():
                await self._uow.session.delete(existing_mix)
                await self._uow.session.flush()
            sources = await self._sources(episode.id)
        microphones = [source for source in sources if source.kind == "mic"]
        if len(microphones) < 2:
            return None
        root, prefix = await self._workspace_ref(episode, sources)
        await self._uow.end_read_transaction()
        refs = [_SourceRef.of(source) for source in sources]
        mic_refs = [_SourceRef.of(source) for source in microphones]
        await self._ensure_audio_caches(
            root, mic_refs, workspace_prefix=prefix, digest_sources=refs
        )

        mixed: np.ndarray | None = None
        rate = 16_000
        for source in microphones:
            cached = audio_cache_file(root, source.id)
            if not cached.is_file():
                continue
            samples = await anyio.to_thread.run_sync(
                partial(decode_audio, cached, sample_rate=rate)
            )
            if samples.size == 0:
                continue
            mixed = samples if mixed is None else _add_aligned(mixed, samples)
        if mixed is None or mixed.size == 0:
            return None
        peak = float(np.max(np.abs(mixed)))
        if peak > 0:
            mixed = mixed * (0.95 / peak)

        relative = "analysis/audio/program-mix.wav"
        local = root / relative
        await anyio.to_thread.run_sync(partial(_write_wav, local, mixed, rate))
        size = await anyio.to_thread.run_sync(partial(_file_size, local))
        handle = cast(
            BinaryIO, await anyio.to_thread.run_sync(partial(local.open, "rb"))
        )
        try:
            # The row records the workspace-relative path; the object key needs
            # the datasets prefix on top, exactly like every other source read.
            result = await self._store.put_stream(
                analysis_key(prefix, "audio/program-mix.wav"),
                handle,
                size_hint=size,
            )
        finally:
            with anyio.CancelScope(shield=True), suppress(Exception):
                await anyio.to_thread.run_sync(handle.close)

        try:
            async with self._uow.transaction():
                row = await self._uow.repo(SourceRepository).add(
                    Source(
                        episode_id=episode.id,
                        kind="mixed",
                        key="program-mix",
                        path=f"{workspace_relative(prefix)}/{relative}",
                        sha256=result.sha256,
                        sample_rate=rate,
                        channels=1,
                    )
                )
        except IntegrityError:
            # A concurrent analysis/transcription won the insert; its row is
            # the same artifact.
            existing = await self._sources(episode.id)
            return next(
                (source for source in existing if source.kind == "mixed"), None
            )
        return row

    # ------------------------------------------------------------------ voiceprints

    async def embed_voices(
        self, episode_id: UUID, progress: Progress | None = None
    ) -> list[dict[str, Any]]:
        """Embed per-window voiceprints per cluster and pool each centroid.

        Each cluster's turns (in time order) are cut into
        ``settings.voice_window_s`` windows cut from same-cluster turns
        joined across pauses up to ``settings.voice_join_gap_s`` (see
        :func:`_voice_windows_detailed`; sub-minimum tails are absorbed
        into the previous window, not dropped) and at most
        ``settings.voice_max_windows`` windows spread evenly over the
        cluster's speech timeline are kept (see :func:`_voice_windows`).
        When ``settings.voice_crosstalk_gate_db`` is set, every mic
        cluster's windows must additionally dominate *all* other mic
        sources at the same timestamps (see :func:`_apply_crosstalk_gate`);
        the cluster-owning mic sources are pre-decoded before the loop so
        no mic escapes gating because of processing order.
        Surviving windows are embedded, unit-normalised and pooled with a
        robust trimmed quality-weighted mean (see :func:`_pool_voice_windows`).

        ``analysis/voiceprints.json`` entries keep ``cluster``/``model``/
        ``dim``/``quality``/``vector`` for the existing consumers and add
        ``windows``: one ``{start_s, end_s, duration_s, quality, vector}``
        per window that contributed to the pooled centroid. The entry
        ``quality`` combines the weighted mean of the surviving windows'
        quality factors (see :func:`_voice_window_quality`) with an
        evidence-amount factor over the surviving speech
        (``min(1, surviving_speech_s / (4 * voice_window_s))``, see
        :func:`_voice_evidence_factor`), clamped to [0, 1]; it supersedes
        the former ``total_speech / 8`` definition and the intermediate
        weighted-mean-only definition, which saturated at 1.0 for clean
        full-length windows however little speech a cluster had.
        """

        report = progress or _noop_progress
        episode = await self._episode(episode_id)
        sources = await self._sources(episode.id)
        turns = await self._uow.repo(SpeakerTurnRepository).list_for_episode(episode.id)
        source_refs = [_SourceRef.of(source) for source in sources]
        turn_data = [
            SpeakerTurnData(
                cluster=turn.cluster,
                start_s=float(cast(Any, turn.start_s)),
                end_s=float(cast(Any, turn.end_s)),
                confidence=float(cast(Any, turn.confidence)),
                overlap=bool(turn.overlap),
            )
            for turn in turns
        ]
        root, prefix = await self._workspace_ref(episode, sources)
        entries: list[dict[str, Any]] = []
        await self._uow.end_read_transaction()
        if not turn_data:
            await self._write_analysis(
                "voiceprints.json", entries, root=root, workspace_prefix=prefix
            )
            await report(1.0, "no speaker turns to embed")
            return entries

        await self._ensure_audio_caches(
            root, source_refs, workspace_prefix=prefix, digest_sources=source_refs
        )
        embedder = self._make_voice_embedder()
        dimension = int(getattr(embedder, "dimension", 0) or 0)
        errors = embedder_dimension_errors("voice", dimension)
        if errors:
            raise InvalidOperationError("; ".join(errors))
        model = str(getattr(embedder, "name", "") or settings.voice_backend)

        grouped: dict[str, list[SpeakerTurnData]] = defaultdict(list)
        for turn in turn_data:
            grouped[turn.cluster].append(turn)

        decoded: dict[UUID, np.ndarray] = {}
        failed_sources: set[UUID] = set()

        async def decode_source(
            source: _SourceRef, cluster: str
        ) -> np.ndarray | None:
            cached = decoded.get(source.id)
            if cached is not None:
                return cached
            if source.id in failed_sources:
                return None
            try:
                async with pinned_source_path(
                    self._store,
                    self._cache,
                    [source],
                    source.id,
                    digest_sources=source_refs,
                ) as master:
                    path, stream_index = await self._audio_input(
                        root, source, workspace_prefix=prefix, master_path=master
                    )
                    loaded = await anyio.to_thread.run_sync(
                        partial(decode_audio, stream_index=stream_index), path
                    )
            except (OSError, ValueError) as exc:
                logger.warning("cannot decode audio for cluster %s: %s", cluster, exc)
                failed_sources.add(source.id)
                return None
            samples = np.asarray(loaded, dtype=np.float32)
            decoded[source.id] = samples
            return samples

        gate_db = settings.voice_crosstalk_gate_db
        mic_source_ids = {
            ref.id for ref in source_refs if ref.kind == "mic"
        }
        if gate_db is not None:
            # Pre-decode every cluster-owning mic source so each mic
            # cluster is gated against all other decoded mics, regardless
            # of sorted processing order (``decoded`` retains every
            # source's samples for the call either way).
            owning_mics: dict[UUID, _SourceRef] = {}
            for cluster in grouped:
                owner = self._source_for_cluster(source_refs, cluster)
                if owner is not None and owner.id in mic_source_ids:
                    owning_mics[owner.id] = owner
            for owner in sorted(owning_mics.values(), key=lambda ref: ref.key):
                await decode_source(owner, f"mic:{owner.key}")

        total = max(1, len(grouped))
        for index, (cluster, cluster_turns) in enumerate(sorted(grouped.items())):
            source = self._source_for_cluster(source_refs, cluster)
            if source is None:
                logger.warning("no audio source for cluster %s", cluster)
                continue
            samples = await decode_source(source, cluster)
            if samples is None:
                continue

            window_batch = _voice_windows_detailed(
                cluster_turns,
                window_s=settings.voice_window_s,
                min_window_s=settings.voice_min_window_s,
                max_windows=settings.voice_max_windows,
                other_turns=[turn for turn in turn_data if turn.cluster != cluster],
                join_gap_s=settings.voice_join_gap_s,
            )
            windows = window_batch.windows
            if gate_db is not None and source.kind == "mic":
                others = [
                    decoded_samples
                    for source_id, decoded_samples in decoded.items()
                    if source_id != source.id and source_id in mic_source_ids
                ]
                if others:
                    kept_windows = _apply_crosstalk_gate(
                        windows, samples, others, gate_db
                    )
                    logger.info(
                        "voice crosstalk gate for cluster %s: kept %d of %d windows",
                        cluster,
                        len(kept_windows),
                        len(windows),
                    )
                    windows = kept_windows
            # Slice each window out of the decoded samples; a window running
            # past the decoded tail (or rounding to nothing) is dropped here
            # so ``windows`` stays aligned with the embedded utterances.
            utterances: list[np.ndarray] = []
            sliced_windows: list[_VoiceWindow] = []
            for window in windows:
                start_index = max(
                    0, int(round(window.start_s * DEFAULT_SAMPLE_RATE))
                )
                end_index = min(
                    samples.size, int(round(window.end_s * DEFAULT_SAMPLE_RATE))
                )
                # One sample of slack absorbs index rounding at the minimum.
                if end_index - start_index < max(
                    1,
                    int(round(settings.voice_min_window_s * DEFAULT_SAMPLE_RATE)) - 1,
                ):
                    continue
                utterances.append(samples[start_index:end_index].copy())
                if end_index < int(round(window.end_s * DEFAULT_SAMPLE_RATE)):
                    window = replace(window, end_s=end_index / DEFAULT_SAMPLE_RATE)
                sliced_windows.append(window)
            if not utterances:
                logger.info(
                    "no usable voice windows for cluster %s: turns=%d windows=%d",
                    cluster,
                    len(cluster_turns),
                    len(windows),
                )
                continue

            vectors = [np.asarray(vector, dtype=np.float32) for vector in await embedder.embed(utterances)]
            if any(vector.size != dimension for vector in vectors):
                raise InvalidOperationError(
                    f"{model} returned vectors that do not match dimension {dimension}"
                )
            pooled = _pool_voice_windows(
                vectors, sliced_windows, window_s=settings.voice_window_s
            )
            window_entries = [
                {
                    "start_s": round(sliced_windows[index].start_s, 4),
                    "end_s": round(sliced_windows[index].end_s, 4),
                    "duration_s": round(sliced_windows[index].duration_s, 4),
                    "quality": round(
                        _voice_window_quality(
                            sliced_windows[index], settings.voice_window_s
                        ),
                        4,
                    ),
                    "vector": pooled.unit_vectors[index].tolist(),
                }
                for index in pooled.kept_indices
            ]
            entries.append(
                {
                    "cluster": cluster,
                    "model": model,
                    "dim": dimension,
                    "quality": round(pooled.quality, 4),
                    "vector": pooled.vector.tolist(),
                    "window_stats": window_batch.stats,
                    "windows": window_entries,
                }
            )
            await report(
                0.05 + 0.9 * (index + 1) / total,
                f"embedded {cluster}",
            )

        entries.sort(key=lambda entry: str(entry["cluster"]))
        await self._write_analysis(
            "voiceprints.json", entries, root=root, workspace_prefix=prefix
        )
        return entries

    # ------------------------------------------------------------------ active speaker

    async def _load_asd_partial(
        self,
        workspace_prefix: str,
        fingerprint: str,
        tracks: Sequence[_TrackRef],
        *,
        partial_filename: str = "asd.partial.json",
    ) -> tuple[dict[UUID, dict[str, Any]], dict[UUID, float]]:
        """Completed per-track entries from an interrupted detect_asd run.

        Only entries stored under the same resume fingerprint count;
        anything else (missing, malformed, stale fingerprint) yields
        empty maps and the caller re-scores from scratch. Each entry
        is also cross-checked against its DB track (source match,
        origin inside the track interval, finite scores); mismatches
        are dropped so a stale or edited partial can never inject
        foreign frames into the final assembly. ``partial_filename``
        selects the scope's partial file (see ``_ASD_PARTIAL_FILENAMES``).
        """

        key = analysis_key(workspace_prefix, partial_filename)
        if await self._store.head(key) is None:
            return {}, {}
        try:
            payload = json.loads(await _get_store_text(self._store, key))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            logger.warning("ignoring malformed ASD partial file: %s", exc)
            return {}, {}
        if not isinstance(payload, dict) or payload.get("fingerprint") != fingerprint:
            return {}, {}
        scores: dict[UUID, float] = {}
        raw_scores = payload.get("scores")
        if isinstance(raw_scores, list):
            for item in raw_scores:
                if not isinstance(item, dict):
                    continue
                try:
                    score_id = UUID(str(item["track_id"]))
                    value = float(item["score"])
                except (KeyError, TypeError, ValueError):
                    continue
                if math.isfinite(value):
                    scores[score_id] = value
        by_id = {track.id: track for track in tracks}
        done: dict[UUID, dict[str, Any]] = {}
        raw_tracks = payload.get("tracks")
        if not isinstance(raw_tracks, list):
            return {}, {}
        for entry in raw_tracks:
            if not isinstance(entry, dict):
                continue
            raw_values = entry.get("frame_scores")
            start_raw = entry.get("start_s")
            if (
                not isinstance(raw_values, list)
                or isinstance(start_raw, bool)
                or not isinstance(start_raw, (int, float))
                or not math.isfinite(float(start_raw))
            ):
                continue
            try:
                track_id = UUID(str(entry["track_id"]))
                source_id = UUID(str(entry["source_id"]))
            except (KeyError, TypeError, ValueError):
                continue
            track_ref = by_id.get(track_id)
            if track_ref is None or track_id in done:
                continue
            if (
                source_id != track_ref.source_id
                or not (
                    track_ref.start_s - ASD_TIME_EPSILON
                    <= float(start_raw)
                    <= track_ref.end_s + ASD_TIME_EPSILON
                )
            ):
                logger.warning(
                    "dropping ASD partial entry for track %s: does not "
                    "match the DB track (source/interval)",
                    track_id,
                )
                continue
            values: list[float] = []
            valid = True
            for value in raw_values:
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(float(value))
                ):
                    valid = False
                    break
                values.append(float(value))
            if not valid:
                continue
            end_raw = entry.get("end_s")
            end_s = (
                float(end_raw)
                if isinstance(end_raw, (int, float))
                and not isinstance(end_raw, bool)
                and math.isfinite(float(end_raw))
                else float(start_raw) + len(values) / ASD_FPS
            )
            done[track_id] = {
                "source_id": str(source_id),
                "track_id": str(track_id),
                "start_s": float(start_raw),
                "end_s": end_s,
                "fps": 25,
                "frame_scores": values,
            }
            scores.setdefault(
                track_id, float(np.mean(values)) if values else 0.0
            )
        return done, scores

    async def _score_asd_scope(
        self,
        *,
        episode_duration_s: float | None,
        root: Path,
        prefix: str,
        scoped_angles: list[_SourceRef],
        by_source: dict[UUID, list[_TrackRef]],
        ordered_ids: list[UUID],
        fingerprint: str,
        partial_filename: str,
        report: Progress,
    ) -> tuple[dict[UUID, dict[str, Any]], dict[UUID, float], dict[UUID, list[float]]]:
        """Score one ASD scope's tracks, resuming from its partial file.

        The per-angle chunk-streaming loop shared by every scope: angles
        are visited in key order, completed tracks resume from the scope
        partial under ``fingerprint``, and each finished track rewrites
        the partial before progress is reported, so a kill loses at most
        the track in flight.
        """

        # One crop provider per angle: the source frame rate is probed once and
        # reused for every track of that angle. All providers feed the single
        # scorer this call builds. The scored angles stay pinned in the
        # working-set cache while ffprobe/crops/decode read them.
        scored_angles = [source for source in scoped_angles if by_source.get(source.id)]
        frames_by_track: dict[UUID, list[float]] = {}
        scoped_tracks = [
            track
            for source in scoped_angles
            for track in by_source.get(source.id, [])
        ]
        # Incremental persistence: after each track, the completed entries
        # are rewritten to this scope's partial file under its resume
        # fingerprint (model + score-affecting config + scoped track set).
        # A timeout/cancel loses at most the track in flight; a re-run
        # under the same fingerprint skips completed tracks.
        done, done_scores = await self._load_asd_partial(
            prefix, fingerprint, scoped_tracks, partial_filename=partial_filename
        )

        async def write_partial() -> None:
            await self._write_analysis(
                partial_filename,
                {
                    "fingerprint": fingerprint,
                    "tracks": [done[tid] for tid in ordered_ids if tid in done],
                    "scores": [
                        {"track_id": str(tid), "score": done_scores[tid]}
                        for tid in ordered_ids
                        if tid in done_scores
                    ],
                },
                root=root,
                workspace_prefix=prefix,
            )

        async with pinned_source_paths(
            self._store, self._cache, scored_angles
        ) as paths:
            providers: dict[
                UUID,
                Callable[[Sequence[FaceTrackData]], Iterable[ClusterChunk]],
            ] = {}
            # Tracked crops are opt-in (``asd_tracked_crops``, default off):
            # when enabled a stored detection may be used only within the
            # effective face-sampling interval of the target timestamp,
            # capped at 2.0 s by the provider regardless of that interval.
            sampling_every_s, _ = _face_sampling(episode_duration_s)
            for source in scored_angles:
                path = paths[source.id]
                info = await probe_async(path)
                source_fps = info.video.fps if info.video is not None else 0.0
                providers[source.id] = make_track_cluster_provider(
                    path,
                    fps=ASD_FPS,
                    source_fps=source_fps,
                    sampling_interval_s=sampling_every_s,
                    tracked_crops=settings.asd_tracked_crops,
                )
            scorer: ActiveSpeakerDetector | None = None
            total_tracks = max(1, len(ordered_ids))
            completed_count = 0

            for source in scoped_angles:
                source_tracks = by_source.get(source.id, [])
                if not source_tracks or not providers:
                    continue
                path = paths[source.id]
                # Resumed tracks keep their stored scores; pending tracks
                # are decoded below in overlap-connected clusters with
                # one capture per cluster (see the cluster chunk provider
                # in app/media/crops.py).
                pending: list[tuple[_TrackRef, FaceTrackData]] = []
                for track in source_tracks:
                    if track.id in done:
                        frames_by_track[track.id] = [
                            float(score)
                            for score in done[track.id]["frame_scores"]
                        ]
                        completed_count += 1
                        await report(
                            0.1 + 0.8 * completed_count / total_tracks,
                            f"active-speaker track {completed_count}/"
                            f"{total_tracks} (resumed)",
                        )
                        continue
                    pending.append(
                        (
                            track,
                            FaceTrackData(
                                source_id=track.source_id,
                                start_s=track.start_s,
                                end_s=track.end_s,
                                cx=track.cx,
                                cy=track.cy,
                                w=track.w,
                                h=track.h,
                                quality=track.quality,
                                detections=track.detections,
                            ),
                        )
                    )
                if not pending:
                    continue
                if scorer is None:
                    scorer = self._make_asd_scorer(providers)
                # Decode the angle's audio once for its pending tracks: an
                # angle whose tracks all resumed needs no decode at all.
                samples = await decode_audio_async(
                    path, sample_rate=DEFAULT_SAMPLE_RATE
                )
                pending_scores: dict[UUID, list[float]] = {
                    track.id: [] for track, _data in pending
                }
                by_identity: dict[int, _TrackRef] = {
                    id(data): track for track, data in pending
                }
                finished_ids: set[UUID] = set()

                async def finish_track(
                    track: _TrackRef, frame_scores: list[float]
                ) -> None:
                    nonlocal completed_count
                    frames_by_track[track.id] = frame_scores
                    done[track.id] = {
                        "source_id": str(track.source_id),
                        "track_id": str(track.id),
                        "start_s": float(track.start_s),
                        "end_s": float(track.start_s) + len(frame_scores) / ASD_FPS,
                        "fps": 25,
                        "frame_scores": frame_scores,
                    }
                    if frame_scores:
                        done_scores[track.id] = float(np.mean(frame_scores))
                    else:
                        logger.warning(
                            "active speaker backend returned no frame scores for "
                            "track %s",
                            track.id,
                        )
                        done_scores[track.id] = 0.0
                    # Persist before reporting: a failure from here on
                    # loses at most the remaining in-flight tracks, never
                    # this one.
                    await write_partial()
                    completed_count += 1
                    await report(
                        0.1 + 0.8 * completed_count / total_tracks,
                        f"active-speaker track {completed_count}/{total_tracks}",
                    )

                def resolve_track(
                    data: FaceTrackData,
                    *,
                    _by_identity: dict[int, _TrackRef] = by_identity,
                    _pending: list[tuple[_TrackRef, FaceTrackData]] = pending,
                    _finished_ids: set[UUID] = finished_ids,
                ) -> _TrackRef | None:
                    ref = _by_identity.get(id(data))
                    if ref is not None:
                        return ref
                    # Fallback for providers that rebuild track objects:
                    # match on the full geometry of a pending track.
                    for candidate, candidate_data in _pending:
                        if candidate.id in _finished_ids:
                            continue
                        if (
                            candidate_data.source_id == data.source_id
                            and candidate_data.start_s == data.start_s
                            and candidate_data.end_s == data.end_s
                            and candidate_data.cx == data.cx
                            and candidate_data.cy == data.cy
                            and candidate_data.w == data.w
                            and candidate_data.h == data.h
                        ):
                            return candidate
                    return None

                # Stream the angle's pending tracks cluster by cluster
                # (30 s chunks at 25 fps): score each chunk as its crops
                # arrive and keep only the scores, so a full-length track
                # never materialises as one crop/feature array. Chunk
                # starts sit on the track grid, so concatenated frame i
                # belongs at track.start_s + i / ASD_FPS.
                for event in providers[source.id]([data for _track, data in pending]):
                    ref = resolve_track(event.track)
                    if ref is None:
                        logger.warning(
                            "ignoring ASD chunk for unknown track (source %s, "
                            "start %s)",
                            event.track.source_id,
                            event.track.start_s,
                        )
                        continue
                    if event.crops is None:
                        if ref.id not in finished_ids:
                            finished_ids.add(ref.id)
                            await finish_track(ref, pending_scores[ref.id])
                        continue
                    chunk_data = FaceTrackData(
                        source_id=ref.source_id,
                        start_s=float(event.start_s),
                        end_s=float(event.start_s) + len(event.crops) / ASD_FPS,
                        cx=ref.cx,
                        cy=ref.cy,
                        w=ref.w,
                        h=ref.h,
                        quality=ref.quality,
                        detections=ref.detections,
                    )
                    chunk_scores = await scorer.frame_scores(
                        chunk_data, path, crops=event.crops, samples=samples
                    )
                    pending_scores[ref.id].extend(
                        float(score) for score in chunk_scores
                    )
                # The cluster provider finishes every pending track; this
                # only guards a provider that ends early.
                for track, _data in pending:
                    if track.id not in finished_ids and track.id not in done:
                        await finish_track(track, pending_scores[track.id])
        return done, done_scores, frames_by_track

    async def detect_asd(
        self,
        episode_id: UUID,
        progress: Progress | None = None,
        *,
        scope: str = "all",
    ) -> list[dict[str, Any]]:
        """Score face tracks and fuse ASD into speaker turns, by scope.

        ``scope`` selects the angle subset: ``"all"`` (the default, and the
        historical behavior) scores every angle, ``"program"`` only the
        program angle (``role == "program"``, else the first angle by key),
        and ``"others"`` every remaining angle. Each scope resumes from
        its own partial file under its own fingerprint (see
        ``_asd_resume_fingerprint``).

        A program or all run publishes its scope's entries as a gated
        union with any still-valid carried-over entries (see
        ``_publish_asd_union``) and fuses the program angle's frames into
        ``speaker_turn.asd_score``/``face_track_id`` through ``_fuse_asd``. An
        others run instead merges its entries into the existing
        ``asd.json`` the same way and neither fuses nor
        clears: fusion reads the program angle only, so the turns
        already carry the final values. A failed program run records
        the error payload and clears stale turn scores via
        ``_record_asd_failure`` before re-raising; the caller of an all
        run (analyze) keeps that duty, and an others failure leaves
        turns and the published scores untouched. The publish
        read-modify-write runs under the episode row lock
        (``EpisodeRepository.lock``), the transcribe-publication
        precedent, so a concurrent standalone run cannot lose a merge
        or have its write clobbered by a stale snapshot.
        """

        if scope not in ("program", "others", "all"):
            raise InvalidOperationError(
                f"unknown ASD scope {scope!r}; "
                "expected 'program', 'others' or 'all'"
            )
        report = progress or _noop_progress
        episode = await self._episode(episode_id)
        sources = await self._sources(episode.id)
        tracks = await self._uow.repo(FaceTrackRepository).list_for_episode(episode.id)
        root, prefix = await self._workspace_ref(episode, sources)
        angles = sorted(
            (_SourceRef.of(source) for source in sources if source.kind == "angle"),
            key=lambda source: source.key,
        )
        track_refs = [_TrackRef.of(track) for track in tracks]
        episode_key = episode.id
        await self._uow.end_read_transaction()
        if not angles:
            if scope == "others":
                # Nothing to score or merge, and others never fuses or
                # rewrites the published payload on its own.
                await report(1.0, "no angle sources to score")
                return []
            async with self._uow.transaction():
                await self._uow.repo(EpisodeRepository).lock(episode_key)
                await self._write_analysis(
                    "asd.json",
                    {"scores": [], "tracks": []},
                    root=root,
                    workspace_prefix=prefix,
                )
                await self._fuse_asd(episode_key, program_id=None, tracks=[], frames={})
            for stale_partial in _ASD_PARTIAL_FILENAMES.values():
                with suppress(Exception):
                    await self._store.delete(analysis_key(prefix, stale_partial))
            await report(1.0, "no angle sources to score")
            return []

        by_source: dict[UUID, list[_TrackRef]] = defaultdict(list)
        for track in track_refs:
            by_source[track.source_id].append(track)
        program = _resolve_program_angle(angles)
        if scope == "program":
            scoped_angles = [program]
        elif scope == "others":
            scoped_angles = [source for source in angles if source.id != program.id]
        else:
            scoped_angles = angles
        scoped_ids = {source.id for source in scoped_angles}
        scoped_tracks = [
            track for track in track_refs if track.source_id in scoped_ids
        ]
        ordered_ids = [
            track.id
            for source in scoped_angles
            for track in by_source.get(source.id, [])
        ]
        fingerprint = _asd_resume_fingerprint(
            scoped_tracks, duration_s=episode.duration_s, scope=scope
        )
        partial_filename = _ASD_PARTIAL_FILENAMES[scope]

        try:
            done, done_scores, frames_by_track = await self._score_asd_scope(
                episode_duration_s=episode.duration_s,
                root=root,
                prefix=prefix,
                scoped_angles=scoped_angles,
                by_source=by_source,
                ordered_ids=ordered_ids,
                fingerprint=fingerprint,
                partial_filename=partial_filename,
                report=report,
            )
            # Assembly: every scored track exactly once, in deterministic
            # angle/track order, whether its scores came from this run or
            # a resumed partial.
            frame_entries = [done[tid] for tid in ordered_ids if tid in done]
            entries = [
                {"track_id": str(tid), "score": done_scores[tid]}
                for tid in ordered_ids
                if tid in done
            ]
            if scope == "others":
                await self._publish_asd_union(
                    episode_key,
                    root=root,
                    prefix=prefix,
                    angles=angles,
                    program_id=program.id,
                    track_refs=track_refs,
                    new_frame_entries=frame_entries,
                    new_scores={
                        str(tid): done_scores[tid]
                        for tid in ordered_ids
                        if tid in done
                    },
                    writer_scope="others",
                    writer_fingerprint=fingerprint,
                    duration_s=episode.duration_s,
                    partial_filename=partial_filename,
                )
            else:
                await self._publish_asd_union(
                    episode_key,
                    root=root,
                    prefix=prefix,
                    angles=angles,
                    program_id=program.id,
                    track_refs=track_refs,
                    new_frame_entries=frame_entries,
                    new_scores={
                        str(tid): done_scores[tid]
                        for tid in ordered_ids
                        if tid in done
                    },
                    writer_scope=scope,
                    writer_fingerprint=fingerprint,
                    duration_s=episode.duration_s,
                    partial_filename=partial_filename,
                    fuse_frames=frames_by_track,
                    fuse_tracks=[
                        track
                        for track in track_refs
                        if track.source_id == program.id
                    ],
                    fuse_origins={
                        track.id: float(track.start_s) for track in track_refs
                    },
                )
        except Exception as exc:
            if scope == "program":
                # The program pass owns fusion, so its failure owns the
                # stale-score clearing too (mirrors analyze's all-scope
                # recording); an others failure must leave the fused
                # turns and published program scores exactly as they are.
                detail = redact_paths(str(exc), settings.asd_model_path)
                await self._record_asd_failure(
                    episode_key,
                    episode=episode,
                    sources=sources,
                    error_type=type(exc).__name__,
                    message=detail,
                )
            raise
        await report(0.95 if frame_entries else 1.0, f"scored {len(entries)} tracks")
        return entries

    async def _read_gated_asd_entries(
        self,
        *,
        prefix: str,
        track_refs: list[_TrackRef],
        program_id: UUID,
        duration_s: float | None,
    ) -> tuple[
        dict[str, dict[str, Any]],
        dict[str, float],
        dict[str, Any] | None,
        dict[str, str],
    ]:
        """Validated carried-over entries and preserved error from asd.json.

        Caller must hold the episode lock. An existing entry is carried
        only when the payload fingerprint proves it was scored under
        the current generation for its scope (program entries under the
        program or all fingerprint, others entries under the others or
        all fingerprint) AND the entry cross-checks against its DB
        track (source match, origin inside the track interval, finite
        scores, no repeats) the way the resume-partial loader and the
        backfill validator check entries. Anything else is dropped
        with a warning, never silently trusted. Returns the validated
        frame entries and scores keyed by track id, the normalized
        preserved 'error' payload if the file carries one, and the
        expected per-scope fingerprints under current settings.
        Malformed or missing payloads yield empty maps.
        """

        key = analysis_key(prefix, "asd.json")
        program_refs = [track for track in track_refs if track.source_id == program_id]
        other_refs = [track for track in track_refs if track.source_id != program_id]
        expected = {
            "program": _asd_resume_fingerprint(
                program_refs, duration_s=duration_s, scope="program"
            ),
            "others": _asd_resume_fingerprint(
                other_refs, duration_s=duration_s, scope="others"
            ),
            "all": _asd_resume_fingerprint(
                track_refs, duration_s=duration_s, scope="all"
            ),
        }
        if await self._store.head(key) is None:
            return {}, {}, None, expected
        try:
            existing = json.loads(await _get_store_text(self._store, key))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            logger.warning(
                "ignoring malformed asd.json while publishing ASD: %s", exc
            )
            return {}, {}, None, expected
        if not isinstance(existing, dict):
            logger.warning("ignoring non-object asd.json while publishing ASD")
            return {}, {}, None, expected
        error: dict[str, Any] | None = None
        raw_error = existing.get("error")
        if raw_error is not None:
            if isinstance(raw_error, dict):
                error = {
                    "type": str(raw_error.get("type") or "Error"),
                    "message": str(raw_error.get("message") or ""),
                }
            else:
                error = {"type": "Error", "message": str(raw_error)}
        fingerprint = existing.get("fingerprint")
        if not isinstance(fingerprint, str):
            fingerprint = None
        trusted: set[str] = set()
        if fingerprint in (expected["program"], expected["all"]):
            trusted.add("program")
        if fingerprint in (expected["others"], expected["all"]):
            trusted.add("others")
        payload_scores: dict[str, float] = {}
        raw_scores = existing.get("scores")
        if isinstance(raw_scores, list):
            for item in raw_scores:
                if not isinstance(item, dict):
                    continue
                raw_score = item.get("score")
                if (
                    isinstance(item.get("track_id"), str)
                    and isinstance(raw_score, (int, float))
                    and not isinstance(raw_score, bool)
                    and math.isfinite(float(raw_score))
                ):
                    payload_scores[item["track_id"]] = float(raw_score)
        by_id = {track.id: track for track in track_refs}
        frame_by_id: dict[str, dict[str, Any]] = {}
        score_by_id: dict[str, float] = {}
        raw_tracks = existing.get("tracks")
        if isinstance(raw_tracks, list) and raw_tracks and not trusted:
            logger.warning(
                "dropping carried ASD entries: asd.json fingerprint does "
                "not match the current ASD generation"
            )
        if isinstance(raw_tracks, list):
            for raw in raw_tracks:
                if not isinstance(raw, dict):
                    continue
                raw_values = raw.get("frame_scores")
                start_raw = raw.get("start_s")
                if (
                    not isinstance(raw_values, list)
                    or isinstance(start_raw, bool)
                    or not isinstance(start_raw, (int, float))
                    or not math.isfinite(float(start_raw))
                ):
                    continue
                try:
                    track_id = UUID(str(raw["track_id"]))
                    source_id = UUID(str(raw["source_id"]))
                except (KeyError, TypeError, ValueError):
                    continue
                track_ref = by_id.get(track_id)
                track_key = str(track_id)
                if track_ref is None or track_key in frame_by_id:
                    continue
                if (
                    source_id != track_ref.source_id
                    or not (
                        track_ref.start_s - ASD_TIME_EPSILON
                        <= float(start_raw)
                        <= track_ref.end_s + ASD_TIME_EPSILON
                    )
                ):
                    logger.warning(
                        "dropping carried ASD entry for track %s: does not "
                        "match the DB track (source/interval)",
                        track_id,
                    )
                    continue
                values: list[float] = []
                valid = True
                for value in raw_values:
                    if (
                        isinstance(value, bool)
                        or not isinstance(value, (int, float))
                        or not math.isfinite(float(value))
                    ):
                        valid = False
                        break
                    values.append(float(value))
                if not valid:
                    continue
                scope_name = (
                    "program" if track_ref.source_id == program_id else "others"
                )
                if scope_name not in trusted:
                    continue
                end_raw = raw.get("end_s")
                end_s = (
                    float(end_raw)
                    if isinstance(end_raw, (int, float))
                    and not isinstance(end_raw, bool)
                    and math.isfinite(float(end_raw))
                    else float(start_raw) + len(values) / ASD_FPS
                )
                frame_by_id[track_key] = {
                    "source_id": str(source_id),
                    "track_id": track_key,
                    "start_s": float(start_raw),
                    "end_s": end_s,
                    "fps": 25,
                    "frame_scores": values,
                }
                if track_key in payload_scores:
                    score_by_id[track_key] = payload_scores[track_key]
                else:
                    score_by_id[track_key] = float(np.mean(values)) if values else 0.0
        return frame_by_id, score_by_id, error, expected

    async def _publish_asd_union(
        self,
        episode_id: UUID,
        *,
        root: Path,
        prefix: str,
        angles: list[_SourceRef],
        program_id: UUID,
        track_refs: list[_TrackRef],
        new_frame_entries: list[dict[str, Any]],
        new_scores: dict[str, float],
        writer_scope: str,
        writer_fingerprint: str,
        duration_s: float | None,
        partial_filename: str,
        fuse_frames: dict[UUID, list[float]] | None = None,
        fuse_tracks: list[_TrackRef] | None = None,
        fuse_origins: dict[UUID, float] | None = None,
    ) -> None:
        """Publish asd.json as a gated union under the episode lock.

        The existing payload is read inside the lock (never snapshotted
        before scoring), still-valid carried-over entries are
        preserved, and this run's entries overlay them by track id, so
        standalone scopes compose in either order without losing
        completed work. The published fingerprint claims only a
        generation the entries actually satisfy: the writer scope's
        fingerprint for single-scope entry sets, the all-scope
        fingerprint when both halves are present and validated, and
        the all writer's own fingerprint (today's behavior). An
        others publish preserves a carried 'error' signal (normalized)
        alongside its entries - it cannot cure a program failure - so
        backfill keeps failing loudly until a successful program/all
        publish supersedes the error. Fusion (program/all writers
        only) runs in the same transaction after the write; the scope
        partial is deleted only after that transaction commits, so a
        fuse or commit failure leaves the partial intact for resume.
        """

        by_source: dict[UUID, list[_TrackRef]] = defaultdict(list)
        for track in track_refs:
            by_source[track.source_id].append(track)
        ordered_ids = [
            track.id
            for source in angles
            for track in by_source.get(source.id, [])
        ]
        async with self._uow.transaction():
            await self._uow.repo(EpisodeRepository).lock(episode_id)
            carried_frame, carried_scores, preserved_error, expected = (
                await self._read_gated_asd_entries(
                    prefix=prefix,
                    track_refs=track_refs,
                    program_id=program_id,
                    duration_s=duration_s,
                )
            )
            if writer_scope != "others":
                preserved_error = None
            frame_by_id = dict(carried_frame)
            for entry in new_frame_entries:
                if isinstance(entry.get("track_id"), str):
                    frame_by_id[entry["track_id"]] = entry
            score_by_id = dict(carried_scores)
            score_by_id.update(new_scores)
            frame_entries: list[dict[str, Any]] = []
            entries: list[dict[str, Any]] = []
            for track_id in ordered_ids:
                track_key = str(track_id)
                merged_entry = frame_by_id.get(track_key)
                if merged_entry is None:
                    continue
                frame_entries.append(merged_entry)
                entries.append(
                    {"track_id": track_key, "score": score_by_id.get(track_key, 0.0)}
                )
            has_program = any(
                entry.get("source_id") == str(program_id) for entry in frame_entries
            )
            has_others = any(
                entry.get("source_id") != str(program_id) for entry in frame_entries
            )
            if writer_scope == "all":
                fingerprint = writer_fingerprint
            elif has_program and has_others:
                fingerprint = expected["all"]
            elif has_program:
                fingerprint = expected["program"]
            elif has_others:
                fingerprint = expected["others"]
            else:
                fingerprint = writer_fingerprint
            payload = _asd_payload(
                str(angles[0].id), fingerprint, frame_entries, entries
            )
            if preserved_error is not None:
                payload = {"error": preserved_error, **payload}
            await self._write_analysis(
                "asd.json", payload, root=root, workspace_prefix=prefix
            )
            if fuse_frames is not None:
                await self._fuse_asd(
                    episode_id,
                    program_id=program_id,
                    tracks=fuse_tracks or [],
                    frames=fuse_frames,
                    origins=fuse_origins,
                )
        with suppress(Exception):
            await self._store.delete(analysis_key(prefix, partial_filename))

    async def _fuse_asd(
        self,
        episode_id: UUID,
        *,
        program_id: UUID | None,
        tracks: Sequence[_TrackRef],
        frames: dict[UUID, list[float]],
        origins: dict[UUID, float] | None = None,
    ) -> int:
        """Write ``speaker_turn.asd_score`` and ``face_track_id`` in one transaction.

        Only the program angle's tracks and frame scores are considered; a
        turn with no overlapping track (or no frame inside it) gets ``None``
        for both. The turns are loaded inside the write transaction, not before
        it. Returns the number of turns linked to a face track.

        This is the single fusion path for :meth:`detect_asd` and
        :meth:`backfill_asd_face_tracks`: per-track scores are smoothed,
        competed and aggregated exactly as configured in the ``asd_*``
        settings (defaults reproduce the historical max-in-turn fusion).
        The stored ``asd.json`` frame scores stay raw, so a backfill
        re-applies the current settings exactly once.
        """

        prepared = _prepare_asd_frames(
            frames,
            tracks,
            smoothing_frames=settings.asd_smoothing_frames,
            competition=settings.asd_competition,
            origins=origins,
        )
        aggregation = settings.asd_aggregation
        linked = 0
        async with self._uow.transaction():
            turns = await self._uow.repo(SpeakerTurnRepository).list_for_episode(
                episode_id
            )
            for turn in turns:
                score, track_id = _turn_asd_score(
                    turn,
                    program_id,
                    tracks,
                    prepared,
                    aggregation=aggregation,
                    origins=origins,
                )
                turn.asd_score = score
                turn.face_track_id = track_id
                if track_id is not None:
                    linked += 1
        return linked

    async def backfill_asd_face_tracks(self, episode_id: UUID) -> int:
        """Re-link turns from ``analysis/asd.json`` without running inference.

        The stored per-frame scores are fused exactly like :meth:`detect_asd`,
        using the program angle's tracks from the database. No ASD scorer is
        constructed, so a changed turn set can be re-linked on CPU. Returns the
        number of turns linked to a face track.
        """

        episode = await self._episode(episode_id)
        sources = await self._sources(episode.id)
        angles = sorted(
            (source for source in sources if source.kind == "angle"),
            key=lambda source: source.key,
        )
        if not angles:
            raise InvalidOperationError(
                "the episode has no angle sources to backfill"
            )
        program = next(
            (source for source in angles if source.role == "program"), angles[0]
        )
        root, prefix = await self._workspace_ref(episode, sources)
        tracks = await self._uow.repo(FaceTrackRepository).list_for_episode(
            episode.id
        )
        program_tracks = [
            _TrackRef.of(track) for track in tracks if track.source_id == program.id
        ]
        episode_key = episode.id
        await self._uow.end_read_transaction()

        key = analysis_key(prefix, "asd.json")
        if await self._store.head(key) is None:
            raise InvalidOperationError(
                "analysis/asd.json is missing; run detect_asd first"
            )
        text = await _get_store_text(self._store, key)
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise InvalidOperationError(
                "analysis/asd.json is not valid JSON; run detect_asd first"
            ) from exc
        frames, origins = _program_frame_scores(
            payload, program_id=program.id, tracks=program_tracks
        )
        return await self._fuse_asd(
            episode_key,
            program_id=program.id,
            tracks=program_tracks,
            frames=frames,
            origins=origins,
        )

    # ------------------------------------------------------------------ optional face identity

    async def embed_faces(
        self, episode_id: UUID, progress: Progress | None = None
    ) -> list[UUID]:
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
        episode = await self._episode(episode_id)
        sources = await self._sources(episode.id)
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

        updates: list[tuple[UUID, list[float], str, int]] = []
        async with pinned_source_paths(
            self._store, self._cache, source_refs
        ) as source_paths:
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
                    pooled = _pool_face_vectors(vectors, qualities)
                    # Raw width before any storage padding, as exposed by
                    # the embedder (128 SFace / 512 ArcFace); embedders
                    # that only report the storage width fall back to it.
                    raw_dimension = int(
                        getattr(embedder, "output_dimension", 0) or dimension
                    )
                    updates.append(
                        (
                            track.id,
                            pooled.tolist(),
                            settings.face_embed_backend,
                            raw_dimension,
                        )
                    )
                await report(
                    0.05 + 0.9 * (index + 1) / total,
                    f"embedded {track.id}" if crops else f"skipped {track.id}",
                )

        # A track with no accepted sample is skipped, leaving its stored value
        # untouched. Embeddings are only applied in the write phase.
        async with self._uow.transaction():
            repository = self._uow.repo(FaceTrackRepository)
            for track_id, embedding, embedding_model, embedding_dim in updates:
                row = await repository.require(track_id)
                row.embedding = embedding
                row.embedding_model = embedding_model
                row.embedding_dim = embedding_dim
        return [track_id for track_id, _, _, _ in updates]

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

    # ------------------------------------------------------------------ speaker resolution

    async def refresh_speaker_resolution(self, episode_id: UUID) -> None:
        """Best-effort re-resolution after an attribution-changing stage.

        Voice embeddings, ASD scores and face assignments all change what
        the resolution precedence chain would decide, and diarize runs
        *before* embed_voices/detect_asd in the analyze pipeline --
        without this tail the materialised attribution goes stale the
        moment a later stage lands. Same boundary as the speaker audit:
        a failure is logged and swallowed (prior materialised rows stay
        in place) because the stage that already committed must not fail
        for a downstream recompute. Re-resolution is idempotent and
        never touches manual evidence rows.
        """

        try:
            await self.resolve_speaker_turns(episode_id)
        except Exception:
            logger.exception(
                "speaker resolution refresh failed for episode %s", episode_id
            )

    async def resolve_speaker_turns(
        self, episode_id: UUID
    ) -> SpeakerResolutionOutcome:
        """Resolve every turn of an episode to a person, with evidence.

        Precedence per turn (app.services.speaker_evidence.decide_turn):
        manual override, confirmed mic match, margin-gated voiceprint,
        face-voice interval overlap, materialised ASD score, else
        unattributed. Auto evidence rows are regenerated wholesale;
        manual rows are operator-owned and survive untouched. The
        materialised columns on speaker_turn are rewritten in the same
        transaction as the evidence rows.
        """

        episode = await self._episode(episode_id)
        sources = await self._sources(episode.id)
        _root, prefix = await self._workspace_ref(episode, sources)
        turns = await self._uow.repo(SpeakerTurnRepository).list_for_episode(episode.id)
        run_id = new_uuid7()
        if not turns:
            return SpeakerResolutionOutcome(
                run_id=run_id, total_turns=0, by_kind={}, unattributed=0
            )
        floor, margin_bar, threshold_source = await resolve_match_thresholds(
            self._uow, None
        )
        people = await self._uow.repo(PersonRepository).search(
            show_id=episode.show_id, limit=500
        )
        names = {person.id: person.name for person in people}
        matches = await self._uow.repo(PersonMatchRepository).list_for_episode(
            episode.id
        )
        confirmed_mic: dict[str, UUID] = {
            match.cluster: match.person_id
            for match in matches
            if match.confirmed
            and match.person_id is not None
            and match.cluster.startswith("mic:")
        }
        face_matches = await self._uow.repo(
            FaceIdentityMatchRepository
        ).list_for_episode(episode.id)
        track_person: dict[UUID, UUID] = {
            row.face_track_id: row.person_id
            for row in face_matches
            if row.confirmed and row.person_id is not None
        }
        face_tracks = await self._uow.repo(FaceTrackRepository).list_for_episode(
            episode.id
        )
        source_keys = {source.id: source.key for source in sources}
        assigned_tracks: list[tuple[UUID, str, float, float]] = [
            (
                track_person[track.id],
                source_keys.get(track.source_id, str(track.source_id)),
                float(cast(Any, track.start_s)),
                float(cast(Any, track.end_s)),
            )
            for track in face_tracks
            if track.id in track_person
        ]
        evidence_repo = self._uow.repo(TurnSpeakerEvidenceRepository)
        manual_rows = await evidence_repo.manual_for_turns([turn.id for turn in turns])
        # Voice windows / enrolled prints load lazily: episodes whose
        # turns all resolve at the mic step never touch the artifact.
        voice_state: dict[str, Any] = {"loaded": False, "error": None}
        windows_by_cluster: dict[str, list[tuple[float, float, list[float], float]]] = {}
        enrolled: dict[UUID, tuple[str, Sequence[float], str]] = {}

        async def load_voice_evidence() -> None:
            if voice_state["loaded"]:
                return
            voice_state["loaded"] = True
            try:
                entries = await load_voiceprint_entries_from_store(
                    self._store, prefix
                )
            except InvalidOperationError as exc:
                voice_state["error"] = str(exc)
                logger.warning(
                    "voiceprint artifact unreadable for episode %s: %s", episode.id, exc
                )
                return
            if not entries:
                voice_state["error"] = "voiceprints artifact missing"
                return
            for entry in entries:
                cluster = entry.get("cluster")
                if not isinstance(cluster, str):
                    continue
                windows: list[tuple[float, float, list[float], float]] = []
                raw_windows = entry.get("windows")
                if isinstance(raw_windows, list):
                    for raw in raw_windows:
                        if not isinstance(raw, dict):
                            continue
                        vector = raw.get("vector")
                        start_s = raw.get("start_s")
                        end_s = raw.get("end_s")
                        if not isinstance(vector, list) or not _is_number(start_s):
                            continue
                        if not _is_number(end_s):
                            continue
                        quality = raw.get("quality")
                        windows.append(
                            (
                                float(cast(Any, start_s)),
                                float(cast(Any, end_s)),
                                [float(value) for value in vector if _is_number(value)],
                                float(cast(Any, quality)) if _is_number(quality) else 1.0,
                            )
                        )
                windows_by_cluster[cluster] = windows
            models = {
                str(entry["model"])
                for entry in entries
                if isinstance(entry.get("model"), str) and entry.get("model")
            }
            prints_by_person: dict[UUID, list[Sequence[float]]] = defaultdict(list)
            print_models: dict[UUID, str] = {}
            for model in sorted(models):
                for person_id, _name, embedding in await self._uow.repo(
                    VoiceprintRepository
                ).list_for_show(episode.show_id, model):
                    prints_by_person[person_id].append(embedding)
                    print_models[person_id] = model
            for person_id, embeddings in prints_by_person.items():
                pooled = pool_window_vectors([(vector, 1.0) for vector in embeddings])
                if pooled is not None and person_id in names:
                    enrolled[person_id] = (names[person_id], pooled, print_models[person_id])

        decisions: list[tuple[SpeakerTurn, TurnDecision, dict[str, str], dict[str, str]]] = []
        by_kind: dict[str, int] = defaultdict(int)
        for turn in turns:
            start_s = float(cast(Any, turn.start_s))
            end_s = float(cast(Any, turn.end_s))
            manual_row = manual_rows.get(turn.id)
            if manual_row is not None and manual_row.person_id is not None:
                manual_person = manual_row.person_id
                decision = decide_turn(
                    manual=manual_assessment(
                        manual_person, names.get(manual_person)
                    )
                )
                decisions.append((turn, decision, {}, {}))
                by_kind[decision.kind] += 1
                continue
            mic_person_id = confirmed_mic.get(turn.cluster)
            mic = (
                mic_assessment(mic_person_id, names.get(mic_person_id))
                if mic_person_id is not None
                else None
            )
            absent: dict[str, str] = {}
            if mic is None:
                absent["mic"] = (
                    "cluster_not_mic"
                    if not turn.cluster.startswith("mic:")
                    else "mic_unconfirmed_or_unassigned"
                )
                await load_voice_evidence()
                if voice_state["error"] is not None and not windows_by_cluster:
                    absent["voiceprint"] = "artifact_unavailable"
                window_vectors = [
                    (vector, quality)
                    for w_start, w_end, vector, quality in windows_by_cluster.get(
                        turn.cluster, []
                    )
                    if _window_covers_turn(w_start, w_end, start_s, end_s)
                ]
                voiceprint = voiceprint_assessment(
                    window_vectors,
                    enrolled,
                    floor=floor,
                    margin_bar=margin_bar,
                    threshold_source=threshold_source,
                )
                if voiceprint is None:
                    absent["voiceprint"] = (
                        "no_enrolled_voiceprints"
                        if not enrolled
                        else "no_stored_windows_in_turn"
                    )
            else:
                voiceprint = None
            face_voice = None
            if mic is None and (voiceprint is None or not voiceprint.accepted):
                fractions = face_voice_fractions(start_s, end_s, assigned_tracks)
                face_voice = face_voice_assessment(fractions, names)
                if face_voice is None:
                    absent["face_voice"] = "no_assigned_face_track_overlap"
            asd = None
            if (
                mic is None
                and (voiceprint is None or not voiceprint.accepted)
                and (face_voice is None or not face_voice.accepted)
            ):
                asd_score = (
                    float(cast(Any, turn.asd_score))
                    if turn.asd_score is not None
                    else None
                )
                asd_person_id = (
                    track_person.get(turn.face_track_id)
                    if turn.face_track_id is not None
                    else None
                )
                asd = asd_assessment(
                    asd_score,
                    asd_person_id,
                    names.get(asd_person_id) if asd_person_id is not None else None,
                )
                if asd is None:
                    absent["asd"] = "no_materialised_asd_score"
            decision = decide_turn(
                mic=mic, voiceprint=voiceprint, face_voice=face_voice, asd=asd
            )
            fingerprints = {
                "mic": f"mic-confirm:{turn.cluster}",
                "voiceprint": (
                    f"voiceprint:{voiceprint.detail.get('model', 'none')}"
                    f":floor={floor}:margin={margin_bar}:src={threshold_source}"
                    if voiceprint is not None
                    else "voiceprint:unavailable"
                ),
                "face_voice": "face-voice:interval-overlap:v1:min_fraction=0.5",
                "asd": f"asd:floor={ASD_CORROBORATION_FLOOR}:materialised-top-track",
                UNATTRIBUTED_KIND: "unattributed:v1",
            }
            decisions.append((turn, decision, absent, fingerprints))
            by_kind[decision.kind] += 1
        async with self._uow.transaction():
            await evidence_repo.delete_auto_for_episode(episode.id)
            for turn, decision, absent, fps_map in decisions:
                if decision.kind == "manual":
                    turn.resolved_person_id = decision.person_id
                    turn.resolution_confidence = decision.confidence
                    turn.resolution_kind = "manual"
                    continue
                absent_clean = absent
                summary = _attempt_summary(decision, absent_clean)
                for attempt in decision.attempts:
                    is_winner = (
                        decision.kind != UNATTRIBUTED_KIND
                        and attempt.kind == decision.kind
                        and attempt.person_id == decision.person_id
                    )
                    if attempt.person_id is None:
                        continue
                    detail: dict[str, Any] = dict(attempt.detail)
                    if is_winner:
                        detail["attempts"] = summary
                    await evidence_repo.add(
                        TurnSpeakerEvidence(
                            turn_id=turn.id,
                            episode_id=episode.id,
                            person_id=attempt.person_id,
                            kind=attempt.kind,
                            score=attempt.score,
                            detail=detail,
                            fingerprint=fps_map.get(attempt.kind, decision.kind),
                            run_id=run_id,
                        )
                    )
                if decision.kind == UNATTRIBUTED_KIND:
                    best_kind = next(
                        (
                            attempt.kind
                            for attempt in decision.attempts
                            if attempt.person_id is not None
                        ),
                        None,
                    )
                    await evidence_repo.add(
                        TurnSpeakerEvidence(
                            turn_id=turn.id,
                            episode_id=episode.id,
                            person_id=None,
                            kind=UNATTRIBUTED_KIND,
                            score=None,
                            detail={
                                "outcome": "unattributed",
                                "best_attempt_kind": best_kind,
                                "attempts": summary,
                            },
                            fingerprint=fps_map.get(UNATTRIBUTED_KIND, "unattributed:v1"),
                            run_id=run_id,
                        )
                    )
                turn.resolved_person_id = decision.person_id
                turn.resolution_confidence = decision.confidence
                turn.resolution_kind = decision.kind
        return SpeakerResolutionOutcome(
            run_id=run_id,
            total_turns=len(turns),
            by_kind=dict(by_kind),
            unattributed=int(by_kind.get(UNATTRIBUTED_KIND, 0)),
        )

    async def assign_turn_speaker(
        self, episode_id: UUID, turn_id: UUID, person_id: UUID
    ) -> TurnSpeakerOverrideOutcome:
        """Write the operator's manual override for one turn, immediately."""

        episode = await self._episode(episode_id)
        turn = await self._uow.repo(SpeakerTurnRepository).get(turn_id)
        if turn is None or turn.episode_id != episode.id:
            raise NotFoundError("SpeakerTurn", turn_id)
        person = await self._uow.repo(PersonRepository).require(person_id)
        if person.show_id != episode.show_id:
            raise InvalidOperationError(
                "the person does not belong to this episode's show"
            )
        evidence_repo = self._uow.repo(TurnSpeakerEvidenceRepository)
        async with self._uow.transaction():
            await evidence_repo.delete_manual_for_turn(turn.id)
            row = await evidence_repo.add(
                TurnSpeakerEvidence(
                    turn_id=turn.id,
                    episode_id=episode.id,
                    person_id=person.id,
                    kind="manual",
                    score=MANUAL_CONFIDENCE,
                    detail={
                        "outcome": "accepted",
                        "basis": "operator override",
                        "previous_kind": turn.resolution_kind,
                        "previous_person_id": (
                            str(turn.resolved_person_id)
                            if turn.resolved_person_id is not None
                            else None
                        ),
                    },
                    fingerprint="manual:operator-override",
                    run_id=None,
                )
            )
            turn.resolved_person_id = person.id
            turn.resolution_confidence = MANUAL_CONFIDENCE
            turn.resolution_kind = "manual"
        return TurnSpeakerOverrideOutcome(
            turn_id=turn.id,
            person_id=person.id,
            person_name=person.name,
            kind="manual",
            score=MANUAL_CONFIDENCE,
            confidence=MANUAL_CONFIDENCE,
            resolved_at=row.resolved_at or datetime.now(UTC),
        )

    async def list_unattributed_turns(
        self, episode_id: UUID, *, limit: int = 100, offset: int = 0
    ) -> PageResult[dict[str, Any]]:
        """Resolved-but-unattributed turns with best-guess candidates."""

        episode = await self._episode(episode_id)
        turns = await self._uow.repo(SpeakerTurnRepository).list_for_episode(episode.id)
        pending = [
            turn
            for turn in turns
            if turn.resolution_kind == UNATTRIBUTED_KIND
            and turn.resolved_person_id is None
        ]
        page = pending[offset : offset + limit]
        evidence = await self._uow.repo(
            TurnSpeakerEvidenceRepository
        ).list_for_turns([turn.id for turn in page])
        people = await self._uow.repo(PersonRepository).search(
            show_id=episode.show_id, limit=500
        )
        names = {person.id: person.name for person in people}
        try:
            payload = await self._stored_transcript_payload(episode)
            segments = payload.get("segments") or []
        except (NotFoundError, InvalidOperationError):
            segments = []
        items: list[dict[str, Any]] = []
        for turn in page:
            start_s = float(cast(Any, turn.start_s))
            end_s = float(cast(Any, turn.end_s))
            best_by_person: dict[UUID, dict[str, Any]] = {}
            for row in evidence:
                if (
                    row.turn_id != turn.id
                    or row.kind not in ("voiceprint", "face_voice", "asd")
                    or row.person_id is None
                    or row.person_id not in names
                ):
                    continue
                current = best_by_person.get(row.person_id)
                score_value: float | None = (
                    float(row.score) if row.score is not None else None
                )
                candidate = {
                    "person_id": row.person_id,
                    "person_name": names[row.person_id],
                    "kind": row.kind,
                    "score": score_value,
                }
                if current is None or (
                    (score_value or 0.0) > float(cast(Any, current["score"]) or 0.0)
                ):
                    best_by_person[row.person_id] = candidate
            candidates = sorted(
                best_by_person.values(),
                key=lambda item: (
                    -(item["score"] or 0.0),
                    PRECEDENCE.index(item["kind"]),
                    item["person_name"],
                ),
            )
            snippet = " ".join(
                str(segment.get("text", ""))
                for segment in segments
                if isinstance(segment, dict)
                and _is_number(segment.get("start_s"))
                and _is_number(segment.get("end_s"))
                and min(float(segment["end_s"]), end_s)
                > max(float(segment["start_s"]), start_s)
            ).strip()[:200]
            items.append(
                {
                    "turn_id": turn.id,
                    "cluster": turn.cluster,
                    "start_s": start_s,
                    "end_s": end_s,
                    "snippet": snippet,
                    "candidates": candidates,
                }
            )
        return PageResult(items=items, total=len(pending))

    async def list_turns(
        self,
        episode_id: UUID,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> PageResult[dict[str, Any]]:
        """Turns with materialised person attribution and evidence summary."""

        episode = await self._episode(episode_id)
        turns = await self._uow.repo(SpeakerTurnRepository).list_for_episode(episode.id)
        page = turns[offset : offset + limit]
        names = await self._person_names(
            episode, {turn.resolved_person_id for turn in page if turn.resolved_person_id}
        )
        evidence = await self._uow.repo(
            TurnSpeakerEvidenceRepository
        ).list_for_turns([turn.id for turn in page])
        items = [
            {
                "id": turn.id,
                "episode_id": turn.episode_id,
                "cluster": turn.cluster,
                "start_s": float(cast(Any, turn.start_s)),
                "end_s": float(cast(Any, turn.end_s)),
                "origin": turn.origin,
                "confidence": float(cast(Any, turn.confidence)),
                "overlap": turn.overlap,
                "asd_score": (
                    float(cast(Any, turn.asd_score))
                    if turn.asd_score is not None
                    else None
                ),
                "face_track_id": turn.face_track_id,
                "person_id": turn.resolved_person_id,
                "person_name": (
                    names.get(turn.resolved_person_id)
                    if turn.resolved_person_id is not None
                    else None
                ),
                "resolution_confidence": turn.resolution_confidence,
                "resolution_kind": turn.resolution_kind,
                "evidence_summary": _evidence_summary(turn, evidence),
            }
            for turn in page
        ]
        return PageResult(items=items, total=len(turns))

    async def _person_names(
        self, episode: Episode, person_ids: set[UUID]
    ) -> dict[UUID, str]:
        if not person_ids:
            return {}
        people = await self._uow.repo(PersonRepository).search(
            show_id=episode.show_id, limit=500
        )
        return {person.id: person.name for person in people if person.id in person_ids}

    async def _resolved_turn_refs(
        self, episode: Episode, turns: Sequence[SpeakerTurn]
    ) -> list[ResolvedTurnRef]:
        names = await self._person_names(
            episode,
            {turn.resolved_person_id for turn in turns if turn.resolved_person_id},
        )
        return [
            ResolvedTurnRef(
                cluster=turn.cluster,
                start_s=float(cast(Any, turn.start_s)),
                end_s=float(cast(Any, turn.end_s)),
                person_id=turn.resolved_person_id,
                person_name=names.get(turn.resolved_person_id)
                if turn.resolved_person_id is not None
                else None,
                confidence=turn.resolution_confidence,
                kind=turn.resolution_kind,
            )
            for turn in turns
        ]

    async def get_transcript(self, episode_id: UUID) -> dict[str, Any]:
        """The stored transcript, person-enriched once resolution has run.

        Before the first resolution run the stored payload passes through
        unchanged (existing consumers keep the producer shape byte-for-
        byte in spirit). Afterwards each segment gains ``person_id``,
        ``person_name``, ``speaker_confidence`` and ``resolution_kind``
        from overlapping resolved turns (majority overlap duration with
        the inherited 50% coverage gate; ties lower the confidence --
        see app.services.speaker_evidence.segment_attribution), and
        ``speaker`` carries the person name, falling back to the stored
        or overlapping cluster label and finally "Unknown speaker" --
        never blank.
        """

        episode = await self._episode(episode_id)
        payload = await self._stored_transcript_payload(episode)
        turns = await self._uow.repo(SpeakerTurnRepository).list_for_episode(episode.id)
        if not any(turn.resolution_kind is not None for turn in turns):
            return payload
        refs = await self._resolved_turn_refs(episode, turns)
        segments = payload.get("segments") or []
        attributions = attribute_segments(
            [
                (float(segment.get("start_s", 0.0)), float(segment.get("end_s", 0.0)))
                if isinstance(segment, dict)
                else (0.0, 0.0)
                for segment in segments
            ],
            refs,
            [
                segment.get("speaker") if isinstance(segment, dict) else None
                for segment in segments
            ],
        )
        enriched: list[dict[str, Any]] = []
        for segment, attribution in zip(segments, attributions, strict=True):
            record = dict(segment) if isinstance(segment, dict) else {}
            record["speaker"] = attribution.speaker_label
            record["person_id"] = (
                str(attribution.person_id) if attribution.person_id else None
            )
            record["person_name"] = attribution.person_name
            record["speaker_confidence"] = attribution.confidence
            record["resolution_kind"] = attribution.kind
            enriched.append(record)
        return {**payload, "segments": enriched}

    async def _stored_transcript_payload(self, episode: Episode) -> dict[str, Any]:
        """The parsed stored transcript for one episode (passthrough load)."""

        sources = await self._sources(episode.id)
        prefix = await resolve_workspace_prefix(self._store, episode, sources)
        key, _captions = _current_transcript_keys(prefix, episode)
        try:
            text = await _get_store_text(self._store, key)
        except StorageNotFoundError as exc:
            raise NotFoundError("transcript", episode.id) from exc
        except UnicodeDecodeError as exc:
            raise InvalidOperationError(
                "the stored transcript is not valid JSON"
            ) from exc
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise InvalidOperationError(
                "the stored transcript is not valid JSON"
            ) from exc
        return _validate_transcript_payload(payload)

    async def get_captions(self, episode_id: UUID) -> bytes:
        """SRT captions carrying speaker names once resolution has run.

        Enriched generation: cues are rebuilt from the person-enriched
        transcript with a ``"<label>: "`` prefix per segment (person
        name, else cluster/unknown fallback -- never blank). Before any
        resolution run, or when no transcript exists to enrich from, the
        stored SRT bytes are served unchanged.
        """

        episode = await self._episode(episode_id)
        try:
            payload = await self.get_transcript(episode_id)
            segments = payload.get("segments") or []
            enriched = any(
                isinstance(segment, dict) and "speaker_confidence" in segment
                for segment in segments
            )
        except (NotFoundError, InvalidOperationError):
            enriched = False
            payload = {}
            segments = []
        if enriched:
            caption_segments = [
                _CaptionSegment(
                    start_s=float(segment.get("start_s", 0.0)),
                    end_s=float(segment.get("end_s", 0.0)),
                    text=f"{segment.get('speaker') or UNKNOWN_SPEAKER}: "
                    f"{segment.get('text', '')}",
                )
                for segment in segments
                if isinstance(segment, dict)
            ]
            duration = payload.get("duration_s")
            cues = build_cues(
                caption_segments,
                max_chars=int(settings.asr_max_chars_per_cue),
                cps=float(settings.asr_cps),
                duration_s=float(cast(Any, duration)) if _is_number(duration) else None,
            )
            return format_srt(cues).encode("utf-8")
        sources = await self._sources(episode.id)
        prefix = await resolve_workspace_prefix(self._store, episode, sources)
        _transcript, key = _current_transcript_keys(prefix, episode)
        try:
            return await _get_store_bytes(self._store, key)
        except StorageNotFoundError as exc:
            raise NotFoundError("captions", episode_id) from exc
    async def thumbnail_handle(self, track_id: UUID) -> ThumbnailHandle:
        """Resolve a thumbnail from the bucket; missing is the same 404."""

        track = await self._uow.repo(FaceTrackRepository).require(track_id)
        episode = await self._episode(track.episode_id)
        sources = await self._sources(track.episode_id)
        prefix = await resolve_workspace_prefix(self._store, episode, sources)
        key = analysis_key(prefix, f"thumbs/{track.id}.jpg")
        head = await self._store.head(key)
        if head is None:
            raise NotFoundError("thumbnail", track_id)
        return ThumbnailHandle(
            path=None,
            key=key,
            size_bytes=head.size_bytes,
            store=self._store,
            last_modified=head.last_modified,
        )

    # ------------------------------------------------------------------ helpers

    async def _episode(self, episode_id: UUID) -> Episode:
        return await self._uow.repository(Episode).require(episode_id)

    async def _sources(self, episode_id: UUID) -> list[Source]:
        return list(
            await self._uow.repo(SourceRepository).list_for_episode(episode_id)
        )

    async def _workspace_ref(
        self, episode: Episode, sources: Sequence[Source]
    ) -> tuple[Path, str]:
        """The (scratch path, bucket prefix) for an episode workspace.

        The returned path is only local scratch (ffmpeg temps, build
        staging, the materialized FLAC working copy); the prefix is the
        authoritative workspace location. Callers resolve this *before*
        ending their read transaction, while the episode and sources load.
        """

        prefix = await resolve_workspace_prefix(self._store, episode, sources)
        return scratch_workspace_path(self._datasets_dir, prefix), prefix

    async def _write_analysis(
        self,
        name: str,
        payload: Any,
        *,
        root: Path,
        workspace_prefix: str | None,
    ) -> None:
        """PUT one ``analysis/<name>`` JSON artifact to the bucket.

        A single PUT of the bytes to the final key (concurrent writers
        produce identical bytes for the same inputs, and a completed PUT is
        the atomic-visibility primitive).
        """

        if workspace_prefix is None:
            raise InvalidOperationError("the episode has no workspace prefix")
        body = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode(
            "utf-8"
        )
        await self._store.put_stream(
            analysis_key(workspace_prefix, name), io.BytesIO(body), size_hint=len(body)
        )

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
            sidecar = await self._flac_sidecar_if_bucket_valid(
                workspace_prefix, source.id
            )
            if sidecar is not None:
                if await self._local_flac_matches(local, sidecar["sha256"]):
                    continue
                downloads.append((source, sidecar["sha256"]))
                continue
            extract_refs.append((source, local))
        for source_ref, expected_sha256 in downloads:
            local = audio_cache_file(root, source_ref.id)
            if await self._download_flac(
                workspace_prefix, source_ref.id, local, expected_sha256
            ):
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
                await anyio.to_thread.run_sync(
                    partial(extract_audio_streams, path, destinations)
                )
                for local in destinations.values():
                    await self._put_flac(
                        workspace_prefix, pending_source[local], local
                    )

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

        path = (
            master_path
            if master_path is not None
            else await self._master_for_extraction(source)
        )
        if source.stream_index is None:
            return path, None
        if not settings.audio_cache:
            return path, source.stream_index
        if workspace_prefix is None:
            raise InvalidOperationError("the episode has no workspace prefix")
        local = await self._materialize_flac(
            workspace_prefix, source, root, master_path=path
        )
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
            if await self._download_flac(
                workspace_prefix, source.id, local, sidecar["sha256"]
            ):
                return local
            # Same-size corrupt bucket object: fall through to re-extract.
        media_path = (
            master_path
            if master_path is not None
            else await self._master_for_extraction(source)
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
                await anyio.to_thread.run_sync(
                    partial(Path.unlink, local, missing_ok=True)
                )
            return False
        return True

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
    def _diarization_source(sources: Sequence[_SourceRef]) -> _SourceRef:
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
    def _source_for_cluster(
        sources: Sequence[_SourceRef], cluster: str
    ) -> _SourceRef | None:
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

    def _make_asd_scorer(
        self,
        providers: dict[
            UUID,
            Callable[[Sequence[FaceTrackData]], Iterable[ClusterChunk]],
        ],
    ) -> ActiveSpeakerDetector:
        # detect_asd streams chunk crops through frame_scores(crops=...)
        # from the per-angle chunk providers, so the scorer is built
        # without a constructor crop provider. The providers argument is
        # retained for the established call shape (tests patch this
        # method with a fake scorer).
        _ = providers
        kind = ASD_BACKENDS.get(settings.asd_backend)
        scorer = kind(
            settings.asd_model_path,
            device=settings.asd_device,
        )
        return cast(ActiveSpeakerDetector, scorer)


def _vad_fingerprint() -> dict[str, Any]:
    """Everything settings-side that can change speech_intervals output."""

    model_path = settings.vad_model_path
    model_sha256: str | None = None
    if model_path is not None:
        try:
            if model_path.is_file() and model_path.stat().st_size <= 64 * 1024 * 1024:
                model_sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()
        except OSError:
            model_sha256 = None
    return {
        "version": MIC_TRUTH_CACHE_VERSION,
        "backend": settings.vad_backend,
        "model_path": str(model_path) if model_path is not None else None,
        "model_sha256": model_sha256,
        "fixed_db": settings.vad_energy_fixed_db,
        "margin_db": settings.vad_energy_margin_db,
    }


def _mic_truth_fingerprint(identity: str, vad_fingerprint: dict[str, Any]) -> str:
    """Cache key for one mic source: content identity plus VAD config."""

    payload = json.dumps(
        {"identity": identity, "vad": vad_fingerprint}, sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _audit_reason(expected_s: float, detected_s: float) -> tuple[bool, str]:
    """(detected, reason) for one audit row's expected/detected speech."""
    if detected_s >= AUDIT_MIN_DETECTED_SPEECH_S:
        return True, "ok"
    if detected_s > 0.0:
        return False, "low_activity"
    if expected_s >= AUDIT_MIN_DETECTED_SPEECH_S:
        return False, "lost"
    return False, "no_speech"


def _union_speech_s(intervals: Sequence[tuple[float, float]]) -> float:
    """Total length of the union of [start, end] intervals."""

    total = 0.0
    cursor_end: float | None = None
    for start_s, end_s in sorted(intervals):
        if end_s <= start_s:
            continue
        if cursor_end is None or start_s > cursor_end:
            total += end_s - start_s
            cursor_end = end_s
        elif end_s > cursor_end:
            total += end_s - cursor_end
            cursor_end = end_s
    return total


def _mark_overlaps(turns: Sequence[SpeakerTurnData]) -> list[SpeakerTurnData]:
    """Flag turns that share more than ``OVERLAP_MIN_S`` with another cluster.

    Every pair from different clusters is compared; both sides are flagged and
    kept, so bleed is visible without deleting a speaker's airtime.
    """

    flags = [False] * len(turns)
    for left in range(len(turns)):
        for right in range(left + 1, len(turns)):
            first, second = turns[left], turns[right]
            if first.cluster == second.cluster:
                continue
            shared = min(first.end_s, second.end_s) - max(
                first.start_s, second.start_s
            )
            if shared > OVERLAP_MIN_S:
                flags[left] = True
                flags[right] = True
    return [
        replace(turn, overlap=True) if flag else turn
        for turn, flag in zip(turns, flags, strict=True)
    ]


@dataclass(frozen=True, slots=True)
class _VoiceWindow:
    """One cut of a cluster's speech, before embedding.

    ``overlap`` is True when the source turn was flagged overlapped or the
    window itself shares more than ``OVERLAP_MIN_S`` with another cluster's
    turn (cross-mic bleed made visible at window granularity).
    """

    start_s: float
    end_s: float
    overlap: bool = False
    pause_bounded_end: bool = False

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


def _voice_window_quality(window: _VoiceWindow, window_s: float) -> float:
    """Per-window quality factor in [0, 1]; also its pooling weight.

    ``min(1, duration / window_s) * (VOICE_OVERLAP_WEIGHT if overlap else 1)``:
    a full-length clean window scores 1.0, a half-length one 0.5, and any
    overlapped window is scaled by ``VOICE_OVERLAP_WEIGHT``.
    """

    if window_s <= 0:
        raise ValueError("voice window length must be positive")
    factor = min(1.0, max(0.0, window.duration_s) / window_s)
    if window.overlap:
        factor *= VOICE_OVERLAP_WEIGHT
    return min(1.0, max(0.0, factor))


def _voice_evidence_factor(surviving_speech_s: float, window_s: float) -> float:
    """Evidence-amount factor for a pooled voiceprint quality, in [0, 1].

    ``min(1, surviving_speech_s / (4 * window_s))``: the amount of speech
    that survived pooling, saturating at four full windows (16 s at the
    default 4 s window). A single full window contributes 0.25 and a
    single 1 s window 1/16, so a thin cluster's stored quality stays well
    below a full cluster's even when every window is individually clean.
    """

    if window_s <= 0:
        raise ValueError("voice window length must be positive")
    return min(1.0, max(0.0, float(surviving_speech_s)) / (4.0 * window_s))


@dataclass(frozen=True, slots=True)
class _JoinedSegment:
    """Same-cluster turns joined across short pauses, for window cutting.

    turns are the constituent VAD turns in time order; their start/end
    points are the pause boundaries window cuts snap to.
    """

    start_s: float
    end_s: float
    turns: tuple[SpeakerTurnData, ...]


@dataclass(frozen=True, slots=True)
class _VoiceWindowBatch:
    """Cut windows plus provenance counters for voiceprints.json."""

    windows: list[_VoiceWindow]
    stats: dict[str, int]


def _join_same_cluster_turns(
    turns: Sequence[SpeakerTurnData], join_gap_s: float
) -> list[_JoinedSegment]:
    """Join same-cluster turns whose gap is at most join_gap_s seconds.

    Overlapping same-cluster turns (negative gap) join too. Materialised
    speaker_turn rows are untouched: joining is a voice-window-layer
    decision, so short backchannel turns survive as events.
    """

    if join_gap_s < 0:
        raise ValueError("voice join gap must be non-negative")
    segments: list[_JoinedSegment] = []
    for turn in sorted(turns, key=lambda item: (item.start_s, item.end_s)):
        if turn.end_s <= turn.start_s:
            continue
        if segments and turn.start_s - segments[-1].end_s <= join_gap_s:
            previous = segments[-1]
            segments[-1] = _JoinedSegment(
                start_s=previous.start_s,
                end_s=max(previous.end_s, float(turn.end_s)),
                turns=previous.turns + (turn,),
            )
        else:
            segments.append(
                _JoinedSegment(
                    start_s=float(turn.start_s),
                    end_s=float(turn.end_s),
                    turns=(turn,),
                )
            )
    return segments


def _segment_window_spans(
    segment: _JoinedSegment, *, window_s: float, min_window_s: float
) -> list[tuple[float, float, bool]]:
    """Cut one joined segment into (start, end, pause_bounded_end) spans.

    Windows target window_s from the previous cut. A cut snaps to the
    nearest constituent turn boundary (a VAD pause) within
    VOICE_WINDOW_SNAP_S of the target when one exists, so windows end at
    pauses instead of mid-word. A remaining tail of at most
    window_s + min_window_s becomes one final pause-bounded window, and
    a shorter tail after a snapped or hard cut is absorbed into the
    current window rather than dropped.
    """

    start_s, end_s = segment.start_s, segment.end_s
    boundaries = sorted(
        {
            point
            for turn in segment.turns
            for point in (float(turn.start_s), float(turn.end_s))
            if start_s < point < end_s
        }
    )
    spans: list[tuple[float, float, bool]] = []
    cursor = start_s
    while cursor < end_s:
        remaining = end_s - cursor
        if remaining <= window_s + min_window_s:
            spans.append((cursor, end_s, True))
            break
        target = cursor + window_s
        snapped = min(
            (
                point
                for point in boundaries
                if point > cursor + min_window_s
                and abs(point - target) <= VOICE_WINDOW_SNAP_S
            ),
            key=lambda point: (abs(point - target), point),
            default=None,
        )
        window_end = snapped if snapped is not None else target
        pause_bounded = snapped is not None
        if 0.0 < end_s - window_end < min_window_s - 1e-9:
            window_end = end_s
            pause_bounded = True
        spans.append((cursor, window_end, pause_bounded))
        cursor = window_end
    return spans


def _voice_windows_detailed(
    turns: Sequence[SpeakerTurnData],
    *,
    window_s: float,
    min_window_s: float,
    max_windows: int,
    other_turns: Sequence[SpeakerTurnData] = (),
    join_gap_s: float = 0.3,
) -> _VoiceWindowBatch:
    """Join, cut, flag, filter and spread-select voice windows for one cluster.

    Pipeline, in order:

    1. Join same-cluster turns across gaps of at most join_gap_s into
       segments (breath pauses inside one utterance).
    2. Cut windows inside each segment (see _segment_window_spans);
       segments shorter than min_window_s are dropped whole.
    3. Flag a window overlapped when a constituent turn is flagged or it
       shares more than OVERLAP_MIN_S with a turn in other_turns.
       Overlapped windows are kept; pooling weights them down via
       VOICE_OVERLAP_WEIGHT.
    4. Spread-select at most max_windows over the speech timeline:
       each window's coordinate is its start on the concatenated speech
       axis (segment gaps excluded), targets sit at the quantiles
       k / (max_windows - 1), nearest window wins (ties go to the
       earlier window; duplicates collapse, so the result holds up to
       max_windows windows, in time order).

    stats keys: segments, joined_turns (turns absorbed into a segment
    beyond its first), dropped_segments, candidates (pre-spread),
    truncated (candidates shorter than window_s whose end is not a
    pause boundary), pause_bounded_ends, selected.
    """

    if window_s <= 0:
        raise ValueError("voice window length must be positive")
    if max_windows < 1:
        raise ValueError("voice window cap must be at least 1")
    segments = _join_same_cluster_turns(turns, join_gap_s)
    candidates: list[_VoiceWindow] = []
    dropped_segments = 0
    for segment in segments:
        if segment.end_s - segment.start_s < min_window_s - 1e-9:
            dropped_segments += 1
            continue
        for start_s, end_s, pause_bounded in _segment_window_spans(
            segment, window_s=window_s, min_window_s=min_window_s
        ):
            overlap = any(
                turn.overlap and turn.start_s < end_s and turn.end_s > start_s
                for turn in segment.turns
            ) or any(
                other.cluster != segment.turns[0].cluster
                and min(end_s, other.end_s) - max(start_s, other.start_s)
                > OVERLAP_MIN_S
                for other in other_turns
            )
            candidates.append(
                _VoiceWindow(
                    start_s=start_s,
                    end_s=end_s,
                    overlap=overlap,
                    pause_bounded_end=pause_bounded,
                )
            )
    stats: dict[str, int] = {
        "segments": len(segments),
        "joined_turns": sum(len(segment.turns) - 1 for segment in segments),
        "dropped_segments": dropped_segments,
        "candidates": len(candidates),
        "truncated": sum(
            1
            for window in candidates
            if window.duration_s < window_s - 1e-9 and not window.pause_bounded_end
        ),
        "pause_bounded_ends": sum(
            1 for window in candidates if window.pause_bounded_end
        ),
        "selected": 0,
    }
    if len(candidates) <= max_windows:
        stats["selected"] = len(candidates)
        return _VoiceWindowBatch(windows=candidates, stats=stats)
    # Speech-timeline coordinates: cumulative duration of preceding windows.
    coordinates: list[float] = []
    cursor_s = 0.0
    for window in candidates:
        coordinates.append(cursor_s)
        cursor_s += max(0.0, window.duration_s)
    total_s = cursor_s
    selected: list[int] = []
    for step in range(max_windows):
        fraction = step / (max_windows - 1) if max_windows > 1 else 0.5
        target = fraction * total_s
        nearest = min(
            range(len(candidates)),
            key=lambda index: (abs(coordinates[index] - target), index),
        )
        if nearest not in selected:
            selected.append(nearest)
    windows = [candidates[index] for index in sorted(selected)]
    stats["selected"] = len(windows)
    return _VoiceWindowBatch(windows=windows, stats=stats)


def _voice_windows(
    turns: Sequence[SpeakerTurnData],
    *,
    window_s: float,
    min_window_s: float,
    max_windows: int,
    other_turns: Sequence[SpeakerTurnData] = (),
    join_gap_s: float = 0.3,
) -> list[_VoiceWindow]:
    """Cut voice windows for one cluster; see _voice_windows_detailed."""

    return _voice_windows_detailed(
        turns,
        window_s=window_s,
        min_window_s=min_window_s,
        max_windows=max_windows,
        other_turns=other_turns,
        join_gap_s=join_gap_s,
    ).windows
def _window_dbfs(
    samples: np.ndarray, start_s: float, end_s: float, *, sample_rate: int
) -> float:
    """RMS level of one window in dBFS (silence floors at 1e-12 RMS)."""

    wave = np.asarray(samples).reshape(-1)
    start = max(0, int(round(start_s * sample_rate)))
    end = min(wave.size, int(round(end_s * sample_rate)))
    if end <= start:
        return 20.0 * math.log10(1e-12)
    segment = wave[start:end].astype(np.float64, copy=False)
    rms = float(np.sqrt(np.mean(np.square(segment))))
    return 20.0 * math.log10(max(rms, 1e-12))


def _apply_crosstalk_gate(
    windows: Sequence[_VoiceWindow],
    own_samples: np.ndarray,
    other_samples: Sequence[np.ndarray],
    gate_db: float,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> list[_VoiceWindow]:
    """Keep only windows where the own mic dominates every other mic.

    A window survives when ``own_dbfs >= max_other_dbfs + gate_db``, with
    all levels measured at the window's own timestamps. ``gate_db`` follows
    the sign convention documented on
    ``Settings.voice_crosstalk_gate_db``: positive requires the own mic to
    be louder than the loudest competing mic by at least that many dB.
    With no competing samples the gate cannot judge, so every window
    passes (the caller only invokes this with at least one other mic).
    """

    others = [np.asarray(samples) for samples in other_samples]
    if not others:
        return list(windows)
    kept: list[_VoiceWindow] = []
    for window in windows:
        own_dbfs = _window_dbfs(
            own_samples, window.start_s, window.end_s, sample_rate=sample_rate
        )
        max_other_dbfs = max(
            _window_dbfs(other, window.start_s, window.end_s, sample_rate=sample_rate)
            for other in others
        )
        if own_dbfs >= max_other_dbfs + gate_db:
            kept.append(window)
    return kept


@dataclass(frozen=True, slots=True)
class _PooledVoice:
    """Result of pooling per-window vectors into one centroid.

    ``unit_vectors`` aligns with the input windows; ``kept_indices`` are
    the windows that survived trimming and contributed to ``vector``.
    ``quality`` combines the weighted mean of the kept windows' quality
    factors (weights are those same factors) with an evidence-amount
    factor over the surviving speech (see :func:`_voice_evidence_factor`),
    clamped to [0, 1]. Pooling weights and centroid math are unchanged;
    only this stored value carries the evidence amount.
    """

    vector: np.ndarray
    quality: float
    kept_indices: tuple[int, ...]
    unit_vectors: tuple[np.ndarray, ...]


def _pool_voice_windows(
    vectors: Sequence[np.ndarray],
    windows: Sequence[_VoiceWindow],
    *,
    window_s: float,
) -> _PooledVoice:
    """Robust trimmed quality-weighted mean of per-window unit vectors.

    Each vector is unit-normalised first (weights are the per-window
    quality factors from :func:`_voice_window_quality`). With at least
    four windows, the ``floor(n / 4)`` windows whose cosine to the
    (re-normalised) component-wise median vector is lowest are trimmed
    (ties drop the earlier window first); a degenerate median (zero norm)
    skips trimming rather than discarding the pool. The surviving weighted
    mean is re-normalised to unit length. ``quality`` is
    ``(Σq² / Σq) * evidence`` clamped to [0, 1], where ``q`` are the
    surviving per-window quality factors and ``evidence`` is
    :func:`_voice_evidence_factor` over the surviving speech duration:
    the weighted-mean factor alone saturates at 1.0 for clean full-length
    windows regardless of how little speech a cluster has, so the stored
    quality must also retain how much evidence backs the centroid (the
    consumption QMF-lite in ``IdentityService`` expects).
    """

    if len(vectors) != len(windows) or not vectors:
        raise ValueError("vectors and windows must be non-empty and aligned")
    units = tuple(_unit_array(vector) for vector in vectors)
    weights = [_voice_window_quality(window, window_s) for window in windows]
    kept = list(range(len(units)))
    if len(units) >= 4:
        median = np.asarray(np.median(np.stack(units), axis=0), dtype=np.float64)
        median_norm = float(np.linalg.norm(median))
        if median_norm > 0.0 and math.isfinite(median_norm):
            median_unit = median / median_norm
            cosines = [float(unit @ median_unit) for unit in units]
            drop_count = len(units) // 4
            lowest = sorted(range(len(units)), key=lambda i: (cosines[i], i))[
                :drop_count
            ]
            kept = [index for index in kept if index not in set(lowest)]
    total_weight = sum(weights[index] for index in kept)
    if total_weight <= 0.0:
        # Every kept window scored 0 (e.g. zero-duration at a 0 minimum);
        # fall back to a plain mean so the centroid stays defined.
        mean = np.asarray(
            np.mean([units[index] for index in kept], axis=0), dtype=np.float32
        )
        weighted_quality = 0.0
    else:
        mean = np.asarray(
            sum(weights[index] * units[index] for index in kept) / total_weight,
            dtype=np.float32,
        )
        weighted_quality = (
            sum(weights[index] * weights[index] for index in kept) / total_weight
        )
    # Evidence amount: how much speech survived, saturating at four full
    # windows. The centroid/weights above are untouched by this factor.
    surviving_speech_s = sum(
        max(0.0, windows[index].duration_s) for index in kept
    )
    quality = weighted_quality * _voice_evidence_factor(
        surviving_speech_s, window_s
    )
    mean = (mean / _norm(mean)).astype(np.float32)
    return _PooledVoice(
        vector=mean,
        quality=min(1.0, max(0.0, float(quality))),
        kept_indices=tuple(kept),
        unit_vectors=units,
    )


def _unit_array(vector: Sequence[float] | np.ndarray) -> np.ndarray:
    """One vector as a float32 unit array (zero vectors raise via ``_norm``)."""

    array = np.asarray(vector, dtype=np.float32).reshape(-1)
    return (array / _norm(array)).astype(np.float32)


AsdAggregation = Literal["max", "mean", "top_quartile", "median"]
_ASD_AGGREGATIONS: tuple[AsdAggregation, ...] = (
    "max",
    "mean",
    "top_quartile",
    "median",
)


def _aggregate_asd_scores(
    frame_scores: Sequence[float], mode: AsdAggregation
) -> float:
    """Reduce one track's frame scores to a single score.

    ``max`` is the historical fusion; ``mean`` and ``median`` are the plain
    statistics (an even count medians to the mean of the middle two);
    ``top_quartile`` means the top ``ceil(n / 4)`` scores (at least one),
    averaged. Values are aggregated as given -- turn fusion clamps to
    ``[0, 1]`` first. An empty sequence or an unknown mode raises
    ``ValueError``.
    """

    values = list(frame_scores)
    if not values:
        raise ValueError("cannot aggregate an empty ASD score sequence")
    if mode == "max":
        return float(max(values))
    if mode == "mean":
        return float(statistics.fmean(values))
    if mode == "median":
        return float(statistics.median(values))
    if mode == "top_quartile":
        count = max(1, math.ceil(len(values) / 4))
        return float(statistics.fmean(sorted(values, reverse=True)[:count]))
    raise ValueError(f"unknown ASD aggregation mode: {mode!r}")


def _smooth_asd_scores(scores: Sequence[float], window: int) -> list[float]:
    """Median-smooth ``scores`` over a centred ``window`` of frames.

    Window 1 is off (a copy is returned); a zero or negative window raises
    ``ValueError``. The window is centred on each frame -- for an even
    window it reaches one frame further left than right -- and shrinks at
    the edges instead of padding, so an edge frame medians fewer values.
    """

    if window < 1:
        raise ValueError("ASD smoothing window must be at least 1")
    values = [float(score) for score in scores]
    if window == 1 or len(values) <= 1:
        return values
    half = window // 2
    smoothed: list[float] = []
    for index in range(len(values)):
        start = max(0, index - half)
        end = min(len(values), index - half + window)
        smoothed.append(float(statistics.median(values[start:end])))
    return smoothed


def _compete_asd_scores(
    frames_by_track: dict[UUID, list[float]],
    tracks: Sequence[_TrackRef],
    *,
    origins: dict[UUID, float] | None = None,
) -> dict[UUID, list[float]]:
    """Divide contested timestamps by their max score, per source angle.

    Frame ``i`` of a track sits at ``start_s + i / ASD_FPS``; frames from
    different tracks of the same source sharing a timestamp (to microsecond
    rounding, matching the frame-timestamp matching used elsewhere)
    compete: each score is divided by the largest score at that timestamp,
    so the leader becomes 1.0 and the rest shrink towards it. Tracks on
    other sources never compete with these, a timestamp with a single
    active track is left unchanged (dividing a lone score by itself would
    erase its magnitude), and a contested timestamp whose max is not
    positive is left unchanged. The input is not mutated.
    """

    result = {track_id: list(scores) for track_id, scores in frames_by_track.items()}
    by_track: dict[UUID, _TrackRef] = {}
    for track in tracks:
        by_track.setdefault(track.id, track)
    groups: dict[tuple[UUID, float], list[tuple[UUID, int]]] = defaultdict(list)
    for track_id, track in by_track.items():
        origin = (
            track.start_s if origins is None else origins.get(track_id, track.start_s)
        )
        for index in range(len(result.get(track_id, []))):
            timestamp_s = origin + index / ASD_FPS
            groups[(track.source_id, round(timestamp_s, 6))].append((track_id, index))
    for entries in groups.values():
        if len({track_id for track_id, _index in entries}) < 2:
            continue
        peak = max(result[track_id][index] for track_id, index in entries)
        if not math.isfinite(peak) or peak <= 0:
            continue
        for track_id, index in entries:
            result[track_id][index] = result[track_id][index] / peak
    return result


def _prepare_asd_frames(
    frames: dict[UUID, list[float]],
    tracks: Sequence[_TrackRef],
    *,
    smoothing_frames: int = 1,
    competition: bool = False,
    origins: dict[UUID, float] | None = None,
) -> dict[UUID, list[float]]:
    """Apply the configured smoothing then competition to fusion frames.

    Only the given tracks' scores are transformed (turn fusion ignores any
    other entries); window 1 and no competition return plain copies, which
    is the behaviour-preserving default.
    """

    prepared: dict[UUID, list[float]] = {}
    seen: set[UUID] = set()
    for track in tracks:
        if track.id in seen:
            continue
        seen.add(track.id)
        scores = frames.get(track.id)
        if scores is not None:
            prepared[track.id] = _smooth_asd_scores(scores, smoothing_frames)
    for track_id, scores in frames.items():
        prepared.setdefault(track_id, list(scores))
    if competition:
        prepared = _compete_asd_scores(prepared, tracks, origins=origins)
    return prepared


def _turn_asd_score(
    turn: SpeakerTurn,
    program_id: UUID | None,
    tracks: Sequence[_TrackRef],
    frames: dict[UUID, list[float]],
    *,
    aggregation: AsdAggregation = "max",
    origins: dict[UUID, float] | None = None,
) -> tuple[float | None, UUID | None]:
    """Aggregated in-turn score over the program angle's overlapping tracks.

    Frame i of a track sits at its origin (the stored start_s when
    given, else track.start_s) plus i / ASD_FPS. A track
    contributes only when its interval positively overlaps the turn
    (``max(starts) < min(ends)``), and a frame only when its timestamp is
    inside ``[turn.start_s, turn.end_s]`` up to ``ASD_TIME_EPSILON``. Each
    contributing track's in-turn frames are clamped to ``[0, 1]`` and
    reduced with :func:`_aggregate_asd_scores`; with no candidate both
    results are ``None``. The default ``max`` aggregation reproduces the
    historical maximum-in-turn-frame fusion exactly.

    Ties are deterministic: the highest aggregated score wins, then the
    earliest representative timestamp (for ``max``, the earliest frame
    attaining the track's score; for the other modes, the track's earliest
    contributing frame), then the lexicographically smallest
    ``str(track.id)``.
    """

    if aggregation not in _ASD_AGGREGATIONS:
        raise ValueError(f"unknown ASD aggregation mode: {aggregation!r}")
    if program_id is None:
        return None, None
    turn_start = float(cast(Any, turn.start_s))
    turn_end = float(cast(Any, turn.end_s))
    best: tuple[float, float, str] | None = None
    best_track_id: UUID | None = None
    for track in tracks:
        if track.source_id != program_id:
            continue
        if max(turn_start, track.start_s) >= min(turn_end, track.end_s):
            continue
        frame_scores = frames.get(track.id)
        if not frame_scores:
            continue
        origin = (
            track.start_s if origins is None else origins.get(track.id, track.start_s)
        )
        in_turn: list[tuple[float, float]] = []
        for index, score in enumerate(frame_scores):
            timestamp_s = origin + index / ASD_FPS
            if not (
                turn_start - ASD_TIME_EPSILON
                <= timestamp_s
                <= turn_end + ASD_TIME_EPSILON
            ):
                continue
            in_turn.append((timestamp_s, min(1.0, max(0.0, float(score)))))
        if not in_turn:
            continue
        value = _aggregate_asd_scores([score for _ts, score in in_turn], aggregation)
        if aggregation == "max":
            representative_ts = min(ts for ts, score in in_turn if score == value)
        else:
            representative_ts = in_turn[0][0]
        candidate = (value, representative_ts, str(track.id))
        if _asd_frame_better(candidate, best):
            best = candidate
            best_track_id = track.id
    if best is None:
        return None, None
    return best[0], best_track_id


def _asd_frame_better(
    candidate: tuple[float, float, str], best: tuple[float, float, str] | None
) -> bool:
    """Rank candidates by highest score, then earliest timestamp, then smallest id."""

    if best is None:
        return True
    score, timestamp_s, track_id = candidate
    best_score, best_timestamp_s, best_track_id = best
    if score != best_score:
        return score > best_score
    if timestamp_s != best_timestamp_s:
        return timestamp_s < best_timestamp_s
    return track_id < best_track_id


# Bump when scoring logic changes (chunking, crops, MFCC, scorer
# wiring): cached partial entries from older score logic must not
# be resumed under a new scorer.
ASD_SCORER_CODE_VERSION = "asd-code-v2"


# Per-scope ASD partial files. The all scope keeps the historical
# filename so an interrupted legacy run resumes across this split;
# the scoped passes write their own files so a mid-program kill never
# invalidates (or is invalidated by) a mid-others kill.
_ASD_PARTIAL_FILENAMES: dict[str, str] = {
    "program": "asd.program.partial.json",
    "others": "asd.others.partial.json",
    "all": "asd.partial.json",
}


def _resolve_program_angle(angles: Sequence[_SourceRef]) -> _SourceRef:
    """The program angle: role ``"program"`` if present, else ``angles[0]``."""

    return next(
        (source for source in angles if source.role == "program"), angles[0]
    )


def _asd_payload(
    source_id: str,
    fingerprint: str,
    frame_entries: list[dict[str, Any]],
    entries: list[dict[str, Any]],
) -> dict[str, Any]:
    """The ``asd.json`` payload shape backfill and stats already read."""

    if frame_entries:
        return {
            "source_id": source_id,
            "fps": 25,
            "fingerprint": fingerprint,
            "tracks": frame_entries,
            "scores": entries,
        }
    return {"source_id": source_id, "scores": [], "tracks": []}


def _asd_resume_fingerprint(
    tracks: Sequence[_TrackRef],
    *,
    duration_s: float | None = None,
    scope: str = "all",
) -> str:
    """Resume key for incremental ASD scoring (see detect_asd).

    Covers score-affecting inputs only: scorer code version, model
    artifact bytes (size+mtime when unreadable, so a replaced weights
    file at the same path invalidates), backend name, configured
    device, tracked-crops switch plus the face-sampling inputs when
    tracked crops are on, and the full track set (ids, intervals,
    boxes, detections). Fusion-only settings (smoothing,
    competition, aggregation) are excluded on purpose: they
    re-apply at fuse time and must not invalidate stored scores. The
    scope label and the track subset passed in partition the resume
    space by ASD scope: a program-track change reshapes only the
    program (and all) fingerprints, never the others one.
    """

    digest = hashlib.sha256()
    digest.update(ASD_SCORER_CODE_VERSION.encode("utf-8"))
    digest.update(b"scope:" + scope.encode("utf-8"))
    model_path = Path(settings.asd_model_path)
    try:
        digest.update(model_path.read_bytes())
    except OSError:
        try:
            stat = model_path.stat()
            identity = f"{model_path}:{stat.st_size}:{stat.st_mtime_ns}"
        except OSError:
            identity = str(model_path)
        digest.update(identity.encode("utf-8"))
    digest.update(settings.asd_backend.encode("utf-8"))
    digest.update(
        b"device:" + str(settings.asd_device).encode("utf-8")
    )
    digest.update(
        b"tracked:" + str(bool(settings.asd_tracked_crops)).encode("utf-8")
    )
    if settings.asd_tracked_crops:
        # _face_sampling inputs steer the crop gap cap; changing them
        # changes tracked crops, hence scores.
        for value in (
            settings.face_sample_every_s,
            settings.face_max_frames,
            settings.face_max_coverage_frames,
            duration_s or 0.0,
        ):
            digest.update(repr(float(value)).encode("utf-8"))
    for track in sorted(tracks, key=lambda item: str(item.id)):
        digest.update(str(track.id).encode("utf-8"))
        digest.update(str(track.source_id).encode("utf-8"))
        for value in (
            track.start_s,
            track.end_s,
            track.cx,
            track.cy,
            track.w,
            track.h,
        ):
            digest.update(repr(float(value)).encode("utf-8"))
        if track.detections:
            digest.update(
                json.dumps(track.detections, sort_keys=True, default=str).encode(
                    "utf-8"
                )
            )
        else:
            digest.update(b"none")
    return digest.hexdigest()


def _program_frame_scores(
    payload: Any,
    *,
    program_id: UUID,
    tracks: Sequence[_TrackRef],
) -> tuple[dict[UUID, list[float]], dict[UUID, float]]:
    """Validate ``analysis/asd.json`` and keep the program angle's frame arrays.

    The file is written by :meth:`TrackService.detect_asd`; its ``tracks``
    entries carry source_id, track_id, start_s/end_s/fps
    and frame_scores. Only timestamped program-angle entries are kept,
    keyed by track id, with their start_s origins; legacy entries
    without start_s are unknown-time and excluded. Anything malformed
    raises before any turn is touched, so a stale file can never half-link.
    """

    if not isinstance(payload, dict):
        raise InvalidOperationError(
            "analysis/asd.json must contain a JSON object; run detect_asd first"
        )
    error = payload.get("error")
    if error is not None:
        if isinstance(error, dict):
            error_type = str(error.get("type") or "Error")
            message = str(error.get("message") or "")
        else:
            error_type, message = "Error", str(error)
        raise InvalidOperationError(
            f"analysis/asd.json records a failed ASD run ({error_type}: "
            f"{message}); re-run detect_asd first"
        )
    entries = payload.get("tracks")
    if not isinstance(entries, list):
        raise InvalidOperationError(
            "analysis/asd.json has no tracks list; run detect_asd first"
        )
    known = {track.id for track in tracks}
    frames: dict[UUID, list[float]] = {}
    origins: dict[UUID, float] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise InvalidOperationError(
                "analysis/asd.json has a malformed track entry; run detect_asd first"
            )
        try:
            source_id = UUID(str(entry["source_id"]))
            track_id = UUID(str(entry["track_id"]))
        except (KeyError, ValueError, TypeError) as exc:
            raise InvalidOperationError(
                "analysis/asd.json has a track entry without valid ids; "
                "run detect_asd first"
            ) from exc
        raw_scores = entry.get("frame_scores")
        if not isinstance(raw_scores, list):
            raise InvalidOperationError(
                f"analysis/asd.json track {track_id} has no frame_scores list; "
                "run detect_asd first"
            )
        scores: list[float] = []
        for value in raw_scores:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise InvalidOperationError(
                    f"analysis/asd.json track {track_id} has a non-numeric "
                    "frame score; run detect_asd first"
                )
            score = float(value)
            if not math.isfinite(score):
                raise InvalidOperationError(
                    f"analysis/asd.json track {track_id} has a non-finite "
                    "frame score; run detect_asd first"
                )
            scores.append(score)
        if source_id != program_id:
            continue
        if "start_s" not in entry:
            # Legacy entry written before per-entry timestamps: its
            # frames have no known time origin, so they stay readable
            # but never fuse. Re-running detect_asd rewrites the entry
            # with start_s/end_s.
            logger.warning(
                "analysis/asd.json track %s has no start_s (legacy "
                "unknown-time entry); excluded from ASD fusion",
                track_id,
            )
            continue
        raw_origin = entry.get("start_s")
        if (
            isinstance(raw_origin, bool)
            or not isinstance(raw_origin, (int, float))
            or not math.isfinite(float(raw_origin))
        ):
            raise InvalidOperationError(
                f"analysis/asd.json track {track_id} has an invalid "
                "start_s; run detect_asd first"
            )
        if track_id not in known:
            raise InvalidOperationError(
                f"analysis/asd.json references face track {track_id}, which is "
                "no longer on the program angle; re-run detect_asd"
            )
        if track_id in frames:
            raise InvalidOperationError(
                f"analysis/asd.json repeats face track {track_id}; "
                "re-run detect_asd"
            )
        frames[track_id] = scores
        origins[track_id] = float(raw_origin)
    return frames, origins


def _normalise_detections(
    frames: Sequence[Frame], detections: Sequence[FaceDetection]
) -> list[_NormalisedDetection]:
    """Apply the detector's acceptance filters and normalise to the frame."""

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
                _NormalisedDetection(
                    ts=frame.timestamp_s,
                    cx=detection.cx / width,
                    cy=detection.cy / height,
                    w=detection.w / width,
                    h=detection.h / height,
                    score=detection.score,
                    frame_width=width,
                    frame_height=height,
                    landmarks=_normalise_landmarks(
                        detection.landmarks, width, height
                    ),
                )
            )
    return normalised


def _associate_tracklets(
    detections: Sequence[_NormalisedDetection], every_s: float
) -> list[_Tracklet]:
    """Greedily follow faces across frames, one detection per tracklet per frame.

    Detections are visited timestamp by timestamp and, within a frame, left to
    right by centre then by descending score, so association is deterministic.
    A tracklet is a candidate only when its last detection is from an earlier
    frame and at most ``TRACKLET_MAX_GAP_FACTOR`` sampling intervals ago.
    """

    by_timestamp: dict[float, list[_NormalisedDetection]] = defaultdict(list)
    for detection in detections:
        by_timestamp[detection.ts].append(detection)

    max_gap = TRACKLET_MAX_GAP_FACTOR * every_s
    tracklets: list[_Tracklet] = []
    for timestamp in sorted(by_timestamp):
        group = sorted(by_timestamp[timestamp], key=lambda item: (item.cx, -item.score))
        for detection in group:
            best_key: tuple[float, float, int] | None = None
            best_tracklet: _Tracklet | None = None
            for tracklet in tracklets:
                if tracklet.end_s >= timestamp:
                    continue
                if timestamp - tracklet.end_s > max_gap:
                    continue
                cost = _association_cost(tracklet.last, detection)
                if cost > TRACKLET_MAX_COST:
                    continue
                # Cheapest match wins; ties prefer the earliest tracklet and
                # then the one created first.
                key = (cost, tracklet.start_s, tracklet.index)
                if best_key is None or key < best_key:
                    best_key = key
                    best_tracklet = tracklet
            if best_tracklet is None:
                tracklets.append(
                    _Tracklet(index=len(tracklets), detections=[detection])
                )
            else:
                best_tracklet.detections.append(detection)
    return tracklets


def _association_cost(
    first: _NormalisedDetection, second: _NormalisedDetection
) -> float:
    """Weighted IoU and centre-distance cost between two normalised boxes."""

    iou = _iou(first.box, second.box)
    center_distance = math.hypot(first.cx - second.cx, first.cy - second.cy)
    center_term = min(1.0, center_distance / TRACKLET_CENTER_SCALE)
    return TRACKLET_IOU_WEIGHT * (1.0 - iou) + TRACKLET_CENTER_WEIGHT * center_term


def _agglomerate(tracklets: Sequence[_Tracklet]) -> list[list[_Tracklet]]:
    """Average-linkage merge of tracklets that never overlap in time.

    Temporal overlap is a hard cannot-link: two tracklets that co-existed may
    only be the same person after an association split, so they stay apart.
    Cluster statistics are derived from the members on demand, so a merge is
    reflected immediately.
    """

    clusters: list[list[_Tracklet]] = [[tracklet] for tracklet in tracklets]
    while True:
        best_key: tuple[float, float, tuple[int, ...]] | None = None
        best_pair: tuple[int, int] | None = None
        for left in range(len(clusters)):
            for right in range(left + 1, len(clusters)):
                if _clusters_overlap(clusters[left], clusters[right]):
                    continue
                distance = _average_linkage(clusters[left], clusters[right])
                members = clusters[left] + clusters[right]
                # Stable tie-break: earliest start, then member creation order.
                key = (
                    distance,
                    min(tracklet.start_s for tracklet in members),
                    tuple(sorted(tracklet.index for tracklet in members)),
                )
                if best_key is None or key < best_key:
                    best_key = key
                    best_pair = (left, right)
        if (
            best_key is None
            or best_pair is None
            or best_key[0] >= AGGLOMERATION_MAX_DISTANCE
        ):
            break
        left, right = best_pair
        clusters[left] = clusters[left] + clusters[right]
        del clusters[right]
    return clusters


def _clusters_overlap(
    first: Sequence[_Tracklet], second: Sequence[_Tracklet]
) -> bool:
    """Whether any tracklet of one cluster shares a timestamp with one of the other.

    Bounds are inclusive: a tracklet ending at ``t`` and one starting at ``t``
    both have a detection at that timestamp, so they may be two co-visible
    faces and never merge. A split tracklet resumes at a later timestamp, so
    inclusive bounds do not prevent re-joining separate appearances.
    """

    return any(
        a.start_s <= b.end_s and b.start_s <= a.end_s for a in first for b in second
    )


def _average_linkage(
    first: Sequence[_Tracklet], second: Sequence[_Tracklet]
) -> float:
    """Mean pairwise tracklet distance between two clusters."""

    return statistics.fmean(_tracklet_distance(a, b) for a in first for b in second)


def _tracklet_distance(first: _Tracklet, second: _Tracklet) -> float:
    """Euclidean distance between the median ``(cx, cy, w, h)`` features."""

    return math.dist(first.feature(), second.feature())


def _feature(
    detections: Sequence[_NormalisedDetection],
) -> tuple[float, float, float, float]:
    """Median ``(cx, cy, w, h)`` of the detections."""

    return (
        _median(item.cx for item in detections),
        _median(item.cy for item in detections),
        _median(item.w for item in detections),
        _median(item.h for item in detections),
    )


def _median(values: Iterable[float]) -> float:
    return float(statistics.median(values))


def _face_sample_quality(
    *,
    score: float,
    laplacian: float,
    blur_min_variance: float,
    width_px: float,
    height_px: float,
) -> float:
    """Composite quality factor in [0, 1] for one accepted face sample.

    ``score`` is the detector confidence clamped to [0, 1]; the blur
    factor is ``min(1, laplacian / blur_min_variance)`` (1.0 when the
    blur floor is disabled at 0, so no division by zero); the size
    factor is ``min(width_px, height_px)`` relative to the 112 px aligned
    crop, capped at 1.0 - a face whose short side reaches the native
    crop size saturates, smaller faces are down-weighted in proportion
    to the detail their upsampled crop actually carries. The composite
    is the product of the three factors, clamped to [0, 1]; non-finite
    inputs score 0.
    """

    def _clamped(value: float) -> float:
        return min(1.0, max(0.0, value)) if math.isfinite(value) else 0.0

    score_factor = _clamped(float(score))
    if blur_min_variance > 0:
        blur_factor = _clamped(float(laplacian) / float(blur_min_variance))
    else:
        blur_factor = 1.0 if math.isfinite(float(laplacian)) else 0.0
    short_side = min(float(width_px), float(height_px))
    size_factor = (
        _clamped(short_side / min(FACE_SIZE)) if math.isfinite(short_side) else 0.0
    )
    return _clamped(score_factor * blur_factor * size_factor)


def _pool_face_vectors(
    vectors: Sequence[np.ndarray], qualities: Sequence[float]
) -> np.ndarray:
    """Robust trimmed quality-weighted mean of per-sample unit vectors.

    Mirrors :func:`_pool_voice_windows`: each vector is unit-normalised
    first (weights are the per-sample composite qualities), and with at
    least four samples the ``floor(n / 4)`` samples whose cosine to the
    (re-normalised) component-wise median vector is lowest are trimmed
    (ties drop the earlier sample first; a degenerate median skips
    trimming). The surviving weighted mean is re-normalised to unit
    length; when every surviving quality is 0 the plain mean is used so
    the centroid stays defined.
    """

    if len(vectors) != len(qualities) or not vectors:
        raise ValueError("vectors and qualities must be non-empty and aligned")
    units = tuple(_unit_array(vector) for vector in vectors)
    weights = [
        min(1.0, max(0.0, float(q))) if math.isfinite(float(q)) else 0.0
        for q in qualities
    ]
    kept = list(range(len(units)))
    if len(units) >= 4:
        median = np.asarray(np.median(np.stack(units), axis=0), dtype=np.float64)
        median_norm = float(np.linalg.norm(median))
        if median_norm > 0.0 and math.isfinite(median_norm):
            median_unit = median / median_norm
            cosines = [float(unit @ median_unit) for unit in units]
            drop_count = len(units) // 4
            lowest = sorted(range(len(units)), key=lambda i: (cosines[i], i))[
                :drop_count
            ]
            kept = [index for index in kept if index not in set(lowest)]
    total_weight = sum(weights[index] for index in kept)
    if total_weight <= 0.0:
        mean = np.asarray(
            np.mean([units[index] for index in kept], axis=0), dtype=np.float32
        )
    else:
        mean = np.asarray(
            sum(weights[index] * units[index] for index in kept) / total_weight,
            dtype=np.float32,
        )
    return (mean / _norm(mean)).astype(np.float32)


def _sample_timestamps(
    start_s: float, end_s: float, count: int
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
    detections: Sequence[FaceDetection], track: _TrackRef, image: np.ndarray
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


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


async def _get_store_bytes(store: ObjectStore, key: str) -> bytes:
    """Read one small object as bytes (streams closed shielded)."""

    streamed = await store.get_stream(key)
    try:
        return await anyio.to_thread.run_sync(partial(_read_all, streamed.stream))
    finally:
        with anyio.CancelScope(shield=True), suppress(Exception):
            await anyio.to_thread.run_sync(streamed.stream.close)


def _window_covers_turn(
    window_start_s: float, window_end_s: float, turn_start_s: float, turn_end_s: float
) -> bool:
    """A stored voice window speaks for a turn when half of it lies inside."""

    duration = float(window_end_s) - float(window_start_s)
    if duration <= 0:
        return False
    overlap = min(float(window_end_s), float(turn_end_s)) - max(
        float(window_start_s), float(turn_start_s)
    )
    return overlap >= 0.5 * duration


def _attempt_summary(
    decision: TurnDecision, absent: dict[str, str]
) -> list[dict[str, Any]]:
    """Every precedence kind's outcome, for the deciding row's detail."""

    summary: list[dict[str, Any]] = []
    for kind in ("mic", "voiceprint", "face_voice", "asd"):
        attempt = next(
            (item for item in decision.attempts if item.kind == kind), None
        )
        if attempt is not None:
            summary.append(
                {
                    "kind": kind,
                    "outcome": attempt.detail.get("outcome"),
                    "person_id": str(attempt.person_id)
                    if attempt.person_id is not None
                    else None,
                    "person_name": attempt.person_name,
                    "score": attempt.score,
                }
            )
        else:
            summary.append(
                {
                    "kind": kind,
                    "outcome": absent.get(kind, "not_tried"),
                    "person_id": None,
                    "person_name": None,
                    "score": None,
                }
            )
    return summary


def _evidence_summary(
    turn: SpeakerTurn, evidence: Sequence[TurnSpeakerEvidence]
) -> dict[str, Any] | None:
    """The deciding row's kind/score/detail for the turn API shape."""

    if turn.resolution_kind is None:
        return None
    rows = [row for row in evidence if row.turn_id == turn.id]
    manual = [row for row in rows if row.kind == "manual"]
    deciding = manual[-1] if manual else None
    if deciding is None:
        matching = [row for row in rows if row.kind == turn.resolution_kind]
        deciding = matching[-1] if matching else None
    if deciding is None:
        return None
    summary: dict[str, Any] = {
        "kind": deciding.kind,
        "score": deciding.score,
        "fingerprint": deciding.fingerprint,
        "resolved_at": deciding.resolved_at.isoformat()
        if deciding.resolved_at is not None
        else None,
    }
    if isinstance(deciding.detail, dict):
        summary.update(deciding.detail)
    return summary

async def _get_store_text(store: ObjectStore, key: str) -> str:
    """Read one small object as UTF-8 text (streams closed shielded)."""

    return (await _get_store_bytes(store, key)).decode("utf-8")


def _current_transcript_keys(prefix: str, episode: Episode) -> tuple[str, str]:
    """The (transcript, captions) keys the episode pointer currently names.

    ``TranscribeService`` publishes generations and flips
    ``episode.transcript_generation``; generation 0 (nothing published
    through the pointer) falls back to the legacy fixed
    ``analysis/transcript.json`` / ``analysis/captions.srt`` keys.
    """

    generation = int(episode.transcript_generation or 0)
    if generation > 0:
        return transcript_key(prefix, generation), captions_key(prefix, generation)
    return (
        analysis_key(prefix, "transcript.json"),
        analysis_key(prefix, "captions.srt"),
    )


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_transcript_payload(payload: Any) -> dict[str, Any]:
    """Shape-check a parsed transcript against the producer's payload.

    Only the fields the producer guarantees are required; unknown keys pass
    through untouched (the API schema allows extras for the same reason).
    Anything else is a mapped domain error, so a corrupt stored object
    never degrades into a silent empty transcript or a 500.
    """

    def malformed() -> InvalidOperationError:
        return InvalidOperationError(
            "the stored transcript does not match the transcript format"
        )

    if not isinstance(payload, dict):
        raise malformed()
    version = payload.get("version")
    if not isinstance(version, int) or isinstance(version, bool):
        raise malformed()
    if not isinstance(payload.get("backend"), str):
        raise malformed()
    if not isinstance(payload.get("model"), str):
        raise malformed()
    if "language" not in payload or not (
        payload["language"] is None or isinstance(payload["language"], str)
    ):
        raise malformed()
    if not _is_number(payload.get("duration_s")):
        raise malformed()
    segments = payload.get("segments")
    if not isinstance(segments, list):
        raise malformed()
    for segment in segments:
        if not isinstance(segment, dict):
            raise malformed()
        if not _is_number(segment.get("start_s")) or not _is_number(
            segment.get("end_s")
        ):
            raise malformed()
        if not isinstance(segment.get("text"), str):
            raise malformed()
        speaker = segment.get("speaker")
        if speaker is not None and not isinstance(speaker, str):
            raise malformed()
    return payload


async def _read_flac_sidecar(
    store: ObjectStore, workspace_prefix: str, source_id: UUID
) -> dict[str, Any] | None:
    """Parse the FLAC sidecar; missing or malformed reads as stale (None)."""

    key = audio_cache_sidecar_key(workspace_prefix, source_id)
    try:
        text = await _get_store_text(store, key)
        payload = json.loads(text)
    except (StorageNotFoundError, ValueError, UnicodeDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    sha256 = payload.get("sha256")
    size = payload.get("size_bytes")
    if not isinstance(sha256, str) or not sha256 or not isinstance(size, int) or size < 0:
        return None
    return {"sha256": sha256, "size_bytes": size}


def _read_all(stream: BinaryIO) -> bytes:
    chunks: list[bytes] = []
    while chunk := stream.read(1024 * 1024):
        chunks.append(chunk)
    return b"".join(chunks)


def _file_size(path: Path) -> int:
    return path.stat().st_size


def _add_aligned(mixed: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """Add two mono tracks that start at the same instant, padding the shorter."""

    length = max(mixed.size, samples.size)
    total = np.zeros(length, dtype=np.float32)
    total[: mixed.size] = mixed
    total[: samples.size] += samples
    return total


def _write_wav(target: Path, samples: np.ndarray, rate: int) -> None:
    """Write mono float samples as a 16-bit PCM WAV."""

    import wave

    target.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(samples, -1.0, 1.0)
    with wave.open(str(target), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes((pcm * 32767.0).astype("<i2").tobytes())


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
    "AGGLOMERATION_MAX_DISTANCE",
    "OVERLAP_MIN_S",
    "TRACKLET_CENTER_SCALE",
    "TRACKLET_CENTER_WEIGHT",
    "TRACKLET_IOU_WEIGHT",
    "TRACKLET_MAX_COST",
    "TRACKLET_MAX_GAP_FACTOR",
    "ThumbnailHandle",
    "TrackService",
]
