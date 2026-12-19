"""Analysis orchestration: face tracks, diarization, voiceprints and ASD.

The transport-neutral service the queue tasks call. It resolves the configured
backends from their registries, does all media/model work off the event loop,
and writes database rows only in short transactions at the end. Thumbnails and
``analysis/*.json`` files are produced here, never by the API process, because
the API image has no OpenCV and must stay able to import ``app.main``.
"""

from __future__ import annotations

import io
import json
import logging
from collections.abc import Awaitable, Callable, Iterable, Sequence
from pathlib import Path
from typing import Any, cast
from uuid import UUID

from app.config import settings
from app.core.exceptions import InvalidOperationError
from app.core.protocols import (
    ActiveSpeakerDetector,
    Diarizer,
    FaceDetection,
    FaceDetector,
    FaceTrackData,
    Frame,
)
from app.media.audio import decode_audio as decode_audio
from app.media.audio import decode_audio_async as decode_audio_async
from app.media.crops import ClusterChunk
from app.media.crops import _read_frame as _read_frame
from app.media.crops import laplacian_variance as laplacian_variance
from app.media.crops import make_track_cluster_provider as make_track_cluster_provider
from app.media.frames import sample_frames_async as sample_frames_async
from app.media.probe import probe_async as probe_async
from app.media.thumbnails import write_thumbnail_async as write_thumbnail_async
from app.models.episode import Episode
from app.models.face_track import FaceTrack
from app.models.source import Source
from app.models.speaker_audit import EpisodeSpeakerAudit
from app.models.speaker_turn import SpeakerTurn
from app.repositories.unit_of_work import UnitOfWork
from app.services.base import BaseService, PageResult
from app.services.paths import analysis_key, resolve_workspace_prefix, scratch_workspace_path
from app.services.speaker_evidence import ResolvedTurnRef
from app.services.track_asd import TrackAsd
from app.services.track_asd_math import _ASD_PARTIAL_FILENAMES as _ASD_PARTIAL_FILENAMES
from app.services.track_asd_math import ASD_SCORER_CODE_VERSION as ASD_SCORER_CODE_VERSION
from app.services.track_asd_math import _aggregate_asd_scores as _aggregate_asd_scores
from app.services.track_asd_math import _asd_resume_fingerprint as _asd_resume_fingerprint
from app.services.track_asd_math import _compete_asd_scores as _compete_asd_scores
from app.services.track_asd_math import _prepare_asd_frames as _prepare_asd_frames
from app.services.track_asd_math import _smooth_asd_scores as _smooth_asd_scores
from app.services.track_asd_math import _turn_asd_score as _turn_asd_score
from app.services.track_audio import TrackAudio
from app.services.track_audit import AUDIT_MIN_DETECTED_SPEECH_S as AUDIT_MIN_DETECTED_SPEECH_S
from app.services.track_audit import TrackAudit
from app.services.track_audit import _audit_reason as _audit_reason
from app.services.track_diarize import TrackDiarize
from app.services.track_diarize import _mark_overlaps as _mark_overlaps
from app.services.track_face_embed import TrackFaceEmbed
from app.services.track_faces import TrackFaces
from app.services.track_faces import _face_sampling as _face_sampling
from app.services.track_faces_math import _agglomerate as _agglomerate
from app.services.track_faces_math import _face_crop as _face_crop
from app.services.track_faces_math import _face_sample_quality as _face_sample_quality
from app.services.track_faces_math import _NormalisedDetection as _NormalisedDetection
from app.services.track_faces_math import _pool_face_vectors as _pool_face_vectors
from app.services.track_faces_math import _Tracklet as _Tracklet
from app.services.track_program_mix import TrackProgramMix
from app.services.track_reads import ThumbnailHandle, TrackReads
from app.services.track_refs import (
    AGGLOMERATION_MAX_DISTANCE,
    OVERLAP_MIN_S,
    TRACKLET_CENTER_SCALE,
    TRACKLET_CENTER_WEIGHT,
    TRACKLET_IOU_WEIGHT,
    TRACKLET_MAX_COST,
    TRACKLET_MAX_GAP_FACTOR,
    _SourceRef,
    _TrackRef,
)
from app.services.track_refs import (
    _TrackDraft as _TrackDraft,
)
from app.services.track_resolution import (
    SpeakerResolutionOutcome,
    TrackResolution,
    TurnSpeakerOverrideOutcome,
)
from app.services.track_voice_embed import TrackVoiceEmbed
from app.services.track_voice_math import _apply_crosstalk_gate as _apply_crosstalk_gate
from app.services.track_voice_math import _pool_voice_windows as _pool_voice_windows
from app.services.track_voice_math import _voice_window_quality as _voice_window_quality
from app.services.track_voice_math import _voice_windows as _voice_windows
from app.services.track_voice_math import _voice_windows_detailed as _voice_windows_detailed
from app.services.track_voice_math import _VoiceWindow as _VoiceWindow
from app.services.track_voice_math import _window_dbfs as _window_dbfs
from app.services.workcache import working_set_cache
from app.storage import datasets_store
from app.storage.base import ObjectStore
from app.storage.cache import WorkingSetCache

logger = logging.getLogger("dossier.tracks")

Progress = Callable[[float, str], Awaitable[None]]

# Speech seconds at or above which the speaker audit counts a person as
# detected; below it a speaker is low-activity (or lost when expected
# speech is above the floor and nothing was detected). The value is
# single-sourced from app.services.track_audit (imported above); this
# module binding is the patch seam (tests monkeypatch it here), and the
# audit stage reads it through the ``_audit_min_detected_speech_s``
# facade property, which resolves this global at call time.


class TrackService(BaseService):
    """Detect and cluster faces, diarize, embed voices and score active speakers.

    The private one-line delegators kept here are deprecated compatibility
    shims for existing callers (mostly tests): new code uses the owning part
    (self._faces, self._audit, self._audio, ...) directly. They are removed
    once those callers migrate (expiry: next OOP-07 slice).
    """

    def __init__(
        self,
        uow: UnitOfWork,
        *,
        datasets_dir: Path | None = None,
        store: ObjectStore | None = None,
        cache: WorkingSetCache | None = None,
    ) -> None:
        super().__init__(uow)
        self._datasets_dir = Path(settings.datasets_dir if datasets_dir is None else datasets_dir)
        # Analysis JSON, thumbnails and the FLAC cache live in the bucket;
        # managed masters materialize into the working-set cache for
        # OpenCV/ffmpeg, and the FLAC decode still reads a validated local
        # working copy (see the FLAC helpers below).
        self._store = datasets_store(settings, injected=store)
        self._cache = working_set_cache(self._store, cache)
        self._reads = TrackReads(uow, store=self._store)
        self._audio = TrackAudio(store=self._store, cache=self._cache)
        self._faces = TrackFaces(
            uow,
            store=self._store,
            cache=self._cache,
            reads=self._reads,
            workspace_ref=self._workspace_ref,
            make_detector=lambda: self._make_detector(),
            sample_frames=lambda *args, **kwargs: sample_frames_async(*args, **kwargs),
            write_thumbnail=lambda *args, **kwargs: write_thumbnail_async(*args, **kwargs),
        )
        self._resolution = TrackResolution(uow, reads=self._reads, store=self._store)
        self._audit = TrackAudit(
            uow,
            store=self._store,
            cache=self._cache,
            reads=self._reads,
            audio=self._audio,
            workspace_ref=self._workspace_ref,
            decode_audio=lambda *args, **kwargs: decode_audio(*args, **kwargs),
            audit_min_detected_speech_s=lambda: AUDIT_MIN_DETECTED_SPEECH_S,
        )
        self._diarize = TrackDiarize(
            uow,
            store=self._store,
            cache=self._cache,
            reads=self._reads,
            audio=self._audio,
            workspace_ref=self._workspace_ref,
            make_diarizer=lambda: self._make_diarizer(),
            decode_audio=lambda *args, **kwargs: decode_audio(*args, **kwargs),
            audit=self._audit,
            resolution=self._resolution,
        )
        self._program_mix = TrackProgramMix(
            uow,
            store=self._store,
            reads=self._reads,
            audio=self._audio,
            workspace_ref=self._workspace_ref,
            decode_audio=lambda *args, **kwargs: decode_audio(*args, **kwargs),
        )
        self._voice_embed = TrackVoiceEmbed(
            uow,
            store=self._store,
            cache=self._cache,
            reads=self._reads,
            audio=self._audio,
            workspace_ref=self._workspace_ref,
            make_voice_embedder=lambda: self._make_voice_embedder(),
            decode_audio=lambda *args, **kwargs: decode_audio(*args, **kwargs),
            write_analysis=self._write_analysis,
            source_for_cluster=TrackDiarize._source_for_cluster,
        )
        self._asd = TrackAsd(
            uow,
            store=self._store,
            cache=self._cache,
            datasets_dir=self._datasets_dir,
            reads=self._reads,
            workspace_ref=self._workspace_ref,
            make_asd_scorer=lambda providers: self._make_asd_scorer(providers),
            probe_async=lambda *args, **kwargs: probe_async(*args, **kwargs),
            make_track_cluster_provider=lambda *args, **kwargs: make_track_cluster_provider(
                *args, **kwargs
            ),
            decode_audio_async=lambda *args, **kwargs: decode_audio_async(*args, **kwargs),
            write_analysis=self._write_analysis,
        )
        self._face_embed = TrackFaceEmbed(
            uow,
            store=self._store,
            cache=self._cache,
            reads=self._reads,
            make_face_embedder=lambda: self._make_face_embedder(),
            make_detector=lambda: self._make_detector(),
            read_frame=lambda *args, **kwargs: _read_frame(*args, **kwargs),
            face_crop=lambda *args, **kwargs: _face_crop(*args, **kwargs),
            laplacian_variance=lambda *args, **kwargs: laplacian_variance(*args, **kwargs),
        )

    # -- patched-global seams ----------------------------------------------
    # Tests monkeypatch module-level names in this module with string
    # targets (``app.services.tracks.decode_audio`` and friends, raising=).
    # Stage call sites read them through these properties, which resolve
    # the module global at call time, so a patch lands exactly as it did
    # when the call lived in this module. ``_audit_min_detected_speech_s``
    # is the same seam for the audit floor constant.
    @property
    def _decode_audio(self) -> Callable[..., Any]:
        return decode_audio

    @property
    def _decode_audio_async(self) -> Callable[..., Any]:
        return decode_audio_async

    @property
    def _sample_frames_async(self) -> Callable[..., Any]:
        return sample_frames_async

    @property
    def _write_thumbnail_async(self) -> Callable[..., Any]:
        return write_thumbnail_async

    @property
    def _probe_async(self) -> Callable[..., Any]:
        return probe_async

    @property
    def _make_track_cluster_provider(self) -> Callable[..., Any]:
        return make_track_cluster_provider

    @property
    def _read_frame(self) -> Callable[..., Any]:
        return _read_frame

    @property
    def _face_crop(self) -> Callable[..., Any]:
        return _face_crop

    @property
    def _laplacian_variance(self) -> Callable[..., Any]:
        return laplacian_variance

    @property
    def _audit_min_detected_speech_s(self) -> float:
        return AUDIT_MIN_DETECTED_SPEECH_S

    # ------------------------------------------------------------------ pipeline

    async def _record_asd_failure(
        self,
        episode_id: UUID,
        *,
        episode: Episode,
        sources: Sequence[Source],
        error_type: str,
        message: str,
    ) -> None:
        return await self._asd._record_asd_failure(
            episode_id=episode_id,
            episode=episode,
            sources=sources,
            error_type=error_type,
            message=message,
        )

    async def _face_identity_available(self) -> bool:
        return await self._face_embed._face_identity_available()

    # ------------------------------------------------------------------ faces

    async def detect_faces(
        self, episode_id: UUID, source_id: UUID | None = None, progress: Progress | None = None
    ) -> list[FaceTrack]:
        return await self._faces.detect_faces(
            episode_id=episode_id, source_id=source_id, progress=progress
        )

    @staticmethod
    def _cluster_source(
        source: Source | _SourceRef,
        frames: Sequence[Frame],
        detections: Sequence[FaceDetection],
        *,
        every_s: float,
    ) -> list[_TrackDraft]:
        return TrackFaces._cluster_source(
            source=source, frames=frames, detections=detections, every_s=every_s
        )

    async def _write_thumbnails(
        self,
        root: Path,
        drafts: Sequence[_TrackDraft],
        locators: dict[UUID, Path | str],
        *,
        workspace_prefix: str | None = None,
    ) -> None:
        return await self._faces._write_thumbnails(
            root=root, drafts=drafts, locators=locators, workspace_prefix=workspace_prefix
        )

    async def _write_thumbnails_to_store(
        self, workspace_prefix: str, drafts: Sequence[_TrackDraft], locators: dict[UUID, Path | str]
    ) -> None:
        return await self._faces._write_thumbnails_to_store(
            workspace_prefix=workspace_prefix, drafts=drafts, locators=locators
        )

    # ------------------------------------------------------------------ diarization

    async def diarize(
        self, episode_id: UUID, progress: Progress | None = None
    ) -> list[SpeakerTurn]:
        return await self._diarize.diarize(episode_id=episode_id, progress=progress)

    # ------------------------------------------------------------------ speaker audit

    async def audit_episode_speakers(
        self, episode_id: UUID, *, mic_truth: dict[str, list[tuple[float, float]]] | None = None
    ) -> list[EpisodeSpeakerAudit]:
        return await self._audit.audit_episode_speakers(episode_id=episode_id, mic_truth=mic_truth)

    def _mic_truth_cache_key(self, prefix: str, source_id: UUID) -> str:
        return self._audit._mic_truth_cache_key(prefix=prefix, source_id=source_id)

    async def _mic_identity(
        self, prefix: str, source: _SourceRef, digest_sources: Sequence[_SourceRef]
    ) -> str | None:
        return await self._audit._mic_identity(
            prefix=prefix, source=source, digest_sources=digest_sources
        )

    async def _read_mic_truth_cache(
        self, prefix: str, source_id: UUID, fingerprint: str
    ) -> list[tuple[float, float]] | None:
        return await self._audit._read_mic_truth_cache(
            prefix=prefix, source_id=source_id, fingerprint=fingerprint
        )

    async def _write_mic_truth_cache(
        self,
        prefix: str,
        source_id: UUID,
        fingerprint: str,
        intervals: Sequence[tuple[float, float]],
    ) -> None:
        return await self._audit._write_mic_truth_cache(
            prefix=prefix, source_id=source_id, fingerprint=fingerprint, intervals=intervals
        )

    async def _store_mic_truth_cache(
        self,
        episode: Episode,
        sources: Sequence[Source],
        mic_truth: dict[str, list[tuple[float, float]]],
    ) -> None:
        return await self._audit._store_mic_truth_cache(
            episode=episode, sources=sources, mic_truth=mic_truth
        )

    async def _compute_mic_intervals(
        self, root: Path, prefix: str, source: _SourceRef, source_refs: Sequence[_SourceRef]
    ) -> list[tuple[float, float]]:
        return await self._audit._compute_mic_intervals(
            root=root, prefix=prefix, source=source, source_refs=source_refs
        )

    async def _mic_truth_intervals(
        self, episode: Episode, sources: Sequence[Source]
    ) -> dict[str, list[tuple[float, float]]]:
        return await self._audit._mic_truth_intervals(episode=episode, sources=sources)

    async def list_speaker_audit(
        self, episode_id: UUID, *, limit: int = 100, offset: int = 0
    ) -> PageResult[dict[str, Any]]:
        return await self._audit.list_speaker_audit(
            episode_id=episode_id, limit=limit, offset=offset
        )

    # ------------------------------------------------------------------ program mix

    async def ensure_program_mix(self, episode_id: UUID) -> Source | None:
        return await self._program_mix.ensure_program_mix(episode_id=episode_id)

    # ------------------------------------------------------------------ voiceprints

    async def embed_voices(
        self, episode_id: UUID, progress: Progress | None = None
    ) -> list[dict[str, Any]]:
        return await self._voice_embed.embed_voices(episode_id=episode_id, progress=progress)

    # ------------------------------------------------------------------ active speaker

    async def _load_asd_partial(
        self,
        workspace_prefix: str,
        fingerprint: str,
        tracks: Sequence[_TrackRef],
        *,
        partial_filename: str = "asd.partial.json",
    ) -> tuple[dict[UUID, dict[str, Any]], dict[UUID, float]]:
        return await self._asd._load_asd_partial(
            workspace_prefix=workspace_prefix,
            fingerprint=fingerprint,
            tracks=tracks,
            partial_filename=partial_filename,
        )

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
        return await self._asd._score_asd_scope(
            episode_duration_s=episode_duration_s,
            root=root,
            prefix=prefix,
            scoped_angles=scoped_angles,
            by_source=by_source,
            ordered_ids=ordered_ids,
            fingerprint=fingerprint,
            partial_filename=partial_filename,
            report=report,
        )

    async def detect_asd(
        self, episode_id: UUID, progress: Progress | None = None, *, scope: str = "all"
    ) -> list[dict[str, Any]]:
        return await self._asd.detect_asd(episode_id=episode_id, progress=progress, scope=scope)

    async def _read_gated_asd_entries(
        self,
        *,
        prefix: str,
        track_refs: list[_TrackRef],
        program_id: UUID,
        duration_s: float | None,
    ) -> tuple[dict[str, dict[str, Any]], dict[str, float], dict[str, Any] | None, dict[str, str]]:
        return await self._asd._read_gated_asd_entries(
            prefix=prefix, track_refs=track_refs, program_id=program_id, duration_s=duration_s
        )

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
        return await self._asd._publish_asd_union(
            episode_id=episode_id,
            root=root,
            prefix=prefix,
            angles=angles,
            program_id=program_id,
            track_refs=track_refs,
            new_frame_entries=new_frame_entries,
            new_scores=new_scores,
            writer_scope=writer_scope,
            writer_fingerprint=writer_fingerprint,
            duration_s=duration_s,
            partial_filename=partial_filename,
            fuse_frames=fuse_frames,
            fuse_tracks=fuse_tracks,
            fuse_origins=fuse_origins,
        )

    async def _fuse_asd(
        self,
        episode_id: UUID,
        *,
        program_id: UUID | None,
        tracks: Sequence[_TrackRef],
        frames: dict[UUID, list[float]],
        origins: dict[UUID, float] | None = None,
    ) -> int:
        return await self._asd._fuse_asd(
            episode_id=episode_id,
            program_id=program_id,
            tracks=tracks,
            frames=frames,
            origins=origins,
        )

    async def backfill_asd_face_tracks(self, episode_id: UUID) -> int:
        return await self._asd.backfill_asd_face_tracks(episode_id=episode_id)

    # ------------------------------------------------------------------ optional face identity

    async def embed_faces(self, episode_id: UUID, progress: Progress | None = None) -> list[UUID]:
        return await self._face_embed.embed_faces(episode_id=episode_id, progress=progress)

    # ------------------------------------------------------------------ reads

    async def list_tracks(
        self,
        episode_id: UUID,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> PageResult[FaceTrack]:
        return await self._reads.list_tracks(episode_id, limit=limit, offset=offset)

    # ------------------------------------------------------------------ speaker resolution

    async def refresh_speaker_resolution(self, episode_id: UUID) -> None:
        return await self._resolution.refresh_speaker_resolution(episode_id)

    async def resolve_speaker_turns(self, episode_id: UUID) -> SpeakerResolutionOutcome:
        return await self._resolution.resolve_speaker_turns(episode_id=episode_id)

    async def assign_turn_speaker(
        self, episode_id: UUID, turn_id: UUID, person_id: UUID
    ) -> TurnSpeakerOverrideOutcome:
        return await self._resolution.assign_turn_speaker(
            episode_id=episode_id, turn_id=turn_id, person_id=person_id
        )

    async def list_unattributed_turns(
        self, episode_id: UUID, *, limit: int = 100, offset: int = 0
    ) -> PageResult[dict[str, Any]]:
        return await self._reads.list_unattributed_turns(episode_id, limit=limit, offset=offset)

    async def list_turns(
        self,
        episode_id: UUID,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> PageResult[dict[str, Any]]:
        return await self._reads.list_turns(episode_id, limit=limit, offset=offset)

    async def _person_names(self, episode: Episode, person_ids: set[UUID]) -> dict[UUID, str]:
        return await self._reads._person_names(episode, person_ids)

    async def _resolved_turn_refs(
        self, episode: Episode, turns: Sequence[SpeakerTurn]
    ) -> list[ResolvedTurnRef]:
        return await self._reads._resolved_turn_refs(episode, turns)

    async def get_transcript(self, episode_id: UUID) -> dict[str, Any]:
        return await self._reads.get_transcript(episode_id)

    async def _stored_transcript_payload(self, episode: Episode) -> dict[str, Any]:
        return await self._reads._stored_transcript_payload(episode)

    async def get_captions(self, episode_id: UUID) -> bytes:
        return await self._reads.get_captions(episode_id)

    async def thumbnail_handle(self, track_id: UUID) -> ThumbnailHandle:
        return await self._reads.thumbnail_handle(track_id)

    # ------------------------------------------------------------------ helpers

    async def _episode(self, episode_id: UUID) -> Episode:
        return await self._reads._episode(episode_id)

    async def _sources(self, episode_id: UUID) -> list[Source]:
        return await self._reads._sources(episode_id)

    async def _workspace_ref(self, episode: Episode, sources: Sequence[Source]) -> tuple[Path, str]:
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
        body = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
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
        return await self._audio._ensure_audio_caches(
            root=root,
            sources=sources,
            workspace_prefix=workspace_prefix,
            digest_sources=digest_sources,
        )

    async def _ensure_audio_caches_s3(
        self,
        root: Path,
        sources: Sequence[_SourceRef],
        workspace_prefix: str,
        *,
        digest_sources: Sequence[_SourceRef] | None = None,
    ) -> None:
        return await self._audio._ensure_audio_caches_s3(
            root=root,
            sources=sources,
            workspace_prefix=workspace_prefix,
            digest_sources=digest_sources,
        )

    async def _audio_input(
        self,
        root: Path,
        source: _SourceRef,
        *,
        workspace_prefix: str | None = None,
        master_path: Path | None = None,
    ) -> tuple[Path, int | None]:
        return await self._audio._audio_input(
            root=root, source=source, workspace_prefix=workspace_prefix, master_path=master_path
        )

    async def _master_for_extraction(self, source: _SourceRef) -> Path:
        return await self._audio._master_for_extraction(source=source)

    async def _materialize_flac(
        self,
        workspace_prefix: str,
        source: _SourceRef,
        root: Path,
        *,
        master_path: Path | None = None,
    ) -> Path:
        return await self._audio._materialize_flac(
            workspace_prefix=workspace_prefix, source=source, root=root, master_path=master_path
        )

    async def _flac_sidecar_if_bucket_valid(
        self, workspace_prefix: str, source_id: UUID
    ) -> dict[str, Any] | None:
        return await self._audio._flac_sidecar_if_bucket_valid(
            workspace_prefix=workspace_prefix, source_id=source_id
        )

    async def _local_flac_matches(self, local: Path, sha256: str) -> bool:
        return await self._audio._local_flac_matches(local=local, sha256=sha256)

    async def _put_flac(self, workspace_prefix: str, source_id: UUID, local: Path) -> None:
        return await self._audio._put_flac(
            workspace_prefix=workspace_prefix, source_id=source_id, local=local
        )

    async def _download_flac(
        self, workspace_prefix: str, source_id: UUID, local: Path, expected_sha256: str
    ) -> bool:
        return await self._audio._download_flac(
            workspace_prefix=workspace_prefix,
            source_id=source_id,
            local=local,
            expected_sha256=expected_sha256,
        )

    @staticmethod
    def _angle_targets(sources: Sequence[Source], source_id: UUID | None) -> list[Source]:
        return TrackFaces._angle_targets(sources=sources, source_id=source_id)

    @staticmethod
    def _diarization_source(sources: Sequence[_SourceRef]) -> _SourceRef:
        return TrackDiarize._diarization_source(sources=sources)

    @staticmethod
    def _source_for_cluster(sources: Sequence[_SourceRef], cluster: str) -> _SourceRef | None:
        return TrackDiarize._source_for_cluster(sources=sources, cluster=cluster)

    def _make_detector(self) -> FaceDetector:
        # Construction lives in the composition root (provider catalog
        # factory closure); this method stays the established patch seam.
        from app.composition import create_face_detector

        return cast(FaceDetector, create_face_detector())

    def _make_diarizer(self) -> Diarizer:
        from app.composition import create_diarizer

        return cast(Diarizer, create_diarizer())

    def _make_voice_embedder(self) -> Any:
        from app.composition import create_voice_embedder

        return create_voice_embedder()

    def _make_face_embedder(self) -> Any:
        if not settings.face_embed_backend:
            raise InvalidOperationError("face identity is not enabled")
        from app.composition import create_face_embedder

        return create_face_embedder()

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
        from app.composition import create_asd_scorer

        return cast(ActiveSpeakerDetector, create_asd_scorer())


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
