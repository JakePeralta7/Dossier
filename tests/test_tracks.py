"""Analysis services, track/turn APIs and task wiring."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import subprocess
import wave
from collections.abc import AsyncIterator, Iterator, Sequence
from pathlib import Path
from typing import Any
from uuid import UUID

import numpy as np
import pytest
from httpx import AsyncClient

from app.config import settings
from app.core.exceptions import InvalidOperationError, StorageError
from app.core.ids import new_uuid7
from app.core.protocols import FaceDetection, FaceTrackData, Frame, SpeakerTurnData
from app.detect.registry import ASD_BACKENDS, DIARIZERS, FACE_DETECTORS
from app.embed.registry import VOICE_EMBEDDERS
from app.main import app, lifespan
from app.media.probe import probe_async
from app.media.storage import UploadItem
from app.models.episode import Episode
from app.models.face_track import FaceTrack
from app.models.person_match import PersonMatch
from app.models.source import Source
from app.models.speaker_turn import SpeakerTurn
from app.models.voiceprint import Voiceprint
from app.queue.registry import TASK_REGISTRY
from app.queue.tasks import diarize_episode
from app.repositories.track import (
    EpisodeSpeakerAuditRepository,
    FaceTrackRepository,
    SpeakerTurnRepository,
    TurnSpeakerEvidenceRepository,
)
from app.repositories.unit_of_work import UnitOfWork
from app.services.episodes import EpisodeService
from app.services.ingest import IngestService
from app.services.matches import MatchService
from app.services.paths import analysis_key, captions_key, transcript_key, workspace_prefix_for
from app.services.people import PersonService
from app.services.seasons import SeasonService
from app.services.shows import ShowService
from app.services.tracks import (
    TrackService,
    _agglomerate,
    _aggregate_asd_scores,
    _apply_crosstalk_gate,
    _compete_asd_scores,
    _face_sample_quality,
    _face_sampling,
    _mark_overlaps,
    _NormalisedDetection,
    _pool_face_vectors,
    _pool_voice_windows,
    _prepare_asd_frames,
    _smooth_asd_scores,
    _Tracklet,
    _TrackRef,
    _turn_asd_score,
    _voice_window_quality,
    _voice_windows,
    _voice_windows_detailed,
    _VoiceWindow,
    _window_dbfs,
)
from app.storage.cache import WorkingSetCache
from tests.fakes import FakeObjectStore, PresignableStore
from tests.media_fixtures import make_bundle, make_video, require_ffmpeg
from tests.settings_support import apply_settings


class FakeFaceDetector:
    """Two stable clusters plus one that never reaches the support floor."""

    name = "fake-face"

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        pass

    async def detect(self, frames: Sequence[Frame]) -> list[FaceDetection]:
        detections: list[FaceDetection] = []
        for frame in frames:
            height, width = np.asarray(frame.image).shape[:2]
            detections.append(_detection(frame, width, height, cx=0.5, score=0.9))
            if frame.index >= 3:
                detections.append(_detection(frame, width, height, cx=0.2, score=0.8))
            if frame.index == 0:
                detections.append(_detection(frame, width, height, cx=0.15, score=0.8))
        return detections


def _detection(frame: Frame, width: int, height: int, *, cx: float, score: float) -> FaceDetection:
    box_w = 0.2 * width
    box_h = 0.2 * height
    return FaceDetection(
        frame=frame,
        x=cx * width - box_w / 2,
        y=0.4 * height - box_h / 2,
        w=box_w,
        h=box_h,
        score=score,
    )


def _sampled_frame(
    index: int,
    *,
    every_s: float = 0.2,
    width: int = 160,
    height: int = 120,
) -> Frame:
    """A synthetic frame at ``index * every_s`` seconds."""

    return Frame(
        image=np.zeros((height, width, 3), dtype=np.uint8),
        timestamp_s=round(index * every_s, 6),
        index=index,
    )


def _face(
    frame: Frame,
    *,
    cx: float,
    cy: float = 0.4,
    w: float = 0.2,
    h: float = 0.2,
    score: float = 0.9,
    landmarks: tuple[tuple[float, float], ...] | None = None,
) -> FaceDetection:
    """A face box given in normalised coordinates."""

    height, width = np.asarray(frame.image).shape[:2]
    return FaceDetection(
        frame=frame,
        x=(cx - w / 2.0) * width,
        y=(cy - h / 2.0) * height,
        w=w * width,
        h=h * height,
        score=score,
        landmarks=landmarks,
    )


def _angle_source() -> Source:
    """An unsaved angle source; ``_cluster_source`` only reads its id and key."""

    return Source(
        id=new_uuid7(),
        episode_id=new_uuid7(),
        kind="angle",
        key="angle0",
        path="angle0.mp4",
    )


def _tracklet(index: int, timestamps: Sequence[float], *, cx: float = 0.5) -> _Tracklet:
    """A tracklet with one identical detection per timestamp."""

    return _Tracklet(
        index=index,
        detections=[
            _NormalisedDetection(
                ts=timestamp,
                cx=cx,
                cy=0.4,
                w=0.2,
                h=0.2,
                score=0.9,
                frame_width=160,
                frame_height=120,
                landmarks=None,
            )
            for timestamp in timestamps
        ],
    )


def _track_ref(
    *,
    track_id: UUID | None = None,
    source_id: UUID | None = None,
    start_s: float = 0.0,
    end_s: float = 1.0,
) -> _TrackRef:
    """A plain face-track snapshot for fusion tests."""

    return _TrackRef(
        id=track_id or new_uuid7(),
        source_id=source_id or new_uuid7(),
        start_s=start_s,
        end_s=end_s,
        cx=0.5,
        cy=0.4,
        w=0.2,
        h=0.2,
        quality=0.9,
    )


def _speaker_turn(start_s: float = 0.0, end_s: float = 1.0) -> SpeakerTurn:
    """An unsaved turn; fusion only reads its interval and fields."""

    return SpeakerTurn(
        episode_id=new_uuid7(),
        cluster="S0",
        start_s=start_s,
        end_s=end_s,
        origin="model",
        confidence=1.0,
    )


async def _stored_turn(uow: UnitOfWork, episode: Any, **fields: Any) -> SpeakerTurn:
    """Persist a default 0-1 s turn, with ``fields`` overriding columns."""

    values: dict[str, Any] = {
        "episode_id": episode.id,
        "cluster": "S0",
        "start_s": 0.0,
        "end_s": 1.0,
        "origin": "model",
        "confidence": 1.0,
    }
    values.update(fields)
    return await uow.repo(SpeakerTurnRepository).add(SpeakerTurn(**values))


class FakeVoiceEmbedder:
    name = "fake-voice"
    dimension = 192

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        pass

    async def embed(self, samples: Sequence[np.ndarray]) -> list[list[float]]:
        vector = np.zeros(self.dimension, dtype=np.float32)
        vector[0] = 1.0
        return [vector.tolist() for _ in samples]


class SamplingFaceDetector:
    """One detection per frame, recording which frames were sampled."""

    name = "sampling-face"

    def __init__(self, scores: Sequence[float] | None = None) -> None:
        self.frames: list[Frame] = []
        self._scores = list(scores or [])

    async def detect(self, frames: Sequence[Frame]) -> list[FaceDetection]:
        detections: list[FaceDetection] = []
        for frame in frames:
            self.frames.append(frame)
            index = len(self.frames) - 1
            score = self._scores[index] if index < len(self._scores) else 0.9
            height, width = np.asarray(frame.image).shape[:2]
            detections.append(_detection(frame, width, height, cx=0.5, score=score))
        return detections


class FakeFaceEmbedder:
    name = "fake-face"
    dimension = 512

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        self.batches: list[list[np.ndarray]] = []

    async def embed(self, samples: Sequence[np.ndarray]) -> list[list[float]]:
        batch = list(samples)
        self.batches.append(batch)
        return [np.ones(self.dimension, dtype=np.float32).tolist() for _ in batch]


async def _face_track(
    uow: UnitOfWork,
    episode: Any,
    *,
    start_s: float,
    end_s: float,
    quality: float = 0.7,
    source: Source | None = None,
) -> FaceTrack:
    if source is None:
        source = next(item for item in episode.sources if item.kind == "angle")
    track = await uow.repo(FaceTrackRepository).add(
        FaceTrack(
            episode_id=episode.id,
            source_id=source.id,
            start_s=start_s,
            end_s=end_s,
            cx=0.5,
            cy=0.4,
            w=0.2,
            h=0.2,
            cluster=f"{source.key}:c1",
            quality=quality,
        )
    )
    # Analysis services treat the read boundary as read-only; fixture writes
    # must be committed before they run.
    await uow.commit()
    return track


def _patch_face_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    detector: SamplingFaceDetector,
    embedder: FakeFaceEmbedder,
    *,
    variance: Any = None,
) -> None:
    monkeypatch.setattr(TrackService, "_make_detector", lambda self: detector)
    monkeypatch.setattr(TrackService, "_make_face_embedder", lambda self: embedder)
    apply_settings(monkeypatch, face_embed_backend="fake-face")
    monkeypatch.setattr(
        "app.services.tracks._read_frame",
        lambda _path, _timestamp: np.zeros((120, 160, 3), dtype=np.uint8),
    )
    monkeypatch.setattr(
        "app.services.tracks._face_crop",
        lambda _image, _detection, size=(112, 112): np.full((112, 112, 3), 128, dtype=np.uint8),
    )
    monkeypatch.setattr("app.services.tracks.laplacian_variance", variance or (lambda _crop: 100.0))


class FakeDiarizer:
    name = "fake-diarizer"
    received_speakers: list[int | None] = []
    overlap = False

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        pass

    async def turns(self, _audio: Path, *, speakers: int | None = None) -> list[SpeakerTurnData]:
        FakeDiarizer.received_speakers.append(speakers)
        return [
            SpeakerTurnData(
                cluster="S0",
                start_s=0.1,
                end_s=0.7,
                confidence=0.8,
                overlap=FakeDiarizer.overlap,
            )
        ]


class FakeAsdScorer:
    """Records frame-level calls and returns configured per-track scores."""

    name = "fake-asd"

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        self.calls: list[tuple[UUID, float, float]] = []
        self.frames: dict[tuple[UUID, float], list[float]] = {}

    async def scores(
        self,
        face_tracks: Sequence[FaceTrackData],
        _audio: Path,
        *,
        crops: Sequence[Sequence[np.ndarray]] | None = None,
        samples: np.ndarray | None = None,
    ) -> list[float]:
        return [0.5 for _ in face_tracks]

    async def frame_scores(
        self,
        face_track: FaceTrackData,
        _audio: Path,
        *,
        crops: Sequence[np.ndarray] | None = None,
        samples: np.ndarray | None = None,
    ) -> list[float]:
        self.calls.append((face_track.source_id, face_track.start_s, face_track.end_s))
        return list(self.frames.get((face_track.source_id, face_track.start_s), []))


def _patch_asd_front_end(monkeypatch: pytest.MonkeyPatch, scorer: FakeAsdScorer) -> list[Path]:
    """Stub the scorer and record audio decodes for detect_asd tests."""

    decodes: list[Path] = []

    async def fake_decode(path: Path, *, sample_rate: int) -> np.ndarray:
        assert sample_rate == 16_000
        decodes.append(Path(path))
        return np.zeros(sample_rate, dtype=np.float32)

    monkeypatch.setattr(TrackService, "_make_asd_scorer", lambda _self, _providers: scorer)
    monkeypatch.setattr("app.services.tracks.decode_audio_async", fake_decode)
    return decodes


def _add_backend(registry, key: str, backend: type) -> None:  # type: ignore[no-untyped-def]
    if key not in registry:
        registry.add(key, backend)


def _write_tone_wav(
    path: Path,
    segments: Sequence[tuple[float, float]],
    *,
    duration_s: float = 1.0,
    sample_rate: int = 16_000,
) -> None:
    """Overwrite ``path`` with a tone in ``segments`` and silence elsewhere."""

    time = np.arange(int(duration_s * sample_rate), dtype=np.float32) / sample_rate
    samples = np.zeros_like(time)
    for start_s, end_s in segments:
        mask = (time >= start_s) & (time < end_s)
        samples[mask] = 0.3 * np.sin(2 * np.pi * 440 * time[mask])
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


def _upload_items(source: Path) -> list[UploadItem]:
    return [
        UploadItem(
            filename=f"bundle/{path.relative_to(source).as_posix()}",
            stream=io.BytesIO(path.read_bytes()),
        )
        for path in sorted(source.rglob("*"))
        if path.is_file()
    ]


async def _make_episode(
    uow: UnitOfWork,
    tmp_path: Path,
    *,
    angles: int = 1,
    mics: int = 2,
) -> tuple[Any, Path]:
    datasets = tmp_path / "datasets"
    bundle = make_bundle(datasets / "incoming" / "bundle", angles=angles, mics=mics)
    show = await ShowService(uow).create(f"Analysis {new_uuid7().hex[:8]}")
    season, _count = await SeasonService(uow).create(show.id, "Season 1")
    store = FakeObjectStore()
    episode, _dup = await IngestService(
        uow, datasets_dir=datasets, upload_dir=tmp_path / "uploads", store=store
    ).create_from_upload(show.id, "Analysis Episode", _upload_items(bundle), season_id=season.id)
    return episode, datasets, store


async def _episode_with_sources(
    uow: UnitOfWork,
    specs: Sequence[tuple[str, str, str]],
    store: FakeObjectStore | None = None,
) -> tuple[Any, list[Source], FakeObjectStore]:
    """A light episode+source rows for fully-stubbed pipelines (no ffmpeg).

    ``specs`` is ``(kind, key, path)`` per source. A root ``episode.toml``
    object makes workspace-prefix resolution land on ``datasets`` (matching
    ``_workspace_of`` for the relative paths), and each source path gets a
    dummy bucket object so pinned-source HEAD checks pass; stubbed frame
    reads never decode these bytes.
    """
    store = store or FakeObjectStore()
    show = await ShowService(uow).create(f"Light {new_uuid7().hex}")
    season, _count = await SeasonService(uow).create(show.id, "Season 1")
    episode = await EpisodeService(uow).create(show.id, "Light Episode", season_id=season.id)
    sources = [
        Source(episode_id=episode.id, kind=kind, key=key, path=path) for kind, key, path in specs
    ]
    for source in sources:
        uow.session.add(source)
        store.objects[f"datasets/{source.path}"] = b"fake media bytes"
    await uow.commit()
    store.objects["datasets/episode.toml"] = b'kind = "bundle"\n'
    return episode, sources, store


@pytest.mark.slow
def test_analysis_tasks_are_registered_on_expected_queues() -> None:
    assert TASK_REGISTRY.get("detect_faces").queue == "cpu"
    # CPU-only backends (sherpa provider unset, ONNX CPUExecutionProvider):
    # registered on the cpu queue, no gpu:0 serialization.
    for kind in ("diarize_episode", "embed_voices", "embed_faces"):
        assert TASK_REGISTRY.get(kind).queue == "cpu"
    # The ASD spec queue stays gpu:0; JobService.queue_for routes by
    # asd_device (see tests/test_queue.py routing tests).
    assert TASK_REGISTRY.get("detect_asd").queue == "gpu:0"
    backfill = TASK_REGISTRY.get("backfill_asd_tracks")
    assert backfill.queue == "cpu"
    # Full-episode ASD scoring is long-job class work (see analyze_episode).
    assert TASK_REGISTRY.get("detect_asd").timeout_s == 6 * 3600
    # Scoped companions (R2): program budget is half the others budget,
    # both device-routed unconditionally by JobService.queue_for.
    for kind, timeout_s in (
        ("detect_asd_program", 2 * 3600),
        ("detect_asd_others", 4 * 3600),
    ):
        spec = TASK_REGISTRY.get(kind)
        assert spec.queue == "gpu:0"
        assert spec.timeout_s == timeout_s
        assert spec.max_tries == 1


async def test_detect_faces_clusters_replaces_rows_and_writes_thumbnails(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=2)
    source = next(item for item in episode.sources if item.kind == "angle")
    old = await uow.repo(FaceTrackRepository).add(
        FaceTrack(
            episode_id=episode.id,
            source_id=source.id,
            start_s=0.0,
            end_s=0.0,
            cx=0.5,
            cy=0.5,
            w=0.2,
            h=0.2,
            cluster="old",
            quality=1.0,
        )
    )
    await uow.commit()

    async def fake_sample(
        _path: Path,
        *,
        source_id: UUID | None = None,
        **_kwargs: object,
    ) -> list[Frame]:
        return [
            Frame(
                image=np.zeros((120, 160, 3), dtype=np.uint8),
                timestamp_s=index * 0.2,
                source_id=source_id,
                index=index,
            )
            for index in range(5)
        ]

    monkeypatch.setattr("app.services.tracks.sample_frames_async", fake_sample)
    apply_settings(monkeypatch, face_backend="fake-face")
    with FACE_DETECTORS.thawed():
        _add_backend(FACE_DETECTORS, "fake-face", FakeFaceDetector)
        tracks = await TrackService(uow, datasets_dir=datasets, store=store).detect_faces(
            episode.id
        )

    assert len(tracks) == 2
    assert {track.cluster for track in tracks} == {f"{source.key}:c1", f"{source.key}:c2"}
    assert all(track.id != old.id for track in tracks)
    assert all(0.0 <= track.cx <= 1.0 and 0.0 <= track.w <= 1.0 for track in tracks)
    stored = await uow.repo(FaceTrackRepository).list_for_episode(episode.id)
    assert {track.id for track in stored} == {track.id for track in tracks}
    for track in stored:
        assert track.detections is not None
        assert len(track.detections) >= 2
        timestamps = [entry["ts"] for entry in track.detections]
        assert timestamps == sorted(timestamps)
        for entry in track.detections:
            assert set(entry) == {"ts", "cx", "cy", "w", "h", "score", "landmarks"}

    prefix = workspace_prefix_for(episode.workspace or "")
    for track in tracks:
        key = analysis_key(prefix, f"thumbs/{track.id}.jpg")
        assert store.objects[key]
        assert len(store.objects[key]) > 0


async def test_detect_faces_sampling_and_thumbnails_read_presigned_urls(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Capable store: sampling and thumbnails get fresh URLs; nothing pins."""

    store = PresignableStore()
    episode, sources, _store = await _episode_with_sources(
        uow, [("angle", "cam0", "angles/cam0.mp4")], store=store
    )
    cache = WorkingSetCache(tmp_path / "cache", max_bytes=10 * 1024 * 1024)
    pinned_file = cache.path_for("datasets/angles/cam0.mp4")

    sampled_locators: list[Path | str] = []

    async def fake_sample(
        path: Path | str,
        *,
        source_id: UUID | None = None,
        **_kwargs: object,
    ) -> list[Frame]:
        sampled_locators.append(path)
        return [
            Frame(
                image=np.zeros((120, 160, 3), dtype=np.uint8),
                timestamp_s=index * 0.2,
                source_id=source_id,
                index=index,
            )
            for index in range(5)
        ]

    thumb_locators: list[Path | str] = []

    async def fake_write(video: Path | str, output: Path, **_kwargs: object) -> Path:
        thumb_locators.append(video)
        Path(output).write_bytes(b"\xff\xd8fake-jpeg")
        return Path(output)

    monkeypatch.setattr("app.services.tracks.sample_frames_async", fake_sample)
    monkeypatch.setattr("app.services.tracks.write_thumbnail_async", fake_write)
    apply_settings(monkeypatch, face_backend="fake-face")
    with FACE_DETECTORS.thawed():
        _add_backend(FACE_DETECTORS, "fake-face", FakeFaceDetector)
        tracks = await TrackService(
            uow, datasets_dir=tmp_path / "datasets", store=store, cache=cache
        ).detect_faces(episode.id)

    assert tracks
    expected_url = (
        "https://store.example.test/datasets/angles/cam0.mp4"
        f"?X-Amz-Signature=TESTSIGNATURE&X-Amz-Expires={settings.storage_presigned_url_ttl_s}"
    )
    # Sampling decodes direct from S3: the sampler received the presigned
    # URL string and no master was materialized into the cache.
    assert sampled_locators == [expected_url]
    assert not pinned_file.exists()
    assert thumb_locators == [expected_url] * len(tracks)
    # One mint just before sampling, one fresh mint at thumbnail time.
    assert store.presigned_calls == [
        ("datasets/angles/cam0.mp4", settings.storage_presigned_url_ttl_s),
        ("datasets/angles/cam0.mp4", settings.storage_presigned_url_ttl_s),
    ]
    # Thumbnails landed in the bucket; the bearer URL was never persisted.
    thumbs = {
        key: body
        for key, body in store.objects.items()
        if key.endswith(".jpg") and "/thumbs/" in key
    }
    assert set(thumbs.values()) == {b"\xff\xd8fake-jpeg"}
    assert {track.id for track in tracks} == {
        UUID(key.rsplit("/", 1)[-1].removesuffix(".jpg")) for key in thumbs
    }
    assert all(b"TESTSIGNATURE" not in body for body in store.objects.values())


@pytest.mark.parametrize(
    "case",
    [
        "best-landmarks",
        "co-visible-separate",
        "moving-face",
        "two-frames",
        "simultaneous-apart",
        "gap-merge",
        "documented-statistics",
        "single-detection",
        "lone-detection-dropped",
    ],
)
def test_cluster_source_table(case: str) -> None:
    """One sync table for the pure _cluster_source function (no DB/ffmpeg)."""
    service = object.__new__(TrackService)
    source = _angle_source()

    if case == "best-landmarks":
        frames = [
            Frame(image=np.zeros((100, 200, 3), dtype=np.uint8), timestamp_s=0.0, index=0),
            Frame(image=np.zeros((100, 200, 3), dtype=np.uint8), timestamp_s=1.0, index=1),
        ]
        detections = [
            FaceDetection(
                frame=frames[0],
                x=90,
                y=30,
                w=20,
                h=20,
                score=0.8,
                landmarks=((-10.0, 40.0),) * 5,
            ),
            FaceDetection(
                frame=frames[1],
                x=90,
                y=30,
                w=20,
                h=20,
                score=0.9,
                landmarks=(
                    (240.0, 10.0),
                    (140.0, 10.0),
                    (120.0, 20.0),
                    (110.0, 30.0),
                    (130.0, 30.0),
                ),
            ),
        ]
        drafts = service._cluster_source(source, frames, detections, every_s=1.0)
        assert len(drafts) == 1
        # The higher-score detection wins; pixel points are divided by the
        # frame size and clamped into 0..1.
        assert np.allclose(
            np.asarray(drafts[0].landmarks),
            np.array(
                [
                    [1.0, 0.1],
                    [0.7, 0.1],
                    [0.6, 0.2],
                    [0.55, 0.3],
                    [0.65, 0.3],
                ]
            ),
        )
    elif case == "co-visible-separate":
        every_s = 0.2
        frames = [_sampled_frame(index, every_s=every_s) for index in range(4)]
        # Two faces at almost the same cx in every frame: the same-frame
        # cannot-link must keep them in separate tracklets.
        detections = [
            _face(frame, cx=cx, score=score)
            for frame in frames
            for cx, score in ((0.48, 0.9), (0.52, 0.85))
        ]
        drafts = service._cluster_source(source, frames, detections, every_s=every_s)
        assert len(drafts) == 2
        assert [draft.cluster for draft in drafts] == [
            f"{source.key}:c1",
            f"{source.key}:c2",
        ]
        assert drafts[0].cx == pytest.approx(0.48)
        assert drafts[1].cx == pytest.approx(0.52)
    elif case == "moving-face":
        every_s = 0.2
        frames = [_sampled_frame(index, every_s=every_s) for index in range(6)]
        detections = [_face(frame, cx=0.2 + 0.06 * index) for index, frame in enumerate(frames)]
        drafts = service._cluster_source(source, frames, detections, every_s=every_s)
        assert len(drafts) == 1
        assert drafts[0].start_s == pytest.approx(0.0)
        assert drafts[0].end_s == pytest.approx(1.0)
        assert drafts[0].cx == pytest.approx(0.35)
    elif case == "two-frames":
        frames = [_sampled_frame(0), _sampled_frame(1)]
        detections = [_face(frame, cx=0.5) for frame in frames]
        drafts = service._cluster_source(source, frames, detections, every_s=0.2)
        assert len(drafts) == 1
        assert drafts[0].start_s == pytest.approx(0.0)
        assert drafts[0].end_s == pytest.approx(0.2)
    elif case == "simultaneous-apart":
        frames = [_sampled_frame(0), _sampled_frame(1)]
        # Two detections per frame at the same position: two tracklets whose
        # intervals overlap, so agglomeration must not merge them.
        detections = [_face(frame, cx=0.5) for frame in frames for _ in range(2)]
        drafts = service._cluster_source(source, frames, detections, every_s=0.2)
        assert len(drafts) == 2
        assert [draft.cx for draft in drafts] == pytest.approx([0.5, 0.5])
    elif case == "gap-merge":
        # The 0.6 s gap exceeds 2 x 0.2 s, so these are two tracklets; they
        # never overlap in time, so agglomeration joins them back into one.
        frames = [_sampled_frame(0), _sampled_frame(3)]
        detections = [_face(frame, cx=0.5) for frame in frames]
        drafts = service._cluster_source(source, frames, detections, every_s=0.2)
        assert len(drafts) == 1
        assert drafts[0].start_s == pytest.approx(0.0)
        assert drafts[0].end_s == pytest.approx(0.6)
    elif case == "documented-statistics":
        frames = [
            _sampled_frame(0, width=160, height=120),
            _sampled_frame(1, width=200, height=150),
            _sampled_frame(2, width=180, height=140),
        ]
        detections = [
            _face(
                frames[0],
                cx=0.50,
                cy=0.40,
                w=0.20,
                h=0.20,
                score=0.80,
                landmarks=((80.0, 60.0),) * 5,
            ),
            _face(
                frames[1],
                cx=0.51,
                cy=0.42,
                w=0.22,
                h=0.24,
                score=0.95,
                landmarks=((100.0, 30.0),) * 5,
            ),
            _face(
                frames[2],
                cx=0.52,
                cy=0.41,
                w=0.24,
                h=0.22,
                score=0.90,
                landmarks=((90.0, 70.0),) * 5,
            ),
        ]
        drafts = service._cluster_source(source, frames, detections, every_s=0.2)
        assert len(drafts) == 1
        draft = drafts[0]
        # Box fields are medians over every member detection.
        assert draft.cx == pytest.approx(0.51)
        assert draft.cy == pytest.approx(0.41)
        assert draft.w == pytest.approx(0.22)
        assert draft.h == pytest.approx(0.22)
        # Quality is the maximum score; landmarks and frame size come from
        # the highest-score detection (frame 1 here).
        assert draft.quality == pytest.approx(0.95)
        assert draft.landmarks == [[0.5, 0.2]] * 5
        assert (draft.frame_width, draft.frame_height) == (200, 150)
        # Stored detections keep every member in timestamp order, normalised,
        # with each detection's own landmarks (frame 0: (80, 60) on 160x120).
        assert draft.detections is not None
        assert [entry["ts"] for entry in draft.detections] == pytest.approx([0.0, 0.2, 0.4])
        assert [entry["cx"] for entry in draft.detections] == pytest.approx([0.50, 0.51, 0.52])
        assert [entry["score"] for entry in draft.detections] == pytest.approx([0.80, 0.95, 0.90])
        assert draft.detections[0]["landmarks"] == [[0.5, 0.5]] * 5
        assert draft.detections[1]["landmarks"] == [[0.5, 0.2]] * 5
    elif case == "single-detection":
        frames = [_sampled_frame(0)]
        drafts = service._cluster_source(source, frames, [_face(frames[0], cx=0.5)], every_s=0.2)
        assert len(drafts) == 1
        assert drafts[0].cx == pytest.approx(0.5)
    else:  # lone-detection-dropped
        frames = [_sampled_frame(index) for index in range(3)]
        detections = [
            _face(frames[0], cx=0.5),
            _face(frames[1], cx=0.5),
            _face(frames[0], cx=0.8),
        ]
        drafts = service._cluster_source(source, frames, detections, every_s=0.2)
        assert len(drafts) == 1
        assert drafts[0].cx == pytest.approx(0.5)


def test_agglomerate_keeps_same_frame_faces_apart() -> None:
    # Two faces in one frame: both intervals are [0, 0] and must not merge.
    first = _tracklet(0, [0.0], cx=0.48)
    second = _tracklet(1, [0.0], cx=0.52)

    clusters = _agglomerate([first, second])

    assert len(clusters) == 2


def test_agglomerate_keeps_touching_tracklets_apart() -> None:
    # One tracklet ends where the other starts: both were seen at t=0.2.
    first = _tracklet(0, [0.0, 0.2])
    second = _tracklet(1, [0.2, 0.4])

    clusters = _agglomerate([first, second])

    assert len(clusters) == 2


def test_agglomerate_merges_tracklets_with_a_gap() -> None:
    first = _tracklet(0, [0.0, 0.2])
    second = _tracklet(1, [0.3, 0.4])

    clusters = _agglomerate([first, second])

    assert len(clusters) == 1


@pytest.mark.parametrize(
    ("start_s", "end_s", "expected"),
    [
        (0.0, 10.0, [index * 10.0 / 9 for index in range(10)]),
        (3.0, 3.0, [3.0]),
    ],
)
async def test_embed_faces_samples_at_most_ten_timestamps_by_default(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    start_s: float,
    end_s: float,
    expected: list[float],
) -> None:
    episode, sources, store = await _episode_with_sources(
        uow, [("angle", "cam0", "angles/cam0.mp4")]
    )
    datasets = tmp_path / "datasets"
    track = await _face_track(uow, episode, start_s=start_s, end_s=end_s, source=sources[0])
    detector = SamplingFaceDetector()
    embedder = FakeFaceEmbedder()
    _patch_face_pipeline(monkeypatch, detector, embedder)

    updated = await TrackService(uow, datasets_dir=datasets, store=store).embed_faces(episode.id)

    assert updated == [track.id]
    assert [frame.timestamp_s for frame in detector.frames] == pytest.approx(expected)
    assert len(embedder.batches) == 1
    assert len(embedder.batches[0]) == len(expected)
    assert track.embedding is not None
    assert len(track.embedding) == 512
    assert np.linalg.norm(np.asarray(track.embedding)) == pytest.approx(1.0, abs=1e-5)
    # Provenance: the fake reports no raw width, so the storage width stands.
    assert track.embedding_model == "fake-face"
    assert track.embedding_dim == 512


async def test_embed_faces_skips_low_score_and_blurred_samples(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    episode, sources, store = await _episode_with_sources(
        uow, [("angle", "cam0", "angles/cam0.mp4")]
    )
    datasets = tmp_path / "datasets"
    track = await _face_track(uow, episode, start_s=0.0, end_s=10.0, source=sources[0])
    detector = SamplingFaceDetector(scores=[0.9, 0.9, 0.5, 0.9, 0.9])
    embedder = FakeFaceEmbedder()
    calls = {"count": 0}

    def variance(_crop: np.ndarray) -> float:
        calls["count"] += 1
        return 0.0 if calls["count"] == 2 else 100.0

    _patch_face_pipeline(monkeypatch, detector, embedder, variance=variance)
    apply_settings(monkeypatch, face_blur_min_variance=30.0)
    apply_settings(monkeypatch, face_embed_samples=5)

    updated = await TrackService(uow, datasets_dir=datasets, store=store).embed_faces(episode.id)

    assert updated == [track.id]
    # Five samples: one low score and one blurred crop are dropped.
    assert len(embedder.batches[0]) == 3


async def test_embed_faces_leaves_a_track_without_accepted_samples_empty(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    episode, sources, store = await _episode_with_sources(
        uow, [("angle", "cam0", "angles/cam0.mp4")]
    )
    datasets = tmp_path / "datasets"
    track = await _face_track(uow, episode, start_s=0.0, end_s=10.0, source=sources[0])
    detector = SamplingFaceDetector(scores=[0.2] * 5)
    embedder = FakeFaceEmbedder()
    _patch_face_pipeline(monkeypatch, detector, embedder)
    apply_settings(monkeypatch, face_embed_samples=5)

    updated = await TrackService(uow, datasets_dir=datasets, store=store).embed_faces(episode.id)

    assert updated == []
    assert track.embedding is None
    assert track.embedding_model is None
    assert track.embedding_dim is None
    assert embedder.batches == []


async def test_embed_faces_clears_stale_embedding_when_no_acceptable_sample(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No acceptable sample must not silently reuse a stale embedding/provenance.

    A track may already carry an embedding from a previous run/model. When a
    re-embed finds no acceptable sample, the stale vector is cleared so downstream
    matching/export cannot reuse it.
    """

    episode, sources, store = await _episode_with_sources(
        uow, [("angle", "cam0", "angles/cam0.mp4")]
    )
    datasets = tmp_path / "datasets"
    track = await _face_track(uow, episode, start_s=0.0, end_s=10.0, source=sources[0])
    track.embedding = [0.1] * 512
    track.embedding_model = "old-model"
    track.embedding_dim = 128
    await uow.commit()

    detector = SamplingFaceDetector(scores=[0.2] * 5)
    embedder = FakeFaceEmbedder()
    _patch_face_pipeline(monkeypatch, detector, embedder)
    apply_settings(monkeypatch, face_embed_samples=5)

    updated = await TrackService(uow, datasets_dir=datasets, store=store).embed_faces(episode.id)

    assert updated == []
    row = await uow.repo(FaceTrackRepository).require(track.id)
    assert row.embedding is None
    assert row.embedding_model is None
    assert row.embedding_dim is None
    assert embedder.batches == []


def test_face_sample_quality_is_the_product_of_capped_factors() -> None:
    # Saturated blur (100 >= 30) and size (>= 112 px short side) leave the score.
    assert _face_sample_quality(
        score=0.9, laplacian=100.0, blur_min_variance=30.0, width_px=200.0, height_px=200.0
    ) == pytest.approx(0.9)
    # Half the blur floor halves the factor; a 56 px short side halves it too.
    assert _face_sample_quality(
        score=0.9, laplacian=15.0, blur_min_variance=30.0, width_px=200.0, height_px=200.0
    ) == pytest.approx(0.45)
    assert _face_sample_quality(
        score=0.9, laplacian=100.0, blur_min_variance=30.0, width_px=56.0, height_px=200.0
    ) == pytest.approx(0.45)
    # Oversized inputs stay capped: score 1.5 and huge faces still clamp to 1.
    assert _face_sample_quality(
        score=1.5, laplacian=10_000.0, blur_min_variance=30.0, width_px=2_000.0, height_px=2_000.0
    ) == pytest.approx(1.0)
    # A disabled blur floor (0) must not divide by zero.
    assert _face_sample_quality(
        score=0.8, laplacian=0.0, blur_min_variance=0.0, width_px=200.0, height_px=200.0
    ) == pytest.approx(0.8)
    # Non-finite inputs score nothing rather than poisoning the pool.
    assert (
        _face_sample_quality(
            score=float("nan"),
            laplacian=100.0,
            blur_min_variance=30.0,
            width_px=200.0,
            height_px=200.0,
        )
        == 0.0
    )


def test_pool_face_vectors_weights_by_quality() -> None:
    pooled = _pool_face_vectors(
        [np.array([3.0, 0.0], dtype=np.float32), np.array([0.0, 5.0], dtype=np.float32)],
        [1.0, 1.0 / 3.0],
    )

    # Unit vectors weighted 1 : 1/3, re-normalised.
    assert pooled == pytest.approx([3.0 / math.sqrt(10.0), 1.0 / math.sqrt(10.0)])


def test_pool_face_vectors_trims_the_outlier_of_four() -> None:
    east = np.array([1.0, 0.0], dtype=np.float32)
    west = np.array([-1.0, 0.0], dtype=np.float32)

    pooled = _pool_face_vectors([east, east, east, west], [1.0, 1.0, 1.0, 1.0])

    assert pooled == pytest.approx([1.0, 0.0])


def test_pool_face_vectors_falls_back_when_all_qualities_are_zero() -> None:
    pooled = _pool_face_vectors(
        [np.array([1.0, 0.0], dtype=np.float32), np.array([0.0, 1.0], dtype=np.float32)],
        [0.0, 0.0],
    )

    assert pooled == pytest.approx([1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)])


def test_pool_face_vectors_rejects_misaligned_inputs() -> None:
    with pytest.raises(ValueError, match="aligned"):
        _pool_face_vectors([np.ones(2, dtype=np.float32)], [1.0, 1.0])


async def test_embed_faces_pools_by_quality_and_stores_provenance(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    episode, sources, store = await _episode_with_sources(
        uow, [("angle", "cam0", "angles/cam0.mp4")]
    )
    datasets = tmp_path / "datasets"
    track = await _face_track(uow, episode, start_s=0.0, end_s=1.0, source=sources[0])
    detector = SamplingFaceDetector(scores=[1.0, 0.8])

    class BasisEmbedder(FakeFaceEmbedder):
        async def embed(self, samples: Sequence[np.ndarray]) -> list[list[float]]:
            batch = list(samples)
            self.batches.append(batch)
            vectors = []
            for index in range(len(batch)):
                vector = np.zeros(self.dimension, dtype=np.float32)
                vector[index] = 1.0
                vectors.append(vector.tolist())
            return vectors

    embedder = BasisEmbedder()
    # Raw width before padding, as a real SFace-like backend would report.
    embedder.output_dimension = 128  # type: ignore[attr-defined]
    _patch_face_pipeline(monkeypatch, detector, embedder)
    apply_settings(monkeypatch, face_embed_samples=2)

    updated = await TrackService(uow, datasets_dir=datasets, store=store).embed_faces(episode.id)

    assert updated == [track.id]
    assert len(embedder.batches[0]) == 2
    # Scores 1.0 vs 0.8 (same size/blur factors) weight the basis vectors.
    assert track.embedding is not None
    assert track.embedding[0] == pytest.approx(1.0 / math.sqrt(1.64))
    assert track.embedding[1] == pytest.approx(0.8 / math.sqrt(1.64))
    assert track.embedding[2:] == pytest.approx([0.0] * 510)
    assert track.embedding_model == "fake-face"
    assert track.embedding_dim == 128


async def test_embed_faces_requires_face_identity(
    uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    apply_settings(monkeypatch, face_embed_backend=None)

    with pytest.raises(InvalidOperationError) as raised:
        await TrackService(uow, store=FakeObjectStore()).embed_faces(new_uuid7())

    assert raised.value.status_code == 422


async def test_detect_faces_inference_runs_without_an_open_transaction(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=2)
    observed: list[bool] = []

    class ProbingDetector(FakeFaceDetector):
        async def detect(self, frames: Sequence[Frame]) -> list[FaceDetection]:
            observed.append(uow.session.in_transaction())
            return await super().detect(frames)

    async def fake_sample(
        _path: Path,
        *,
        source_id: UUID | None = None,
        **_kwargs: object,
    ) -> list[Frame]:
        return [
            Frame(
                image=np.zeros((120, 160, 3), dtype=np.uint8),
                timestamp_s=index * 0.2,
                source_id=source_id,
                index=index,
            )
            for index in range(5)
        ]

    monkeypatch.setattr("app.services.tracks.sample_frames_async", fake_sample)
    monkeypatch.setattr(TrackService, "_make_detector", lambda _self: ProbingDetector())

    await TrackService(uow, datasets_dir=datasets, store=store).detect_faces(episode.id)

    assert observed
    assert not any(observed)


@pytest.mark.parametrize("with_track", [True, False])
async def test_embed_faces_inference_runs_without_an_open_transaction(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    with_track: bool,
) -> None:
    episode, sources, store = await _episode_with_sources(
        uow, [("angle", "cam0", "angles/cam0.mp4")]
    )
    datasets = tmp_path / "datasets"
    track = None
    if with_track:
        track = await _face_track(uow, episode, start_s=0.0, end_s=1.0, source=sources[0])
    constructed: list[bool] = []
    observed: list[bool] = []

    class ProbingEmbedder(FakeFaceEmbedder):
        def __init__(self, *args: object, **kwargs: object) -> None:
            # Building the embedder loads ONNX models; it must not happen while
            # the read transaction is still open.
            constructed.append(uow.session.in_transaction())
            super().__init__(*args, **kwargs)

        async def embed(self, samples: Sequence[np.ndarray]) -> list[list[float]]:
            observed.append(uow.session.in_transaction())
            return await super().embed(samples)

    _patch_face_pipeline(monkeypatch, SamplingFaceDetector(), FakeFaceEmbedder())
    monkeypatch.setattr(TrackService, "_make_face_embedder", lambda _self: ProbingEmbedder())

    updated = await TrackService(uow, datasets_dir=datasets, store=store).embed_faces(episode.id)

    if not with_track:
        # Folded in: no tracks still closes the read phase cleanly.
        assert updated == []
        assert not uow.session.in_transaction()
        return
    assert track is not None
    assert updated == [track.id]
    assert constructed == [False]
    assert observed
    assert not any(observed)
    stored = await uow.repo(FaceTrackRepository).require(track.id)
    assert stored.embedding is not None


async def _analyze_episode(uow: UnitOfWork) -> Any:
    """An episode with one angle source but no media, for stubbed pipelines."""

    show = await ShowService(uow).create(f"Analyze {new_uuid7().hex[:8]}")
    season, _count = await SeasonService(uow).create(show.id, "Season 1")
    episode = await EpisodeService(uow).create(show.id, "Analyze Episode", season_id=season.id)
    uow.session.add(Source(episode_id=episode.id, kind="angle", key="cam0", path="cam0.mp4"))
    await uow.commit()
    return episode


@pytest.mark.parametrize("case", ["present", "missing-artifact", "disabled"])
async def test_chain_face_identity_gate_table(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """Chain creation resolves embed_faces from identity availability.

    Migrated from the analyze() gate table: the error/redacted cases are now
    task-level best-effort tests in tests/test_queue.py (the chain keeps
    going and the root message carries the redacted suffix).
    """

    from app.services.jobs import JobService
    from tests.fakes import FakeJobQueue

    episode = await _analyze_episode(uow)
    model = tmp_path / "sface.onnx"
    model.write_bytes(b"fake model")
    expect_embed = True
    if case == "missing-artifact":
        apply_settings(monkeypatch, face_embed_backend="sface")
        apply_settings(monkeypatch, face_embed_model_path=tmp_path / "absent.onnx")
        expect_embed = False
    elif case == "disabled":
        apply_settings(monkeypatch, face_embed_backend=None)
        apply_settings(monkeypatch, face_embed_model_path=model)
        expect_embed = False
    else:  # present
        apply_settings(monkeypatch, face_embed_backend="sface")
        apply_settings(monkeypatch, face_embed_model_path=model)

    root = await JobService(uow).create_analysis_chain(FakeJobQueue(), episode.id)

    stages = root.params["chain_stages"]
    assert ("embed_faces" in stages) is expect_embed
    # The identity gate never blocks the rest of the chain.
    assert "detect_faces" in stages
    assert "diarize_episode" in stages
    assert "embed_voices" in stages


@pytest.mark.parametrize("configured", [True, False])
async def test_chain_resolves_include_asd_from_settings(
    uow: UnitOfWork,
    monkeypatch: pytest.MonkeyPatch,
    configured: bool,
) -> None:
    from app.services.jobs import JobService
    from tests.fakes import FakeJobQueue

    episode = await _analyze_episode(uow)
    apply_settings(monkeypatch, include_asd=configured)
    apply_settings(monkeypatch, face_embed_backend=None)

    root = await JobService(uow).create_analysis_chain(FakeJobQueue(), episode.id)

    stages = root.params["chain_stages"]
    assert root.params["include_asd"] is configured
    assert ("detect_asd_program" in stages) is configured
    assert ("detect_asd_others" in stages) is configured


async def test_chain_explicit_false_skips_asd_without_clearing(
    uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.services.jobs import JobService
    from tests.fakes import FakeJobQueue

    episode = await _analyze_episode(uow)
    apply_settings(monkeypatch, include_asd=True)
    apply_settings(monkeypatch, face_embed_backend=None)
    turn = await _stored_turn(uow, episode, asd_score=0.5)
    await uow.commit()

    root = await JobService(uow).create_analysis_chain(
        FakeJobQueue(), episode.id, include_asd=False
    )

    assert "detect_asd_program" not in root.params["chain_stages"]
    assert "detect_asd_others" not in root.params["chain_stages"]
    stored = await uow.repo(SpeakerTurnRepository).require(turn.id)
    assert stored.asd_score == pytest.approx(0.5)


async def test_program_asd_failure_records_payload_and_clears_stale_scores(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Program-scope failure (the chain's best-effort ASD stage) records the
    redacted error payload and clears stale turn scores before re-raising.

    Migrated from the analyze()-level test: analyze() is deleted and the
    program pass owns this duty (Task 2); the chain task hook only advances.
    """

    episode, sources, store = await _episode_with_sources(
        uow, [("angle", "cam0", "angles/cam0.mp4")]
    )
    datasets = tmp_path / "datasets"
    angle = sources[0]
    track = await _face_track(uow, episode, start_s=0.0, end_s=1.0, source=angle)
    turn = await _stored_turn(uow, episode, asd_score=0.7, face_track_id=track.id)
    await uow.commit()
    leak = datasets / "models" / "asd.onnx"

    async def failing_score(_self: TrackService, **_kwargs: object) -> None:
        raise RuntimeError(f"cannot load ASD model {leak}")

    from app.services.track_asd import TrackAsd

    monkeypatch.setattr(TrackAsd, "_score_asd_scope", failing_score)
    with pytest.raises(RuntimeError, match="cannot load ASD model"):
        await TrackService(uow, datasets_dir=datasets, store=store).detect_asd(
            episode.id, scope="program"
        )

    payload = _asd_payload(store, angle)
    assert payload == {
        "error": {"type": "RuntimeError", "message": "cannot load ASD model <path>"},
        "scores": [],
        "tracks": [],
    }
    assert str(tmp_path) not in json.dumps(payload)
    stored = await uow.repo(SpeakerTurnRepository).require(turn.id)
    assert stored.asd_score is None
    assert stored.face_track_id is None


class MintRaisingStore(PresignableStore):
    """Presign-capable store whose mint always raises StorageError."""

    async def presigned_get_url(self, key: str, *, expires_s: int) -> str:
        raise StorageError("mint failed https://store.example.test/x?X-Amz-Signature=SECRET")


class MintThenRaiseStore(PresignableStore):
    """Mints once (sampling), then raises at thumbnail time."""

    def __init__(self) -> None:
        super().__init__()
        self.mints = 0

    async def presigned_get_url(self, key: str, *, expires_s: int) -> str:
        self.mints += 1
        if self.mints > 1:
            raise StorageError("mint failed https://store.example.test/x?X-Amz-Signature=SECRET")
        return await super().presigned_get_url(key, expires_s=expires_s)


async def _detect_faces_with_fakes(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    store: FakeObjectStore,
) -> tuple[list[Any], list[Any], list[Any]]:
    episode, _sources, _store = await _episode_with_sources(
        uow, [("angle", "cam0", "angles/cam0.mp4")], store=store
    )
    cache = WorkingSetCache(tmp_path / "cache", max_bytes=10 * 1024 * 1024)
    sampled_locators: list[Any] = []
    thumb_locators: list[Any] = []

    async def fake_sample(
        path: Any,
        *,
        source_id: UUID | None = None,
        **_kwargs: object,
    ) -> list[Frame]:
        sampled_locators.append(path)
        return [
            Frame(
                image=np.zeros((120, 160, 3), dtype=np.uint8),
                timestamp_s=index * 0.2,
                source_id=source_id,
                index=index,
            )
            for index in range(5)
        ]

    async def fake_write(video: Any, output: Path, **_kwargs: object) -> Path:
        thumb_locators.append(video)
        Path(output).write_bytes(b"\xff\xd8fake-jpeg")
        return Path(output)

    monkeypatch.setattr("app.services.tracks.sample_frames_async", fake_sample)
    monkeypatch.setattr("app.services.tracks.write_thumbnail_async", fake_write)
    apply_settings(monkeypatch, face_backend="fake-face")
    with FACE_DETECTORS.thawed():
        _add_backend(FACE_DETECTORS, "fake-face", FakeFaceDetector)
        tracks = await TrackService(
            uow, datasets_dir=tmp_path / "datasets", store=store, cache=cache
        ).detect_faces(episode.id)
    return tracks, sampled_locators, thumb_locators


async def test_detect_faces_mint_failure_falls_back_to_pin(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mint raising StorageError: sampling pins on demand and completes."""

    tracks, sampled, thumbs = await _detect_faces_with_fakes(
        uow, tmp_path, monkeypatch, MintRaisingStore()
    )

    assert tracks
    assert sampled and all(isinstance(item, Path) for item in sampled)
    assert all(item.exists() for item in sampled)
    assert thumbs and all(isinstance(item, Path) for item in thumbs)


async def test_thumbnail_omission_logs_warning_without_url(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """No locator at thumbnail time: warn (source key only), never the URL."""

    store = MintThenRaiseStore()
    # Importing app.main runs uvicorn logging config, which disables
    # pre-existing loggers; restore the tracks logger so caplog sees it.
    logging.getLogger("dossier.tracks").disabled = False
    with caplog.at_level(logging.WARNING, logger="dossier.tracks"):
        tracks, _sampled, thumbs = await _detect_faces_with_fakes(uow, tmp_path, monkeypatch, store)
    assert store.mints == 2

    assert tracks
    assert thumbs == []
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert any("cam0" in r.getMessage() for r in warnings), repr(caplog.text) + repr(
        [r.getMessage() for r in caplog.records]
    )
    for record in warnings:
        message = record.getMessage()
        assert "http" not in message
        assert "SECRET" not in message
        assert "X-Amz-Signature" not in message


async def test_thumbnail_write_failure_does_not_leak_presigned_url(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Thumbnail write failure must not log presigned URL/query (bearer credential)."""
    from app.media.thumbnails import ThumbnailError

    store = PresignableStore()
    episode, _sources, _store = await _episode_with_sources(
        uow, [("angle", "cam0", "angles/cam0.mp4")], store=store
    )
    cache = WorkingSetCache(tmp_path / "cache", max_bytes=10 * 1024 * 1024)
    sentinel = "SENTINEL_QUERY_SECRET=leaked"

    async def fake_sample(
        path: Any,
        *,
        source_id: UUID | None = None,
        **_kwargs: object,
    ) -> list[Frame]:
        return [
            Frame(
                image=np.zeros((120, 160, 3), dtype=np.uint8),
                timestamp_s=index * 0.2,
                source_id=source_id,
                index=index,
            )
            for index in range(5)
        ]

    async def fake_write(video: Any, output: Path, **_kwargs: object) -> Path:
        raise ThumbnailError(f"ffmpeg failed for https://store.example.test/x?{sentinel}")

    monkeypatch.setattr("app.services.tracks.sample_frames_async", fake_sample)
    monkeypatch.setattr("app.services.tracks.write_thumbnail_async", fake_write)
    apply_settings(monkeypatch, face_backend="fake-face")
    logging.getLogger("dossier.tracks").disabled = False
    with FACE_DETECTORS.thawed():
        _add_backend(FACE_DETECTORS, "fake-face", FakeFaceDetector)
        with caplog.at_level(logging.WARNING, logger="dossier.tracks"):
            tracks = await TrackService(
                uow, datasets_dir=tmp_path / "datasets", store=store, cache=cache
            ).detect_faces(episode.id)

    assert tracks  # detection still useful without thumbnail
    warnings = [
        r for r in caplog.records if "could not write thumbnail for track" in r.getMessage()
    ]
    assert warnings
    assert all(r.exc_info is None or r.exc_info == (None, None, None) for r in warnings)
    assert sentinel not in caplog.text
    assert "X-Amz-Signature" not in caplog.text
    assert "store.example.test/x?" not in caplog.text
    for record in warnings:
        assert "ThumbnailError" in record.getMessage()
        assert str(record.args[0])  # track id present


@pytest.mark.parametrize("case", ["cleanup-fails", "payload-write-fails"])
async def test_program_asd_failure_log_cases(
    uow: UnitOfWork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Log redaction cases through the program-scope failure recording.

    Migrated from the analyze()-level test (no private call): the program
    pass invokes the same _record_asd_failure cleanup before re-raising.
    """
    episode, sources, store = await _episode_with_sources(
        uow, [("angle", "cam0", "angles/cam0.mp4")]
    )
    datasets = tmp_path / "datasets"
    turn = await _stored_turn(uow, episode, asd_score=0.7)
    turn_id = turn.id
    await uow.commit()

    async def failing_score(_self: TrackService, **_kwargs: object) -> None:
        raise RuntimeError("bad artifact")

    from app.services.track_asd import TrackAsd

    monkeypatch.setattr(TrackAsd, "_score_asd_scope", failing_score)
    warnings: list[str] = []
    monkeypatch.setattr(
        "app.services.tracks.logger.warning",
        lambda message, *args, **_kwargs: warnings.append(message % args),
    )
    leak = tmp_path / "datasets" / "episode" / "analysis" / "asd.json"

    if case == "cleanup-fails":

        async def failing_list(_self: SpeakerTurnRepository, _episode_id: UUID) -> list[Any]:
            raise RuntimeError(f"database is gone at {leak}")

        monkeypatch.setattr(SpeakerTurnRepository, "list_for_episode", failing_list)

        async def failing_rollback() -> None:
            raise RuntimeError(f"session reset failed at {leak}")

        monkeypatch.setattr(uow, "rollback_if_idle", failing_rollback)
    else:  # payload-write-fails

        async def failing_put(*_args: Any, **_kwargs: Any) -> Any:
            raise OSError(f"cannot write {leak}")

        monkeypatch.setattr(store, "put_stream", failing_put)

    with pytest.raises(RuntimeError, match="bad artifact"):
        await TrackService(uow, datasets_dir=datasets, store=store).detect_asd(
            episode.id, scope="program"
        )

    # The original ASD error is never replaced by a cleanup/logging failure.
    assert all(str(tmp_path) not in warning for warning in warnings)
    assert all("Traceback" not in warning for warning in warnings)
    stored = await uow.repo(SpeakerTurnRepository).require(turn_id)
    if case == "cleanup-fails":
        stale = [warning for warning in warnings if "stale ASD scores" in warning]
        assert stale
        assert any("<path>" in warning for warning in stale)
        reset = [warning for warning in warnings if "reset the session" in warning]
        assert reset
        assert any("<path>" in warning for warning in reset)
        assert stored.asd_score == pytest.approx(0.7)
    else:
        payload_warnings = [w for w in warnings if "ASD error payload" in w]
        assert payload_warnings
        assert any("cannot write <path>" in warning for warning in payload_warnings)
        # The stale-score cleanup still ran despite the payload failure.
        assert stored.asd_score is None


async def test_chain_refreshes_resolution_after_embed_voices_before_asd(
    uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B1 at chain level: embed_voices task refreshes before ASD runs.

    Regression: inside the deleted analyze() the only refresh used to run
    after the ASD tail, so voiceprint-tier attribution waited for the whole
    ASD pass, unlike the standalone embed_voices task which refreshes right
    after embedding. The chain makes publication-before-ASD structural: the
    embed_voices task body refreshes, only then does its epilogue advance
    create the detect_asd_program stage, and the ASD task observes the
    already-materialised mic/voiceprint attribution when entered.
    """
    from contextlib import asynccontextmanager

    from app.queue import tasks as task_module
    from app.repositories.job import JobRepository
    from app.services.jobs import JobService
    from tests.fakes import FakeJobQueue

    episode, _sources, store = await _episode_with_sources(
        uow, [("angle", "cam0", "angles/cam0.mp4")]
    )
    ada = await PersonService(uow).create(episode.show_id, "Ada")
    ben = await PersonService(uow).create(episode.show_id, "Ben")

    def vector(*coords: float) -> list[float]:
        values = [0.0] * 192
        for index, value in enumerate(coords):
            values[index] = value
        return values

    uow.session.add_all(
        [
            Voiceprint(person_id=ada.id, model="eres2net", embedding=vector(1.0), quality=1.0),
            Voiceprint(person_id=ben.id, model="eres2net", embedding=vector(0.0, 1.0), quality=1.0),
        ]
    )
    # _episode_with_sources lands workspace resolution on the datasets root.
    store.objects[analysis_key("datasets", "voiceprints.json")] = json.dumps(
        [
            {
                "cluster": "S0",
                "model": "eres2net",
                "windows": [
                    {
                        "start_s": 20.0,
                        "end_s": 24.0,
                        "quality": 1.0,
                        "vector": vector(1.0),
                    }
                ],
            }
        ]
    ).encode()
    await _stored_turn(uow, episode, cluster="mic:ada", start_s=0.0, end_s=10.0)
    await _stored_turn(uow, episode, cluster="S0", start_s=20.0, end_s=28.0)
    uow.session.add(
        PersonMatch(episode_id=episode.id, cluster="mic:ada", person_id=ada.id, confirmed=True)
    )
    await uow.commit()

    order: list[str] = []
    at_asd_entry: dict[str, tuple[UUID | None, str | None]] = {}
    evidence_kinds_at_asd_entry: dict[str, list[str]] = {}

    async def fake_voices(
        _self: TrackService, _episode_id: UUID, progress: Any = None
    ) -> list[Any]:
        order.append("embed_voices")
        return []

    monkeypatch.setattr(TrackService, "embed_voices", fake_voices)

    original_refresh = TrackService.refresh_speaker_resolution

    async def recording_refresh(self: TrackService, episode_id: UUID) -> None:
        order.append("refresh")
        await original_refresh(self, episode_id)

    monkeypatch.setattr(TrackService, "refresh_speaker_resolution", recording_refresh)

    async def recording_asd(
        self: TrackService,
        episode_id: UUID,
        progress: Any = None,
        scope: str = "all",
    ) -> list[dict[str, Any]]:
        order.append("detect_asd")
        # Snapshot what an observer sees the moment ASD starts: the
        # embed_voices task refresh must already have materialised both tiers.
        turns_now = await self._uow.repo(SpeakerTurnRepository).list_for_episode(episode_id)
        at_asd_entry.update(
            {turn.cluster: (turn.resolved_person_id, turn.resolution_kind) for turn in turns_now}
        )
        evidence = await self._uow.repo(TurnSpeakerEvidenceRepository).list_for_episode(episode_id)
        for row in evidence:
            turn_id = row.turn_id
            cluster = next(t.cluster for t in turns_now if t.id == turn_id)
            evidence_kinds_at_asd_entry.setdefault(cluster, []).append(row.kind)
        return []

    monkeypatch.setattr(TrackService, "detect_asd", recording_asd)

    queue = FakeJobQueue()
    monkeypatch.setattr(task_module, "JobQueue", lambda _pool: queue)
    monkeypatch.setattr(
        task_module, "TrackService", lambda task_uow: TrackService(task_uow, store=store)
    )

    @asynccontextmanager
    async def fake_open_uow() -> AsyncIterator[UnitOfWork]:
        yield uow

    monkeypatch.setattr(task_module, "open_uow", fake_open_uow)

    service = JobService(uow)
    root = await service.create_analysis_chain(queue, episode.id)
    # Walk the stages before embed_voices at the row level (their service
    # work is irrelevant here); embed_voices itself runs as its real task.
    for kind in list(root.params["chain_stages"]):
        if kind == "embed_voices":
            break
        rows = await uow.repo(JobRepository).by_chain(root.id)
        stage = next(row for row in rows if row.kind == kind)
        assert await service.mark_running(stage.id)
        assert await service.mark_succeeded(stage.id)
        await uow.session.refresh(stage)
        root = await service.advance_chain(queue, root=root, finished=stage)
    rows = await uow.repo(JobRepository).by_chain(root.id)
    by_kind = {row.kind: row for row in rows}
    voices_stage = by_kind["embed_voices"]

    await task_module.embed_voices(
        {"job_id": str(voices_stage.id), "redis": object()},
        str(episode.id),
        chain_job_id=str(root.id),
    )

    # The task-body refresh ran between embed_voices work and the advance
    # epilogue that created the program stage.
    assert order == ["embed_voices", "refresh"]
    rows = await uow.repo(JobRepository).by_chain(root.id)
    by_kind = {row.kind: row for row in rows}
    program_stage = by_kind["detect_asd_program"]
    assert program_stage.status == "queued"

    await task_module.detect_asd_program(
        {"job_id": str(program_stage.id), "redis": object()},
        str(episode.id),
        chain_job_id=str(root.id),
    )

    assert order.index("refresh") < order.index("detect_asd")
    assert at_asd_entry == {
        "mic:ada": (ada.id, "mic"),
        "S0": (ada.id, "voiceprint"),
    }
    assert evidence_kinds_at_asd_entry == {
        "mic:ada": ["mic"],
        "S0": ["voiceprint"],
    }
    # The chain advanced past the program stage to the others tail.
    rows = await uow.repo(JobRepository).by_chain(root.id)
    assert "detect_asd_others" in {row.kind for row in rows}


async def test_energy_vad_diarization_makes_one_turn_per_mic(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=2)
    mic_keys = sorted(source.key for source in episode.sources if source.kind == "mic")
    await uow.repo(SpeakerTurnRepository).add(
        SpeakerTurn(
            episode_id=episode.id,
            cluster="stale",
            start_s=0.0,
            end_s=0.1,
            origin="model",
            confidence=1.0,
        )
    )
    await uow.commit()

    turns = await TrackService(uow, datasets_dir=datasets, store=store).diarize(episode.id)

    assert {turn.cluster for turn in turns} == {f"mic:{key}" for key in mic_keys}
    assert all(turn.origin == "model" for turn in turns)
    assert all(0.0 <= turn.start_s <= turn.end_s <= 1.1 for turn in turns)
    # Both mics carry the same continuous tone, so every turn overlaps.
    assert all(turn.overlap is True for turn in turns)
    stored = await uow.repo(SpeakerTurnRepository).list_for_episode(episode.id)
    assert {turn.cluster for turn in stored} == {f"mic:{key}" for key in mic_keys}
    assert all(turn.overlap is True for turn in stored)


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ((0.0, 0.5), (0.2, 0.7), True),
        ((0.0, 0.4), (0.6, 1.0), False),
    ],
)
async def test_diarization_marks_cross_mic_overlap(
    uow: UnitOfWork,
    tmp_path: Path,
    first: tuple[float, float],
    second: tuple[float, float],
    expected: bool,
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=2)
    mics = sorted(
        (source for source in episode.sources if source.kind == "mic"),
        key=lambda source: source.key,
    )
    _write_tone_wav(datasets / mics[0].path, [first])
    _write_tone_wav(datasets / mics[1].path, [second])
    for mic in mics:
        data = (datasets / mic.path).read_bytes()
        store.objects[f"datasets/{mic.path}"] = data
        row = await uow.repository(Source).require(mic.id)
        row.sha256 = hashlib.sha256(data).hexdigest()
    await uow.commit()

    turns = await TrackService(uow, datasets_dir=datasets, store=store).diarize(episode.id)

    assert {turn.cluster for turn in turns} == {f"mic:{source.key}" for source in mics}
    assert all(turn.overlap is expected for turn in turns)


@pytest.mark.parametrize(
    ("first", "second", "clusters", "expected"),
    [
        # Exactly 0.05 s shared is not "more than" the threshold.
        ((0.0, 0.50), (0.45, 0.60), ("mic:a", "mic:b"), False),
        ((0.0, 0.50), (0.44, 0.60), ("mic:a", "mic:b"), True),
        # Same-cluster turns never flag each other.
        ((0.0, 0.50), (0.10, 0.40), ("mic:a", "mic:a"), False),
    ],
)
def test_mark_overlaps_flags_pairs_between_clusters(
    first: tuple[float, float],
    second: tuple[float, float],
    clusters: tuple[str, str],
    expected: bool,
) -> None:
    turns = [
        SpeakerTurnData(cluster=clusters[0], start_s=first[0], end_s=first[1]),
        SpeakerTurnData(cluster=clusters[1], start_s=second[0], end_s=second[1]),
    ]

    marked = _mark_overlaps(turns)

    assert [turn.overlap for turn in marked] == [expected, expected]


@pytest.mark.parametrize("overlap", [False, True])
async def test_diarizer_backend_single_mic_overlap(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    overlap: bool,
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=1)
    FakeDiarizer.received_speakers.clear()
    apply_settings(monkeypatch, diarizer_backend="fake-diarizer")
    monkeypatch.setattr(FakeDiarizer, "overlap", overlap)
    with DIARIZERS.thawed():
        _add_backend(DIARIZERS, "fake-diarizer", FakeDiarizer)
        turns = await TrackService(uow, datasets_dir=datasets, store=store).diarize(episode.id)

    assert [turn.cluster for turn in turns] == ["S0"]
    assert turns[0].confidence == pytest.approx(0.8)
    assert turns[0].origin == "model"
    assert turns[0].overlap is overlap
    # The one mic is the known speaker count handed to the diarizer.
    assert FakeDiarizer.received_speakers == [1]
    stored = await uow.repo(SpeakerTurnRepository).list_for_episode(episode.id)
    assert [turn.overlap for turn in stored] == [overlap]


async def test_deleting_a_face_track_clears_the_turn_link(uow: UnitOfWork, tmp_path: Path) -> None:
    require_ffmpeg()
    episode, _datasets, _store = await _make_episode(uow, tmp_path, angles=1, mics=1)
    track = await _face_track(uow, episode, start_s=0.0, end_s=1.0)
    turn = await _stored_turn(uow, episode, asd_score=0.5, face_track_id=track.id)
    await uow.commit()

    await uow.session.delete(track)
    await uow.commit()
    await uow.session.refresh(turn)

    assert turn.face_track_id is None
    # SET NULL keeps the turn itself.
    assert await uow.repo(SpeakerTurnRepository).require(turn.id) is not None


def _workspace_of(source: Source) -> str:
    parts = source.path.replace("\\", "/").split("/")
    return "/".join(parts[:-2])


def _asd_payload(store: FakeObjectStore, source: Source) -> dict[str, Any]:
    prefix = f"datasets/{_workspace_of(source)}" if _workspace_of(source) else "datasets"
    return json.loads(store.objects[analysis_key(prefix, "asd.json")])


def _write_asd_payload(
    store: FakeObjectStore, source: Source, tracks: Sequence[dict[str, Any]]
) -> str:
    """Write a hand-made ``analysis/asd.json`` object in the episode workspace."""

    prefix = f"datasets/{_workspace_of(source)}" if _workspace_of(source) else "datasets"
    key = analysis_key(prefix, "asd.json")
    store.objects[key] = json.dumps(
        {
            "source_id": str(source.id),
            "fps": 25,
            "tracks": list(tracks),
            "scores": [],
        }
    ).encode("utf-8")
    return key


def _asd_track_data(
    *, start_s: float = 0.0, end_s: float = 1.0, source_id: UUID | None = None
) -> FaceTrackData:
    return FaceTrackData(
        source_id=source_id or new_uuid7(),
        start_s=start_s,
        end_s=end_s,
        cx=0.5,
        cy=0.5,
        w=0.2,
        h=0.2,
    )


def test_target_times_stay_on_the_25_fps_grid() -> None:
    from app.media.crops import _target_times

    times = _target_times(2.0, 3.0, fps=25.0, max_frames=750)

    assert len(times) == 25
    assert times[0] == pytest.approx(2.0)
    assert all(
        later - earlier == pytest.approx(0.04)
        for earlier, later in zip(times, times[1:], strict=False)
    )
    # A zero-length track still gets its one frame, and max_frames caps.
    assert _target_times(1.0, 1.0, fps=25.0, max_frames=750) == [1.0]
    assert len(_target_times(0.0, 2.0, fps=25.0, max_frames=7)) == 7


@pytest.mark.parametrize("source_fps", [30, 15])
def test_track_crops_resamples_decoded_frames_to_25_fps(tmp_path: Path, source_fps: int) -> None:
    require_ffmpeg()
    from app.media.crops import track_crops

    path = make_video(tmp_path / f"clip{source_fps}.mp4", duration=2.0, fps=source_fps)

    crops = track_crops(
        path,
        _asd_track_data(start_s=0.0, end_s=1.0),
        source_fps=float(source_fps),
    )

    # One second of track is 25 frames whatever the source rate: the old
    # one-crop-per-decoded-frame loop returned 30 (or 15) here.
    assert len(crops) == 25
    if source_fps < 25:
        assert any(
            np.array_equal(earlier, later) for earlier, later in zip(crops, crops[1:], strict=False)
        ), "a 15 fps source must duplicate frames onto the 25 fps grid"


def test_track_crop_chunks_match_track_crops_and_cap(tmp_path: Path) -> None:
    require_ffmpeg()
    from app.media.crops import _iter_track_crop_chunks, track_crops

    path = make_video(tmp_path / "clip.mp4", duration=2.0, fps=30)
    track = _asd_track_data(start_s=0.0, end_s=2.0)

    chunks = list(_iter_track_crop_chunks(path, track, source_fps=30.0, chunk_frames=10))
    flat = [crop for _start, chunk in chunks for crop in chunk]
    whole = track_crops(path, track, source_fps=30.0)

    assert len(flat) == len(whole) > 0
    assert all(len(chunk) <= 10 for _start, chunk in chunks)
    assert all(
        np.array_equal(flat_crop, whole_crop)
        for flat_crop, whole_crop in zip(flat, whole, strict=True)
    )
    assert chunks[0][0] == pytest.approx(0.0)
    assert chunks[1][0] == pytest.approx(0.4)
    assert len(track_crops(path, track, source_fps=30.0, max_frames=7)) == 7


# Golden hashes captured from the per-track provider (_iter_track_crop_chunks)
# BEFORE the single-pass cluster refactor, on a 30 fps testsrc2 clip
# (320x240, 4 s, libx264/yuv420p), chunk_frames=10, source_fps=30. Each
# entry is the sha256(crop.tobytes())[:16] sequence for one track in
# target order. The cluster provider must reproduce these bit-for-bit;
# the per-track provider is asserted against them too, so drift in
# either path (shared helpers included) fails loudly.
_GOLDEN_CLUSTER_HASHES = [
    # track 0: start=0.0 end=2.0 cx=0.55 cy=0.45
    [
        "8736fa1be8e1ccdb",
        "dbef590ae4d405ca",
        "bd57ecb34849a54d",
        "c3c1c6710d87ac83",
        "e1bcffb138353a00",
        "36e35f3de4d560df",
        "be99bde7e96edad1",
        "d4a4179e9113259f",
        "58e53e18bb92a90c",
        "7da6cb20e53675b3",
        "ea712a5311df58c5",
        "273191b3524951f9",
        "a569308baab4c709",
        "848f2e5e3397dd76",
        "19536c59693eb4f1",
        "9ddf701e3a88a127",
        "9e486255ecc50e37",
        "ea86700bd6dd1e06",
        "abb9c36c9436cb75",
        "e055b3948c36cc98",
        "e7f09b977f8e862a",
        "cd7a032dff8d9b8b",
        "a222c5f31f3d4416",
        "730a8be8e3c064c3",
        "1766e62b2c28d538",
        "532bb318bcc979b8",
        "c67f0c1ec98dc16e",
        "9427633d3e3182c0",
        "283a123cdd10fb52",
        "508c38934bdb2ab8",
        "009ba7d7f310de23",
        "62c679e93aed4387",
        "02f9ab3a2bd9052e",
        "ad23dc905a921d6a",
        "cea2719e201519a5",
        "ca513dbd6212250f",
        "0b562bee6c5602a9",
        "e59f0201c705bbb6",
        "01e96587febe8d2f",
        "d737f23bc1dea406",
        "785adf251be4ee4b",
        "d27e7f95a42f5718",
        "9a36f7fe4ceb0db3",
        "6b348b2473da3208",
        "fd7d3864d2466e61",
        "8e603d68d5695d9e",
        "caafb096f06b6a7c",
        "847e4de0a112aea3",
        "e11b96ffc082f771",
        "e2afbedb57063bc3",
    ],
    # track 1: start=0.53 end=2.53 cx=0.5 cy=0.4
    [
        "58922521e3d30bc9",
        "7e0d5968f1a10cc7",
        "f1e68cafa8e48878",
        "839ba3532eb98434",
        "d7fb548b85b1f676",
        "148befb94b8a56ae",
        "051f70486a8a83fa",
        "a2e19e9c16d00fc7",
        "be960aba3029a7ef",
        "80b988c7b7b48d88",
        "3350c29330a527e4",
        "930e3a2077b23082",
        "fe508dc91e97466c",
        "9f1a6bf3e33cfda3",
        "6425ad22bcb47e43",
        "ec545799669ec64e",
        "3e310641e205b61b",
        "3f47af31e6f3975d",
        "4be4a562573c1532",
        "ffaee449b0fff34a",
        "9ae8c9a0e49e921a",
        "77fa2a6e8896b8db",
        "0b0ba190d60a7df5",
        "e2ba0adc682809ae",
        "1e885e950fa81f5f",
        "cf91d83a3acbb1c1",
        "60e705952e6ff56d",
        "2383b73bd52fe96a",
        "e7ed7017cf77ee88",
        "baa531a6dfd2e988",
        "6d1753f62d38d357",
        "99ec608c8b8c4d78",
        "5af51ecdfc3fae9b",
        "e0f096133abb7194",
        "ad66f95d507b3f30",
        "fdcd10d93890cf82",
        "1d3b8f9bd6a784f2",
        "894b9126363d592d",
        "48a9f26d46a654f6",
        "b96dbf3c1c24cfa7",
        "cda5fb6a22a9c9b5",
        "c21f42cf0c8dd448",
        "ae271a1b5e8d8197",
        "dc03580796cf9a21",
        "2dde7f2d76bac2bc",
        "06c29a3842a364a1",
        "46308488f67f61f3",
        "628b619a666cb256",
        "6e21223d59c96b2c",
        "2d5c2ddf86cd2929",
    ],
    # track 2: start=1.71 end=3.71 cx=0.6 cy=0.5
    [
        "67caca8b19b3e989",
        "a740289635f05ec2",
        "1c08a90b3dae0614",
        "fdeb20aa18c3e771",
        "7363bff655acb464",
        "d5b2426a70009153",
        "feca0cbf9c383cf3",
        "e81de4dba8c21dde",
        "e6da1c45a9962383",
        "67b843459ae3967b",
        "2fee2043797c8b5e",
        "1a82e6e05e4b528c",
        "01b765654f9bb43b",
        "4e0eaf152833e31d",
        "30381024136e06a7",
        "c42aa7aee88c6561",
        "48c097d8ad100fa0",
        "08503a58eec7d8c4",
        "e97cdd1bda049aa6",
        "394d2c19dad33231",
        "ff1d10189b62520e",
        "3d46223a33611dc1",
        "54e9db497eba6f3b",
        "27a9c4b3838bede6",
        "8741da871b55a234",
        "1331fdb9101f77ab",
        "28d5929aea2e5604",
        "edfeb022919b360c",
        "a89aaff982205b6e",
        "5951e8487cfb4688",
        "28638ddb029c6ea7",
        "deeb8f607cd2faaa",
        "9d088c5a67991d5f",
        "8afbd367287ea237",
        "33dcc239e333be2c",
        "cc53c4280c444968",
        "24619247f3578760",
        "7439e284436b8d93",
        "5718833cadc0d7f3",
        "1cb17837cf093bf6",
        "bb3ef5f55caeb572",
        "df73e5bb52aab3ce",
        "ac3df3816e10c219",
        "2bcecf0848be551f",
        "09a463d5c529adb9",
        "db1d522c182db85e",
        "3c6434ba9beaa91c",
        "abf07111cc493540",
        "a9cf11af3de74706",
        "f1a891c5c161a427",
    ],
]


def _crop_hash(crop: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(crop).tobytes()).hexdigest()[:16]


def _make_testsrc2_video(path: Path, *, fps: int, duration: float) -> Path:
    """A clip whose every frame differs (testsrc centre regions are static)."""

    require_ffmpeg()
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size=320x240:rate={fps}:duration={duration}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
        capture_output=True,
    )
    return path


def _install_capture_counter(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Count VideoCapture opens/reads (decode work) via a delegating wrapper."""

    import cv2

    counts = {"opens": 0, "reads": 0}
    real_capture = cv2.VideoCapture

    class CountingCapture:
        def __init__(self, path: object) -> None:
            counts["opens"] += 1
            self._capture = real_capture(path)  # type: ignore[arg-type]

        def read(self) -> Any:
            counts["reads"] += 1
            return self._capture.read()

        def get(self, *args: Any) -> Any:
            return self._capture.get(*args)

        def set(self, *args: Any) -> Any:
            return self._capture.set(*args)

        def isOpened(self) -> bool:
            return self._capture.isOpened()

        def release(self) -> None:
            self._capture.release()

    monkeypatch.setattr(cv2, "VideoCapture", CountingCapture)
    return counts


def test_cluster_overlapping_tracks_groups_disjoint_and_chain() -> None:
    from app.media.crops import cluster_overlapping_tracks

    a = _asd_track_data(start_s=0.0, end_s=2.0)
    b = _asd_track_data(start_s=1.0, end_s=3.0)
    # Overlaps b only: the chain a-b-c merges into one cluster.
    c = _asd_track_data(start_s=2.5, end_s=4.0)
    # Touches c at the endpoint: no overlap, its own cluster.
    d = _asd_track_data(start_s=4.0, end_s=5.0)
    e = _asd_track_data(start_s=10.0, end_s=11.0)

    assert cluster_overlapping_tracks([c, a, e, d, b]) == [[a, b, c], [d], [e]]
    assert cluster_overlapping_tracks([]) == []


def test_cluster_provider_matches_golden_hashes_and_reduces_decodes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    require_ffmpeg()
    from app.media.crops import _iter_track_crop_chunks, make_track_cluster_provider

    path = _make_testsrc2_video(tmp_path / "golden.mp4", fps=30, duration=4.0)

    def track(start_s: float, end_s: float, cx: float, cy: float) -> FaceTrackData:
        return FaceTrackData(
            source_id=new_uuid7(),
            start_s=start_s,
            end_s=end_s,
            cx=cx,
            cy=cy,
            w=0.25,
            h=0.3,
        )

    tracks = [
        track(0.0, 2.0, 0.55, 0.45),
        track(0.53, 2.53, 0.5, 0.4),
        track(1.71, 3.71, 0.6, 0.5),
    ]
    counts = _install_capture_counter(monkeypatch)

    # The golden fixture itself: the current per-track provider must
    # still produce exactly the pinned hashes.
    for entry, item in zip(_GOLDEN_CLUSTER_HASHES, tracks, strict=True):
        chunks = list(
            _iter_track_crop_chunks(path, item, fps=25.0, chunk_frames=10, source_fps=30.0)
        )
        assert [len(chunk) for _start, chunk in chunks] == [10] * 5
        assert [round(start, 6) for start, _chunk in chunks] == [
            round(item.start_s + 0.4 * index, 6) for index in range(5)
        ]
        assert [_crop_hash(crop) for _s, chunk in chunks for crop in chunk] == entry
    old_counts = dict(counts)

    counts["opens"] = 0
    counts["reads"] = 0
    provider = make_track_cluster_provider(path, source_fps=30.0, chunk_frames=10)
    events = list(provider(tracks))

    for entry, item in zip(_GOLDEN_CLUSTER_HASHES, tracks, strict=True):
        mine = [event for event in events if event.track is item]
        assert mine[-1].crops is None
        assert sum(event.crops is None for event in mine) == 1
        chunks = [(event.start_s, event.crops) for event in mine if event.crops is not None]
        assert [len(chunk) for _start, chunk in chunks] == [10] * 5
        assert [round(start, 6) for start, _chunk in chunks] == [
            round(item.start_s + 0.4 * index, 6) for index in range(5)
        ]
        assert [_crop_hash(crop) for _s, chunk in chunks for crop in chunk] == entry

    # Measured on this fixture: the old provider opens one capture per
    # track and re-decodes overlapping spans; the cluster provider
    # opens one capture and reads each frame of the span once.
    assert old_counts == {"opens": 3, "reads": 181}
    assert counts == {"opens": 1, "reads": 112}


@pytest.mark.parametrize("source_fps", [30, 15])
@pytest.mark.parametrize("tracked", [False, True])
def test_cluster_provider_matches_per_track_provider_resampled_and_tracked(
    tmp_path: Path, source_fps: int, tracked: bool
) -> None:
    require_ffmpeg()
    from app.media.crops import _iter_track_crop_chunks, make_track_cluster_provider

    path = _make_testsrc2_video(tmp_path / f"parity{source_fps}.mp4", fps=source_fps, duration=6.0)
    detections = [
        {
            "ts": 0.4,
            "cx": 0.45,
            "cy": 0.4,
            "w": 0.2,
            "h": 0.2,
            "landmarks": [
                [0.4, 0.35],
                [0.55, 0.35],
                [0.47, 0.5],
                [0.42, 0.6],
                [0.53, 0.6],
            ],
        },
        {"ts": 1.9, "cx": 0.55, "cy": 0.5, "w": 0.22, "h": 0.22, "landmarks": None},
        {
            "ts": 3.3,
            "cx": 0.5,
            "cy": 0.42,
            "w": 0.2,
            "h": 0.2,
            "landmarks": [
                [0.42, 0.37],
                [0.57, 0.37],
                [0.49, 0.52],
                [0.44, 0.62],
                [0.55, 0.62],
            ],
        },
    ]

    def track(start_s: float, end_s: float, cx: float, cy: float) -> FaceTrackData:
        return FaceTrackData(
            source_id=new_uuid7(),
            start_s=start_s,
            end_s=end_s,
            cx=cx,
            cy=cy,
            w=0.25,
            h=0.3,
            detections=detections if tracked else None,
        )

    # Deliberately misaligned starts: seek landing vs sequential decode
    # is where a single-pass provider could drift by one frame.
    tracks = [
        track(0.37, 2.11, 0.5, 0.45),
        track(1.13, 3.71, 0.55, 0.5),
        track(2.71, 5.03, 0.45, 0.4),
    ]
    old: list[tuple[list[tuple[float, int]], list[str]]] = []
    for item in tracks:
        chunks = list(
            _iter_track_crop_chunks(
                path,
                item,
                fps=25.0,
                chunk_frames=7,
                source_fps=float(source_fps),
                tracked_crops=tracked,
                max_detection_gap_s=0.5,
            )
        )
        old.append(
            (
                [(round(start, 6), len(chunk)) for start, chunk in chunks],
                [_crop_hash(crop) for _s, chunk in chunks for crop in chunk],
            )
        )

    provider = make_track_cluster_provider(
        path,
        source_fps=float(source_fps),
        chunk_frames=7,
        tracked_crops=tracked,
        sampling_interval_s=0.5,
    )
    events = list(provider(tracks))
    for (old_info, old_hashes), item in zip(old, tracks, strict=True):
        mine = [event for event in events if event.track is item]
        assert mine[-1].crops is None
        assert sum(event.crops is None for event in mine) == 1
        chunks = [(event.start_s, event.crops) for event in mine if event.crops is not None]
        assert [(round(s, 6), len(ch)) for s, ch in chunks] == old_info
        assert [_crop_hash(crop) for _s, chunk in chunks for crop in chunk] == old_hashes


def test_crop_provider_probes_the_source_fps_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fast unit: fake probe/track_crops, no video file is decoded."""
    from types import SimpleNamespace

    from app.media import crops as crops_module

    path = tmp_path / "clip.mp4"  # never opened: track_crops is stubbed
    probes: list[Path] = []
    seen_fps: list[Any] = []

    def fake_probe(source: Path) -> Any:
        probes.append(Path(source))
        return SimpleNamespace(video=SimpleNamespace(fps=30.0))

    def fake_track_crops(_path: Path, _track: Any, **kwargs: Any) -> list[np.ndarray]:
        seen_fps.append(kwargs.get("source_fps"))
        return []

    monkeypatch.setattr(crops_module, "probe", fake_probe)
    monkeypatch.setattr(crops_module, "track_crops", fake_track_crops)
    provider = crops_module.make_track_crop_provider(path)
    track = _asd_track_data(start_s=0.0, end_s=0.5)

    provider(track)
    provider(track)

    assert probes == [path]
    assert seen_fps == [30.0, 30.0]


def test_tracked_crop_geometry_nearest_within_gap_else_median_box() -> None:
    from app.media.crops import _tracked_crop_geometry, _tracked_detections

    landmarks = [[0.45, 0.45], [0.55, 0.45], [0.5, 0.55], [0.47, 0.65], [0.53, 0.65]]
    # Deliberately unsorted, as stored detections need not be trusted.
    tracked = _tracked_detections(
        [
            {"ts": 4.0, "cx": 0.6, "cy": 0.4, "w": 0.2, "h": 0.2, "landmarks": None},
            {
                "ts": 0.0,
                "cx": 0.2,
                "cy": 0.4,
                "w": 0.2,
                "h": 0.2,
                "landmarks": landmarks,
            },
            {"ts": 2.0, "cx": 0.4, "cy": 0.4, "w": 0.2, "h": 0.2, "landmarks": None},
        ]
    )
    fallback = (0.5, 0.5, 0.2, 0.2)

    # Nearest detection wins, with its landmarks.
    cx, cy, w, h, found = _tracked_crop_geometry(tracked, 0.5, fallback=fallback, max_gap_s=2.0)
    assert (cx, cy, w, h) == (0.2, 0.4, 0.2, 0.2)
    assert found == tuple(tuple(point) for point in landmarks)
    # Equidistant at 3.0 s prefers the earlier detection (2.0 s).
    assert _tracked_crop_geometry(tracked, 3.0, fallback=fallback, max_gap_s=2.0)[:4] == (
        0.4,
        0.4,
        0.2,
        0.2,
    )
    # The gap boundary is inclusive; just past it the median box returns.
    assert _tracked_crop_geometry(tracked, 6.0, fallback=fallback, max_gap_s=2.0)[:4] == (
        0.6,
        0.4,
        0.2,
        0.2,
    )
    assert _tracked_crop_geometry(tracked, 6.01, fallback=fallback, max_gap_s=2.0) == (
        *fallback,
        None,
    )
    # A tighter (sampling-interval) gap rejects the same detections sooner.
    assert _tracked_crop_geometry(tracked, 0.6, fallback=fallback, max_gap_s=0.5) == (
        *fallback,
        None,
    )


def test_tracked_detections_skip_malformed_entries_and_tolerate_none() -> None:
    from app.media.crops import _tracked_crop_geometry, _tracked_detections

    assert _tracked_detections(None) == []
    assert _tracked_detections([]) == []
    malformed: list[Any] = [
        "not-a-detection",
        {"ts": 0.0, "cx": 0.2, "cy": 0.4, "w": 0.2},  # missing h
        {"ts": float("nan"), "cx": 0.2, "cy": 0.4, "w": 0.2, "h": 0.2},
        {"ts": 0.0, "cx": 0.2, "cy": 0.4, "w": 0.0, "h": 0.2},
        {"ts": "0.0", "cx": 0.2, "cy": 0.4, "w": 0.2, "h": 0.2},
        # Bad landmarks degrade this entry to its box, not to nothing.
        {
            "ts": 1.0,
            "cx": 0.3,
            "cy": 0.4,
            "w": 0.2,
            "h": 0.2,
            "landmarks": [[0.1, 0.1], [0.2, 0.2]],
        },
    ]
    tracked = _tracked_detections(malformed)

    assert _tracked_crop_geometry(tracked, 1.0, fallback=(0.5, 0.5, 0.2, 0.2), max_gap_s=2.0) == (
        0.3,
        0.4,
        0.2,
        0.2,
        None,
    )
    # No usable detections at all (the legacy NULL case) is the median box.
    assert _tracked_crop_geometry([], 1.0, fallback=(0.5, 0.5, 0.2, 0.2), max_gap_s=2.0) == (
        0.5,
        0.5,
        0.2,
        0.2,
        None,
    )


def test_track_crops_tracking_gate_table(tmp_path: Path) -> None:
    """Fresh/stale/off/far/provider scenarios share one clip and detection."""
    require_ffmpeg()
    from app.media.crops import make_track_crop_provider, track_crops

    path = make_video(tmp_path / "clip.mp4", duration=8.0, fps=30)
    # Detection dict built once; scenarios vary only ts/gap/flags.
    base = {"cx": 0.25, "cy": 0.5, "w": 0.2, "h": 0.2, "score": 0.9, "landmarks": None}
    track_early = _asd_track_data(start_s=0.0, end_s=1.0)
    track_late = _asd_track_data(start_s=5.0, end_s=6.0)
    plain_early = track_crops(path, track_early, source_fps=30.0)
    plain_late = track_crops(path, track_late, source_fps=30.0)

    # Nearest detection within the gap frames the crop (former L1961).
    tracked = track_crops(
        path,
        track_early,
        source_fps=30.0,
        detections=[{**base, "ts": 0.0}],
        max_detection_gap_s=2.0,
        tracked_crops=True,
    )
    assert len(tracked) == len(plain_early) == 25
    assert not np.array_equal(tracked[0], plain_early[0])

    # A detection far outside the gap leaves median-box crops untouched.
    far = track_crops(
        path,
        track_early,
        source_fps=30.0,
        detections=[{**base, "ts": 100.0}],
        max_detection_gap_s=2.0,
        tracked_crops=True,
    )
    assert all(np.array_equal(a, b) for a, b in zip(far, plain_early, strict=True))

    # Detections threaded on FaceTrackData reach crops through the provider.
    data = FaceTrackData(
        source_id=track_early.source_id,
        start_s=0.0,
        end_s=1.0,
        cx=track_early.cx,
        cy=track_early.cy,
        w=track_early.w,
        h=track_early.h,
        detections=[{**base, "ts": 0.0}],
    )
    provider = make_track_crop_provider(
        path, source_fps=30.0, sampling_interval_s=2.0, tracked_crops=True
    )
    via_provider = provider(data)
    assert len(via_provider) == 25
    assert np.array_equal(via_provider[0], tracked[0])

    # Default (and explicit off): detections present but never used (L2073).
    off_detection = {
        **base,
        "landmarks": [
            [0.2, 0.4],
            [0.3, 0.4],
            [0.25, 0.5],
            [0.22, 0.6],
            [0.28, 0.6],
        ],
    }
    for kwargs in ({}, {"tracked_crops": False}):
        crops = track_crops(
            path, track_early, source_fps=30.0, detections=[off_detection], **kwargs
        )
        assert len(crops) == len(plain_early)
        assert all(np.array_equal(a, b) for a, b in zip(crops, plain_early, strict=True))

    # Fresh at the segment start uses the detection; stale falls back (L2106).
    fresh = track_crops(
        path,
        track_late,
        source_fps=30.0,
        detections=[{**base, "ts": 5.0}],
        tracked_crops=True,
    )
    assert len(fresh) == len(plain_late) == 25
    assert not np.array_equal(fresh[0], plain_late[0])

    stale_direct = track_crops(
        path,
        track_late,
        source_fps=30.0,
        detections=[{**base, "ts": 0.0}],
        max_detection_gap_s=9.0,
        tracked_crops=True,
    )
    assert all(np.array_equal(a, b) for a, b in zip(stale_direct, plain_late, strict=True))

    stale_data = FaceTrackData(
        source_id=track_late.source_id,
        start_s=5.0,
        end_s=6.0,
        cx=track_late.cx,
        cy=track_late.cy,
        w=track_late.w,
        h=track_late.h,
        detections=[{**base, "ts": 0.0}],
    )
    stale_provider = make_track_crop_provider(
        path, source_fps=30.0, sampling_interval_s=9.0, tracked_crops=True
    )
    via_stale_provider = stale_provider(stale_data)
    assert all(np.array_equal(a, b) for a, b in zip(via_stale_provider, plain_late, strict=True))


def test_track_crops_align_on_detection_landmarks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    require_ffmpeg()
    from app.media import crops as crops_module
    from app.media.crops import track_crops

    path = make_video(tmp_path / "clip.mp4", duration=2.0, fps=30)
    calls: list[Any] = []
    real_align = crops_module.align_face

    def counting_align(
        image: np.ndarray,
        landmarks: Sequence[tuple[float, float]],
        size: tuple[int, int] = crops_module.FACE_SIZE,
    ) -> np.ndarray:
        calls.append(landmarks)
        return real_align(image, landmarks, size=size)

    monkeypatch.setattr(crops_module, "align_face", counting_align)
    detection = {
        "ts": 0.0,
        "cx": 0.5,
        "cy": 0.5,
        "w": 0.2,
        "h": 0.2,
        "score": 0.9,
        "landmarks": [
            [0.4, 0.4],
            [0.6, 0.4],
            [0.5, 0.5],
            [0.45, 0.6],
            [0.55, 0.6],
        ],
    }

    crops = track_crops(
        path,
        _asd_track_data(start_s=0.0, end_s=1.0),
        source_fps=30.0,
        detections=[detection],
        tracked_crops=True,
    )

    assert len(crops) == 25
    assert calls
    # Stored landmarks are normalised; alignment receives pixel points.
    assert calls[0][0] == pytest.approx((0.4 * 160, 0.4 * 120))


# Characterization pins for the PyAV-spike decision (task 6): crop reads stay
# on OpenCV VideoCapture, so their boundary behaviour is pinned as-is.


def test_crop_at_beyond_eof_raises_and_negative_time_clamps(
    tmp_path: Path,
) -> None:
    require_ffmpeg()
    pytest.importorskip("cv2")
    from app.media.crops import FACE_SIZE, crop_at

    path = make_video(tmp_path / "clip.mp4", duration=1.0)

    with pytest.raises(RuntimeError, match="could not read a frame"):
        crop_at(path, timestamp_s=999.0, cx=0.5, cy=0.5, w=0.2, h=0.2)

    # A negative timestamp clamps to the first frame instead of failing.
    crop = crop_at(path, timestamp_s=-5.0, cx=0.5, cy=0.5, w=0.2, h=0.2)
    assert crop.shape == (FACE_SIZE[1], FACE_SIZE[0], 3)


def test_track_crops_entirely_beyond_eof_returns_empty(tmp_path: Path) -> None:
    require_ffmpeg()
    pytest.importorskip("cv2")
    from app.media.crops import track_crops

    path = make_video(tmp_path / "clip.mp4", duration=1.0)

    crops = track_crops(
        path,
        _asd_track_data(start_s=999.0, end_s=1000.0),
        source_fps=10.0,
    )

    assert crops == []


def test_crops_unopened_capture_empty_and_crop_at_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import sys
    from types import SimpleNamespace

    class FakeCapture:
        def __init__(self, _path: str) -> None:
            pass

        def isOpened(self) -> bool:
            return False

        def get(self, _prop: int) -> float:
            return 0.0

        def set(self, _prop: int, _value: float) -> bool:
            return True

        def read(self) -> tuple[bool, None]:
            return False, None

        def release(self) -> None:
            pass

    fake_cv2 = SimpleNamespace(
        CAP_PROP_FPS=1,
        CAP_PROP_POS_MSEC=2,
        VideoCapture=FakeCapture,
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    from app.media.crops import crop_at, track_crops

    path = tmp_path / "fake.mp4"
    path.write_bytes(b"not read by the fake")

    with pytest.raises(RuntimeError, match="could not read a frame"):
        crop_at(path, timestamp_s=0.0, cx=0.5, cy=0.5, w=0.2, h=0.2)
    assert (
        track_crops(
            path,
            _asd_track_data(start_s=0.0, end_s=1.0),
            source_fps=10.0,
        )
        == []
    )


class RecordingAsdBackend:
    """A fake ASD backend that records construction and frame calls."""

    instances: list[RecordingAsdBackend] = []

    def __init__(
        self,
        model_path: Path,
        *,
        device: str | None = None,
        crop_provider: Any = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.device = device
        self.crop_provider = crop_provider
        self.calls: list[tuple[UUID, bool]] = []
        RecordingAsdBackend.instances.append(self)

    async def frame_scores(
        self,
        face_track: FaceTrackData,
        _audio: Path,
        *,
        crops: Sequence[np.ndarray] | None = None,
        samples: np.ndarray | None = None,
    ) -> list[float]:
        self.calls.append((face_track.source_id, samples is not None))
        return [0.5]


async def test_detect_asd_builds_one_scorer_and_decodes_once_per_angle(
    uow: UnitOfWork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=2, mics=1)
    angles = sorted(
        (source for source in episode.sources if source.kind == "angle"),
        key=lambda source: source.key,
    )
    for source in angles:
        await _face_track(uow, episode, start_s=0.0, end_s=1.0, source=source)
        await _face_track(uow, episode, start_s=0.0, end_s=1.0, source=source)
    RecordingAsdBackend.instances = []
    decodes: list[Path] = []
    probes: list[Path] = []
    real_probe = probe_async

    def counting_probe(path: Path) -> Any:
        probes.append(Path(path))
        return real_probe(path)

    async def fake_decode(path: Path, *, sample_rate: int) -> np.ndarray:
        decodes.append(Path(path))
        return np.zeros(sample_rate, dtype=np.float32)

    monkeypatch.setattr("app.services.tracks.probe_async", counting_probe)
    monkeypatch.setattr("app.services.tracks.decode_audio_async", fake_decode)
    apply_settings(monkeypatch, asd_device="cuda:3")
    with ASD_BACKENDS.thawed():
        _add_backend(ASD_BACKENDS, "recording-asd", RecordingAsdBackend)
        apply_settings(monkeypatch, asd_backend="recording-asd")
        await TrackService(uow, datasets_dir=datasets, store=store).detect_asd(episode.id)

    # Two angles, but one scorer for the whole call, built with the setting.
    assert len(RecordingAsdBackend.instances) == 1
    scorer = RecordingAsdBackend.instances[0]
    assert scorer.device == "cuda:3"
    # The source fps is probed once per angle, and audio decoded once per
    # angle even though each angle has two tracks.
    assert len(probes) == 2
    assert len(decodes) == 2
    assert decodes[0] != decodes[1]
    assert sorted(source for source, _ in scorer.calls) == sorted(
        source.id for source in angles for _ in range(2)
    )
    assert all(has_samples for _, has_samples in scorer.calls)


async def test_detect_asd_propagates_scorer_failures(
    uow: UnitOfWork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=1)
    angle = next(source for source in episode.sources if source.kind == "angle")
    await _face_track(uow, episode, start_s=0.0, end_s=1.0, source=angle)

    def broken(_self: TrackService, _providers: Any) -> None:
        raise RuntimeError("bad ASD artifact")

    monkeypatch.setattr(TrackService, "_make_asd_scorer", broken)

    with pytest.raises(RuntimeError, match="bad ASD artifact"):
        await TrackService(uow, datasets_dir=datasets, store=store).detect_asd(episode.id)


async def test_detect_asd_scores_every_angle_and_persists_frame_scores(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=2, mics=2)
    angles = sorted(
        (source for source in episode.sources if source.kind == "angle"),
        key=lambda source: source.key,
    )
    first = await _face_track(uow, episode, start_s=0.0, end_s=1.0, source=angles[0])
    second = await _face_track(uow, episode, start_s=0.0, end_s=2.0, source=angles[1])
    scorer = FakeAsdScorer()
    scorer.frames = {
        (angles[0].id, 0.0): [0.1, 0.3],
        (angles[1].id, 0.0): [0.2, 0.4, 0.6],
    }
    _patch_asd_front_end(monkeypatch, scorer)

    entries = await TrackService(uow, datasets_dir=datasets, store=store).detect_asd(episode.id)

    assert [(sid, start) for sid, start, _end in scorer.calls] == [
        (angles[0].id, 0.0),
        (angles[1].id, 0.0),
    ]
    assert all(
        0.0 < end <= duration
        for (_sid, _start, end), duration in zip(scorer.calls, (1.0, 2.0), strict=True)
    )
    assert [entry["track_id"] for entry in entries] == [
        str(first.id),
        str(second.id),
    ]
    assert [entry["score"] for entry in entries] == pytest.approx([0.2, 0.4])
    payload = _asd_payload(store, angles[0])
    assert payload["source_id"] == str(angles[0].id)
    assert payload["fps"] == 25
    assert payload["tracks"] == [
        {
            "source_id": str(angles[0].id),
            "track_id": str(first.id),
            "start_s": 0.0,
            "end_s": 0.08,
            "fps": 25,
            "frame_scores": [0.1, 0.3],
        },
        {
            "source_id": str(angles[1].id),
            "track_id": str(second.id),
            "start_s": 0.0,
            "end_s": 0.12,
            "fps": 25,
            "frame_scores": [0.2, 0.4, 0.6],
        },
    ]
    assert payload["scores"] == entries

    # Folded in (former empty-payload test, now on light rows with no media
    # build): an angle with no tracks, and no angles at all, both persist
    # the empty payload shape.
    episode2, sources2, store2 = await _episode_with_sources(
        uow,
        [("angle", "cam0", "angles/cam0.mp4"), ("mic", "mic0", "mics/mic0.flac")],
    )
    await TrackService(uow, datasets_dir=tmp_path / "datasets2", store=store2).detect_asd(
        episode2.id
    )
    payload2 = _asd_payload(store2, sources2[0])
    assert payload2["scores"] == []
    assert payload2["tracks"] == []
    assert payload2["source_id"] == str(sources2[0].id)

    episode3, sources3, store3 = await _episode_with_sources(
        uow, [("mic", "mic0", "mics/mic0.flac")]
    )
    await TrackService(uow, datasets_dir=tmp_path / "datasets3", store=store3).detect_asd(
        episode3.id
    )
    payload3 = _asd_payload(store3, sources3[0])
    assert payload3["scores"] == []
    assert payload3["tracks"] == []
    assert "source_id" not in payload3


async def test_detect_asd_fuses_max_in_turn_frame_into_speaker_turn(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=2, mics=2)
    angles = sorted(
        (source for source in episode.sources if source.kind == "angle"),
        key=lambda source: source.key,
    )
    program = next(source for source in angles if source.role == "program")
    other = next(source for source in angles if source.id != program.id)

    main_track = await _face_track(uow, episode, start_s=10.0, end_s=13.0, source=program)
    await _face_track(uow, episode, start_s=20.0, end_s=21.0, source=program)
    await _face_track(uow, episode, start_s=10.0, end_s=12.0, source=other)
    apply_settings(monkeypatch, asd_smoothing_frames=1)

    def fake_chunk_provider_factory(_path: Any, **_kwargs: Any) -> Any:
        from app.media.crops import ClusterChunk

        def provider(tracks: Any) -> Iterator[ClusterChunk]:
            for track in tracks:
                count = max(1, round((track.end_s - track.start_s) * 25))
                yield ClusterChunk(
                    track,
                    float(track.start_s),
                    [np.zeros((112, 112), np.uint8)] * count,
                )
                yield ClusterChunk(track, float(track.start_s), None)

        return provider

    monkeypatch.setattr(
        "app.services.tracks.make_track_cluster_provider",
        fake_chunk_provider_factory,
    )
    frames = [0.05] * 76
    frames[0] = 0.1  # t=10.0, the turn start
    frames[49] = 0.7  # t=11.96
    frames[50] = 0.8  # t=12.0, the turn end (inclusive)
    frames[51] = 1.0  # t=12.04, outside
    scorer = FakeAsdScorer()
    scorer.frames = {
        (program.id, 10.0): frames,
        (program.id, 20.0): [0.99] * 26,
        (other.id, 10.0): [1.0] * 51,
    }
    _patch_asd_front_end(monkeypatch, scorer)
    repository = uow.repo(SpeakerTurnRepository)
    inside = await repository.add(
        SpeakerTurn(
            episode_id=episode.id,
            cluster="S0",
            start_s=10.0,
            end_s=12.0,
            origin="model",
            confidence=1.0,
        )
    )
    # Overlaps a track but sits between two frame timestamps (12.0, 12.04).
    between_frames = await repository.add(
        SpeakerTurn(
            episode_id=episode.id,
            cluster="S1",
            start_s=12.005,
            end_s=12.015,
            origin="model",
            confidence=1.0,
        )
    )
    outside = await repository.add(
        SpeakerTurn(
            episode_id=episode.id,
            cluster="S2",
            start_s=30.0,
            end_s=31.0,
            origin="model",
            confidence=1.0,
        )
    )
    await uow.commit()

    await TrackService(uow, datasets_dir=datasets, store=store).detect_asd(episode.id)

    # The program track's in-turn max wins; the other angle's 1.0 is ignored.
    assert inside.asd_score == pytest.approx(0.8)
    assert inside.face_track_id == main_track.id
    assert between_frames.asd_score is None
    assert between_frames.face_track_id is None
    assert outside.asd_score is None
    assert outside.face_track_id is None


async def test_detect_asd_clamps_and_zeros_empty_frame_scores(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=1)
    angle = next(source for source in episode.sources if source.kind == "angle")
    clamped = await _face_track(uow, episode, start_s=0.0, end_s=1.0, source=angle)
    empty = await _face_track(uow, episode, start_s=2.0, end_s=3.0, source=angle)
    turn = await uow.repo(SpeakerTurnRepository).add(
        SpeakerTurn(
            episode_id=episode.id,
            cluster="S0",
            start_s=0.0,
            end_s=1.0,
            origin="model",
            confidence=1.0,
        )
    )
    await uow.commit()
    apply_settings(monkeypatch, asd_smoothing_frames=1)
    warnings: list[str] = []
    scorer = FakeAsdScorer()
    scorer.frames = {(angle.id, 0.0): [1.5, -0.2]}
    _patch_asd_front_end(monkeypatch, scorer)
    monkeypatch.setattr(
        "app.services.tracks.logger.warning",
        lambda message, *args: warnings.append(message % args),
    )

    entries = await TrackService(uow, datasets_dir=datasets, store=store).detect_asd(episode.id)

    assert turn.asd_score == pytest.approx(1.0)
    assert turn.face_track_id == clamped.id
    # The aggregate keeps the mean of the raw frames; fusion clamps the max.
    assert entries == [
        {"track_id": str(clamped.id), "score": pytest.approx(0.65)},
        {"track_id": str(empty.id), "score": 0.0},
    ]
    assert any("no frame scores" in warning for warning in warnings)


def test_turn_asd_score_tie_breaks_by_earliest_frame() -> None:
    program = new_uuid7()
    early = _track_ref(source_id=program, start_s=0.0)
    late = _track_ref(source_id=program, start_s=0.5)
    frames = {late.id: [0.8], early.id: [0.8]}

    score, track_id = _turn_asd_score(_speaker_turn(0.0, 1.0), program, [late, early], frames)

    assert score == pytest.approx(0.8)
    assert track_id == early.id


def test_turn_asd_score_tie_breaks_by_smallest_track_id() -> None:
    program = new_uuid7()
    smaller = _track_ref(track_id=UUID(int=1), source_id=program, start_s=0.0)
    larger = _track_ref(track_id=UUID(int=2), source_id=program, start_s=0.0)
    frames = {larger.id: [0.9], smaller.id: [0.9]}

    score, track_id = _turn_asd_score(_speaker_turn(0.0, 1.0), program, [larger, smaller], frames)

    assert score == pytest.approx(0.9)
    assert track_id == smaller.id


def test_turn_asd_score_returns_none_without_a_candidate() -> None:
    program = new_uuid7()
    track = _track_ref(source_id=program, start_s=0.0, end_s=1.0)

    # No program angle at all.
    assert _turn_asd_score(_speaker_turn(), None, [track], {track.id: [0.9]}) == (
        None,
        None,
    )
    # A track that does not overlap the turn.
    outside = _track_ref(source_id=program, start_s=2.0, end_s=3.0)
    assert _turn_asd_score(_speaker_turn(), program, [outside], {outside.id: [0.9]}) == (None, None)
    # The track overlaps, but its only frame is before the turn starts.
    assert _turn_asd_score(_speaker_turn(0.5, 1.0), program, [track], {track.id: [0.9]}) == (
        None,
        None,
    )


def test_aggregate_asd_scores_modes_hand_computed() -> None:
    scores = [0.1, 0.2, 0.3, 0.4, 0.9]

    assert _aggregate_asd_scores(scores, "max") == pytest.approx(0.9)
    assert _aggregate_asd_scores(scores, "mean") == pytest.approx(0.38)
    assert _aggregate_asd_scores(scores, "median") == pytest.approx(0.3)
    # Top quartile of five is the top ceil(5/4) = 2 scores: (0.9 + 0.4) / 2.
    assert _aggregate_asd_scores(scores, "top_quartile") == pytest.approx(0.65)
    # Even counts: median averages the middle two; top quartile keeps one.
    even = [0.1, 0.2, 0.3, 0.4]
    assert _aggregate_asd_scores(even, "median") == pytest.approx(0.25)
    assert _aggregate_asd_scores(even, "top_quartile") == pytest.approx(0.4)
    assert _aggregate_asd_scores([0.7], "top_quartile") == pytest.approx(0.7)

    with pytest.raises(ValueError, match="empty"):
        _aggregate_asd_scores([], "max")
    with pytest.raises(ValueError, match="unknown ASD aggregation"):
        _aggregate_asd_scores(scores, "bogus")  # type: ignore[arg-type]


def test_smooth_asd_scores_median_window_edges_and_even_counts() -> None:
    scores = [0.0, 10.0, 0.0, 10.0, 0.0]

    # Window 1 is off and returns a copy, never the caller's list.
    smoothed = _smooth_asd_scores(scores, 1)
    assert smoothed == scores
    assert smoothed is not scores
    # Centred window 3; edges shrink (median of the two available values).
    assert _smooth_asd_scores(scores, 3) == [5.0, 0.0, 10.0, 0.0, 5.0]
    # Even window 4 reaches one further left than right; edge windows shrink.
    assert _smooth_asd_scores([0.0, 0.0, 10.0, 0.0, 100.0], 4) == [
        0.0,
        0.0,
        0.0,
        5.0,
        10.0,
    ]
    # A window wider than the sequence medians the whole sequence throughout.
    assert _smooth_asd_scores([1.0, 100.0, 2.0], 5) == [2.0, 2.0, 2.0]
    assert _smooth_asd_scores([], 3) == []
    assert _smooth_asd_scores([0.5], 3) == [0.5]
    with pytest.raises(ValueError, match="at least 1"):
        _smooth_asd_scores(scores, 0)


def test_compete_asd_scores_divides_by_timestamp_max_same_source_only() -> None:
    source = new_uuid7()
    other_source = new_uuid7()
    first = _track_ref(source_id=source, start_s=0.0)
    second = _track_ref(source_id=source, start_s=0.0)
    outsider = _track_ref(source_id=other_source, start_s=0.0)
    frames = {
        first.id: [0.2, 0.8, 0.0],
        second.id: [0.4, 0.4, 0.0],
        outsider.id: [0.9, 0.9, 0.9],
    }

    competed = _compete_asd_scores(frames, [first, second, outsider])

    # Same-source timestamps divide by their max; the all-zero timestamp
    # (max 0) and the other source's frames are left unchanged.
    assert competed[first.id] == pytest.approx([0.5, 1.0, 0.0])
    assert competed[second.id] == pytest.approx([1.0, 0.5, 0.0])
    assert competed[outsider.id] == pytest.approx([0.9, 0.9, 0.9])
    # The input is not mutated.
    assert frames[first.id] == [0.2, 0.8, 0.0]


def test_compete_asd_scores_aligns_by_timestamp_and_leaves_solitary_frames() -> None:
    source = new_uuid7()
    first = _track_ref(source_id=source, start_s=0.0)
    # Starts one ASD frame later, so its only frame competes with first's
    # second frame (both at 0.04 s) while first's first frame stands alone.
    second = _track_ref(source_id=source, start_s=0.04)

    competed = _compete_asd_scores({first.id: [0.2, 0.8], second.id: [0.4]}, [first, second])

    assert competed[first.id] == pytest.approx([0.2, 1.0])
    assert competed[second.id] == pytest.approx([0.5])


def test_prepare_asd_frames_applies_smoothing_before_competition() -> None:
    source = new_uuid7()
    first = _track_ref(source_id=source, start_s=0.0)
    second = _track_ref(source_id=source, start_s=0.0)
    frames = {first.id: [0.0, 1.0, 0.0], second.id: [0.4, 0.4, 0.4]}

    # Defaults are plain copies; window 1 / no competition changes nothing.
    prepared = _prepare_asd_frames(frames, [first, second])
    assert prepared == frames
    assert prepared[first.id] is not frames[first.id]

    # Smoothing first: first -> [0.5, 0, 0.5], second -> [0.4, 0.4, 0.4];
    # competition then divides each timestamp by its max. Competing first
    # would leave second's middle frame at 0.4/1.0 smoothed to 1.0, not 1.0
    # by division, and its edges at 0.7 -- a different result.
    prepared = _prepare_asd_frames(frames, [first, second], smoothing_frames=3, competition=True)

    assert prepared[first.id] == pytest.approx([1.0, 0.0, 1.0])
    assert prepared[second.id] == pytest.approx([0.8, 1.0, 0.8])
    assert frames[first.id] == [0.0, 1.0, 0.0]


def test_turn_asd_score_aggregation_modes_pick_their_winner() -> None:
    program = new_uuid7()
    spiky = _track_ref(source_id=program, start_s=0.0, end_s=1.0)
    steady = _track_ref(source_id=program, start_s=0.0, end_s=1.0)
    frames = {
        spiky.id: [0.1, 0.2, 0.3, 0.4, 0.9],
        steady.id: [0.5, 0.5],
    }
    turn = _speaker_turn(0.0, 1.0)
    tracks = [spiky, steady]

    # Default max: the historical fusion (spiky's 0.9 frame beats steady).
    assert _turn_asd_score(turn, program, tracks, frames) == (pytest.approx(0.9), spiky.id)
    # Mean (0.38 vs 0.5) and median (0.3 vs 0.5) favour the steady track.
    assert _turn_asd_score(turn, program, tracks, frames, aggregation="mean") == (
        pytest.approx(0.5),
        steady.id,
    )
    assert _turn_asd_score(turn, program, tracks, frames, aggregation="median") == (
        pytest.approx(0.5),
        steady.id,
    )
    # Top quartile: spiky's top two average 0.65, beating steady's 0.5.
    assert _turn_asd_score(turn, program, tracks, frames, aggregation="top_quartile") == (
        pytest.approx(0.65),
        spiky.id,
    )
    with pytest.raises(ValueError, match="unknown ASD aggregation"):
        _turn_asd_score(turn, program, tracks, frames, aggregation="bogus")  # type: ignore[arg-type]


def _single_track_payload(
    store: FakeObjectStore,
    angle: Source,
    track_id: UUID,
    frame_scores: Sequence[float] = (0.2, 0.6, 0.4),
) -> None:
    """The shared [0.2, 0.6, 0.4] payload shape used across the backfill group."""
    _write_asd_payload(
        store,
        angle,
        [
            {
                "source_id": str(angle.id),
                "track_id": str(track_id),
                "start_s": 0.0,
                "end_s": len(frame_scores) / 25,
                "fps": 25,
                "frame_scores": list(frame_scores),
            }
        ],
    )


async def _backfill_episode(
    uow: UnitOfWork, *, angles: int = 1
) -> tuple[Any, list[Source], FakeObjectStore]:
    """Light rows for backfill tests: no media build, payload lives in store."""
    specs: list[tuple[str, str, str]] = [
        ("angle", f"cam{index}", f"angles/cam{index}.mp4") for index in range(angles)
    ]
    specs.append(("mic", "mic0", "mics/mic0.flac"))
    episode, sources, store = await _episode_with_sources(uow, specs)
    angle_sources = sorted(
        (source for source in sources if source.kind == "angle"),
        key=lambda source: source.key,
    )
    return episode, angle_sources, store


async def test_backfill_asd_links_turns_without_running_inference(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    episode, angles, store = await _backfill_episode(uow, angles=1)
    angle = angles[0]
    track = await _face_track(uow, episode, start_s=0.0, end_s=2.0, source=angle)
    turn = await _stored_turn(uow, episode)
    await uow.commit()
    _single_track_payload(store, angle, track.id)

    def no_scorer(_self: TrackService, _path: Path) -> None:
        raise AssertionError("the backfill must not construct an ASD scorer")

    monkeypatch.setattr(TrackService, "_make_asd_scorer", no_scorer)

    apply_settings(monkeypatch, asd_smoothing_frames=1)
    linked = await TrackService(
        uow, datasets_dir=tmp_path / "datasets", store=store
    ).backfill_asd_face_tracks(episode.id)

    assert linked == 1
    assert turn.asd_score == pytest.approx(0.6)
    assert turn.face_track_id == track.id


async def test_backfill_asd_applies_fusion_settings_like_detect_asd(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    episode, angles, store = await _backfill_episode(uow, angles=1)
    angle = angles[0]
    track = await _face_track(uow, episode, start_s=0.0, end_s=2.0, source=angle)
    turn = await _stored_turn(uow, episode)
    await uow.commit()
    _single_track_payload(store, angle, track.id)
    service = TrackService(uow, datasets_dir=tmp_path / "datasets", store=store)

    # Mean aggregation over the raw stored frames: (0.2 + 0.6 + 0.4) / 3,
    # where the default max (covered above) would link 0.6.
    apply_settings(monkeypatch, asd_aggregation="mean")
    apply_settings(monkeypatch, asd_smoothing_frames=1)
    apply_settings(monkeypatch, asd_competition=False)
    assert await service.backfill_asd_face_tracks(episode.id) == 1
    assert turn.asd_score == pytest.approx(0.4)
    assert turn.face_track_id == track.id

    # Smoothing applies in the same shared path, over the raw frames each
    # time: [0.2, 0.6, 0.4] medians to [0.4, 0.4, 0.5], mean 1.3 / 3.
    apply_settings(monkeypatch, asd_smoothing_frames=3)
    assert await service.backfill_asd_face_tracks(episode.id) == 1
    assert turn.asd_score == pytest.approx(1.3 / 3)
    assert turn.face_track_id == track.id


@pytest.mark.parametrize(
    ("use_program", "other_score", "expected_score"),
    [(True, 1.0, 0.3), (False, 0.9, 0.4)],
)
async def test_backfill_asd_angle_selection(
    uow: UnitOfWork,
    tmp_path: Path,
    use_program: bool,
    other_score: float,
    expected_score: float,
) -> None:
    episode, angles, store = await _backfill_episode(uow, angles=2)
    # angles[0] is the selected angle in both cases: the program role when
    # claimed, otherwise the first angle by key (no angle claims program).
    for source in angles:
        source.role = "program" if use_program and source is angles[0] else "angle"
    await uow.commit()
    tracks = [
        await _face_track(uow, episode, start_s=0.0, end_s=1.0, source=source) for source in angles
    ]
    turn = await _stored_turn(uow, episode)
    await uow.commit()
    _write_asd_payload(
        store,
        angles[0],
        [
            {
                "source_id": str(angles[1].id),
                "track_id": str(tracks[1].id),
                "start_s": 0.0,
                "end_s": 0.04,
                "fps": 25,
                "frame_scores": [other_score],
            },
            {
                "source_id": str(angles[0].id),
                "track_id": str(tracks[0].id),
                "start_s": 0.0,
                "end_s": 0.04,
                "fps": 25,
                "frame_scores": [expected_score],
            },
        ],
    )

    linked = await TrackService(
        uow, datasets_dir=tmp_path / "datasets", store=store
    ).backfill_asd_face_tracks(episode.id)

    assert linked == 1
    assert turn.asd_score == pytest.approx(expected_score)
    assert turn.face_track_id == tracks[0].id


async def test_backfill_asd_requires_the_payload(uow: UnitOfWork, tmp_path: Path) -> None:
    episode, _angles, store = await _backfill_episode(uow, angles=1)
    turn = await _stored_turn(uow, episode, asd_score=0.5)
    await uow.commit()

    with pytest.raises(InvalidOperationError, match="asd.json"):
        await TrackService(
            uow, datasets_dir=tmp_path / "datasets", store=store
        ).backfill_asd_face_tracks(episode.id)

    assert turn.asd_score == pytest.approx(0.5)


async def test_backfill_asd_rejects_an_error_marked_payload(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    episode, _angles, store = await _backfill_episode(uow, angles=1)
    turn = await _stored_turn(uow, episode, asd_score=0.4)
    await uow.commit()
    store.objects[analysis_key("datasets", "asd.json")] = json.dumps(
        {
            "error": {"type": "RuntimeError", "message": "bad artifact"},
            "scores": [],
            "tracks": [],
        }
    ).encode("utf-8")

    with pytest.raises(InvalidOperationError, match="failed ASD run"):
        await TrackService(
            uow, datasets_dir=tmp_path / "datasets", store=store
        ).backfill_asd_face_tracks(episode.id)

    assert turn.asd_score == pytest.approx(0.4)


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ([], "JSON object"),
        ({"tracks": "nope"}, "tracks list"),
        ({"tracks": [{"source_id": "x"}]}, "valid ids"),
    ],
)
async def test_backfill_asd_rejects_a_malformed_payload(
    uow: UnitOfWork,
    tmp_path: Path,
    payload: Any,
    message: str,
) -> None:
    episode, _angles, store = await _backfill_episode(uow, angles=1)
    store.objects[analysis_key("datasets", "asd.json")] = json.dumps(payload).encode("utf-8")

    with pytest.raises(InvalidOperationError, match=message):
        await TrackService(
            uow, datasets_dir=tmp_path / "datasets", store=store
        ).backfill_asd_face_tracks(episode.id)


async def test_backfill_asd_rejects_unknown_tracks_without_writing(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    episode, angles, store = await _backfill_episode(uow, angles=1)
    angle = angles[0]
    track = await _face_track(uow, episode, start_s=0.0, end_s=1.0, source=angle)
    turn = await _stored_turn(uow, episode, asd_score=0.25, face_track_id=track.id)
    await uow.commit()
    _single_track_payload(store, angle, new_uuid7(), frame_scores=(0.9,))

    with pytest.raises(InvalidOperationError, match="no longer on the program"):
        await TrackService(
            uow, datasets_dir=tmp_path / "datasets", store=store
        ).backfill_asd_face_tracks(episode.id)

    await uow.session.refresh(turn)
    assert turn.asd_score == pytest.approx(0.25)
    assert turn.face_track_id == track.id


async def test_backfill_asd_excludes_legacy_timestampless_entries(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    episode, angles, store = await _backfill_episode(uow, angles=1)
    angle = angles[0]
    track = await _face_track(uow, episode, start_s=0.0, end_s=2.0, source=angle)
    turn = await _stored_turn(uow, episode)
    await uow.commit()
    _write_asd_payload(
        store,
        angle,
        [
            {
                "source_id": str(angle.id),
                "track_id": str(track.id),
                "frame_scores": [0.2, 0.6, 0.4],
            }
        ],
    )

    linked = await TrackService(
        uow, datasets_dir=tmp_path / "datasets", store=store
    ).backfill_asd_face_tracks(episode.id)

    # Legacy entries stay readable but fuse nothing: no crash, no link.
    assert linked == 0
    assert turn.asd_score is None
    assert turn.face_track_id is None


async def test_backfill_asd_uses_stored_start_origin(
    uow: UnitOfWork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    episode, angles, store = await _backfill_episode(uow, angles=1)
    angle = angles[0]
    track = await _face_track(uow, episode, start_s=0.0, end_s=2.0, source=angle)
    # Stored frames sit at 0.50/0.54/0.58; only the last is inside the
    # turn. With the legacy track-start origin none of them would be.
    turn = await _stored_turn(uow, episode, start_s=0.56, end_s=0.62)
    await uow.commit()
    _write_asd_payload(
        store,
        angle,
        [
            {
                "source_id": str(angle.id),
                "track_id": str(track.id),
                "start_s": 0.5,
                "end_s": 0.62,
                "fps": 25,
                "frame_scores": [0.1, 0.2, 0.9],
            }
        ],
    )
    apply_settings(monkeypatch, asd_smoothing_frames=1)

    linked = await TrackService(
        uow, datasets_dir=tmp_path / "datasets", store=store
    ).backfill_asd_face_tracks(episode.id)

    assert linked == 1
    assert turn.asd_score == pytest.approx(0.9)
    assert turn.face_track_id == track.id


def _stub_resume_chunk_provider(
    monkeypatch: pytest.MonkeyPatch,
    calls: list[float],
    failing: dict[str, float | None],
) -> None:
    """Cluster provider recording track starts; optionally fails at one."""

    def factory(_path: Any, **_kwargs: Any) -> Any:
        from app.media.crops import ClusterChunk

        def provider(tracks: Any) -> Iterator[ClusterChunk]:
            for track in tracks:
                calls.append(float(track.start_s))
                if failing.get("at") == float(track.start_s):
                    raise RuntimeError("simulated scoring failure")
                yield ClusterChunk(track, float(track.start_s), [np.zeros((112, 112), np.uint8)])
                yield ClusterChunk(track, float(track.start_s), None)

        return provider

    monkeypatch.setattr("app.services.tracks.make_track_cluster_provider", factory)


async def test_detect_asd_resume_skips_completed_tracks(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=1)
    angle = next(source for source in episode.sources if source.kind == "angle")
    tracks = [
        await _face_track(
            uow, episode, start_s=float(start), end_s=float(start) + 1.0, source=angle
        )
        for start in (0, 1, 2)
    ]
    scorer = FakeAsdScorer()
    scorer.frames = {
        (angle.id, 0.0): [0.1],
        (angle.id, 1.0): [0.2],
        (angle.id, 2.0): [0.3],
    }
    _patch_asd_front_end(monkeypatch, scorer)
    calls: list[float] = []
    failing: dict[str, float | None] = {"at": 1.0}
    _stub_resume_chunk_provider(monkeypatch, calls, failing)
    service = TrackService(uow, datasets_dir=datasets, store=store)

    with pytest.raises(RuntimeError, match="simulated scoring failure"):
        await service.detect_asd(episode.id)

    prefix = f"datasets/{_workspace_of(angle)}" if _workspace_of(angle) else "datasets"
    partial_key = analysis_key(prefix, "asd.partial.json")
    partial = json.loads(store.objects[partial_key])
    assert [entry["track_id"] for entry in partial["tracks"]] == [str(tracks[0].id)]

    failing["at"] = None
    calls.clear()
    entries = await service.detect_asd(episode.id)

    # Track 1 (start 0.0) resumes from the partial; only 2 and 3 score.
    assert calls == [1.0, 2.0]
    assert [entry["score"] for entry in entries] == pytest.approx([0.1, 0.2, 0.3])
    payload = _asd_payload(store, angle)
    assert [entry["track_id"] for entry in payload["tracks"]] == [str(track.id) for track in tracks]
    assert payload["fingerprint"] == partial["fingerprint"]
    assert partial_key not in store.objects


async def test_detect_asd_resume_with_overlapping_cluster_tracks(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resume inside a cluster: the finished track is not re-decoded."""
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=1)
    angle = next(source for source in episode.sources if source.kind == "angle")
    tracks = [
        await _face_track(uow, episode, start_s=0.0, end_s=2.0, source=angle),
        await _face_track(uow, episode, start_s=0.5, end_s=2.5, source=angle),
        await _face_track(uow, episode, start_s=1.0, end_s=3.0, source=angle),
    ]
    scorer = FakeAsdScorer()
    scorer.frames = {
        (angle.id, 0.0): [0.1],
        (angle.id, 0.5): [0.2],
        (angle.id, 1.0): [0.3],
    }
    _patch_asd_front_end(monkeypatch, scorer)
    calls: list[float] = []
    failing: dict[str, float | None] = {"at": 0.5}
    _stub_resume_chunk_provider(monkeypatch, calls, failing)
    service = TrackService(uow, datasets_dir=datasets, store=store)

    with pytest.raises(RuntimeError, match="simulated scoring failure"):
        await service.detect_asd(episode.id)

    prefix = f"datasets/{_workspace_of(angle)}" if _workspace_of(angle) else "datasets"
    partial_key = analysis_key(prefix, "asd.partial.json")
    partial = json.loads(store.objects[partial_key])
    assert [entry["track_id"] for entry in partial["tracks"]] == [str(tracks[0].id)]

    failing["at"] = None
    calls.clear()
    entries = await service.detect_asd(episode.id)

    # Only the two unfinished overlapping tracks are handed to the
    # cluster provider; the resumed track keeps its stored scores.
    assert calls == [0.5, 1.0]
    assert [entry["score"] for entry in entries] == pytest.approx([0.1, 0.2, 0.3])
    payload = _asd_payload(store, angle)
    assert [entry["track_id"] for entry in payload["tracks"]] == [str(track.id) for track in tracks]
    assert payload["fingerprint"] == partial["fingerprint"]
    assert partial_key not in store.objects


async def test_detect_asd_fingerprint_change_invalidates_partial(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=1)
    angle = next(source for source in episode.sources if source.kind == "angle")
    await _face_track(uow, episode, start_s=0.0, end_s=1.0, source=angle)
    await _face_track(uow, episode, start_s=1.0, end_s=2.0, source=angle)
    scorer = FakeAsdScorer()
    scorer.frames = {(angle.id, 0.0): [0.1], (angle.id, 1.0): [0.2]}
    _patch_asd_front_end(monkeypatch, scorer)
    calls: list[float] = []
    failing: dict[str, float | None] = {"at": 1.0}
    _stub_resume_chunk_provider(monkeypatch, calls, failing)
    service = TrackService(uow, datasets_dir=datasets, store=store)

    with pytest.raises(RuntimeError, match="simulated scoring failure"):
        await service.detect_asd(episode.id)

    # A score-affecting config change invalidates the resume cache:
    # track 1 is scored again instead of resumed.
    apply_settings(monkeypatch, asd_tracked_crops=True)
    failing["at"] = None
    calls.clear()
    await service.detect_asd(episode.id)

    assert calls == [0.0, 1.0]


def test_asd_resume_fingerprint_covers_device_and_sampling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services.tracks import (
        ASD_SCORER_CODE_VERSION,
        _asd_resume_fingerprint,
    )

    assert ASD_SCORER_CODE_VERSION
    track = _track_ref(start_s=0.0, end_s=1.0)
    base_fp = _asd_resume_fingerprint([track], duration_s=100.0)

    apply_settings(monkeypatch, asd_device="cuda:1")
    assert _asd_resume_fingerprint([track], duration_s=100.0) != base_fp

    apply_settings(monkeypatch, asd_tracked_crops=True)
    tracked_fp = _asd_resume_fingerprint([track], duration_s=100.0)
    apply_settings(monkeypatch, face_sample_every_s=9.0)
    assert _asd_resume_fingerprint([track], duration_s=100.0) != tracked_fp


async def test_detect_asd_partial_crosscheck_drops_mismatched_entries(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=1)
    angle = next(source for source in episode.sources if source.kind == "angle")
    await _face_track(uow, episode, start_s=0.0, end_s=1.0, source=angle)
    await _face_track(uow, episode, start_s=1.0, end_s=2.0, source=angle)
    scorer = FakeAsdScorer()
    scorer.frames = {(angle.id, 0.0): [0.1], (angle.id, 1.0): [0.2]}
    _patch_asd_front_end(monkeypatch, scorer)
    calls: list[float] = []
    failing: dict[str, float | None] = {"at": 1.0}
    _stub_resume_chunk_provider(monkeypatch, calls, failing)
    service = TrackService(uow, datasets_dir=datasets, store=store)

    with pytest.raises(RuntimeError, match="simulated scoring failure"):
        await service.detect_asd(episode.id)

    # Corrupt the partial entry's source: cross-check must drop it, so
    # track 1 is re-scored instead of resumed with foreign frames.
    prefix = f"datasets/{_workspace_of(angle)}" if _workspace_of(angle) else "datasets"
    partial_key = analysis_key(prefix, "asd.partial.json")
    partial = json.loads(store.objects[partial_key])
    partial["tracks"][0]["source_id"] = str(new_uuid7())
    store.objects[partial_key] = json.dumps(partial).encode("utf-8")

    failing["at"] = None
    calls.clear()
    payload_entries = await service.detect_asd(episode.id)

    assert calls == [0.0, 1.0]
    assert [entry["score"] for entry in payload_entries] == pytest.approx([0.1, 0.2])


async def test_detect_asd_rejects_unknown_scope(uow: UnitOfWork, tmp_path: Path) -> None:
    service = TrackService(uow, datasets_dir=tmp_path, store=FakeObjectStore())

    with pytest.raises(InvalidOperationError, match="unknown ASD scope"):
        await service.detect_asd(new_uuid7(), scope="bogus")


def test_asd_resume_fingerprint_distinguishes_scope_and_subset() -> None:
    from app.services.tracks import _asd_resume_fingerprint

    first = _track_ref(start_s=0.0)
    second = _track_ref(start_s=1.0)
    both = [first, second]
    all_fp = _asd_resume_fingerprint(both, duration_s=10.0, scope="all")
    program_fp = _asd_resume_fingerprint(both, duration_s=10.0, scope="program")
    others_fp = _asd_resume_fingerprint(both, duration_s=10.0, scope="others")

    # Same track set, three scopes: three different resume keys, so a
    # scoped partial can never be resumed by another scope's run.
    assert len({all_fp, program_fp, others_fp}) == 3
    # The subset matters within a scope: a different track resumes apart.
    assert _asd_resume_fingerprint([first], scope="others") != (
        _asd_resume_fingerprint([second], scope="others")
    )
    assert _asd_resume_fingerprint([first], scope="others") == (
        _asd_resume_fingerprint([first], scope="others")
    )


async def test_detect_asd_program_scope_scores_and_fuses_program_only(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=2, mics=1)
    angles = sorted(
        (source for source in episode.sources if source.kind == "angle"),
        key=lambda source: source.key,
    )
    program = next(source for source in angles if source.role == "program")
    other = next(source for source in angles if source.id != program.id)
    program_track = await _face_track(uow, episode, start_s=0.0, end_s=1.0, source=program)
    await _face_track(uow, episode, start_s=0.0, end_s=2.0, source=other)
    turn = await _stored_turn(uow, episode)
    await uow.commit()
    apply_settings(monkeypatch, asd_smoothing_frames=1)
    scorer = FakeAsdScorer()
    scorer.frames = {
        (program.id, 0.0): [0.2, 0.8],
        (other.id, 0.0): [0.2, 0.4, 0.6],
    }
    _patch_asd_front_end(monkeypatch, scorer)

    entries = await TrackService(uow, datasets_dir=datasets, store=store).detect_asd(
        episode.id, scope="program"
    )

    assert [call[0] for call in scorer.calls] == [program.id]
    assert entries == [{"track_id": str(program_track.id), "score": pytest.approx(0.5)}]
    payload = _asd_payload(store, angles[0])
    assert payload["source_id"] == str(angles[0].id)
    assert payload["fps"] == 25
    assert payload["tracks"] == [
        {
            "source_id": str(program.id),
            "track_id": str(program_track.id),
            "start_s": 0.0,
            "end_s": 0.08,
            "fps": 25,
            "frame_scores": [0.2, 0.8],
        }
    ]
    assert payload["scores"] == entries
    # Fusion ran on the program pass: max in-turn frame + linked track.
    assert turn.asd_score == pytest.approx(0.8)
    assert turn.face_track_id == program_track.id
    prefix = f"datasets/{_workspace_of(angles[0])}" if _workspace_of(angles[0]) else "datasets"
    assert analysis_key(prefix, "asd.program.partial.json") not in store.objects
    assert analysis_key(prefix, "asd.others.partial.json") not in store.objects


async def test_detect_asd_others_scope_merges_without_changing_fused_turns(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=2, mics=1)
    angles = sorted(
        (source for source in episode.sources if source.kind == "angle"),
        key=lambda source: source.key,
    )
    program = next(source for source in angles if source.role == "program")
    other = next(source for source in angles if source.id != program.id)
    program_track = await _face_track(uow, episode, start_s=0.0, end_s=1.0, source=program)
    other_track = await _face_track(uow, episode, start_s=0.0, end_s=2.0, source=other)
    turn = await _stored_turn(uow, episode)
    await uow.commit()
    apply_settings(monkeypatch, asd_smoothing_frames=1)
    scorer = FakeAsdScorer()
    scorer.frames = {
        (program.id, 0.0): [0.2, 0.8],
        (other.id, 0.0): [0.2, 0.4, 0.6],
    }
    _patch_asd_front_end(monkeypatch, scorer)
    service = TrackService(uow, datasets_dir=datasets, store=store)

    await service.detect_asd(episode.id, scope="program")
    fused_score, fused_track = turn.asd_score, turn.face_track_id
    assert fused_score == pytest.approx(0.8)
    assert fused_track == program_track.id
    program_payload = _asd_payload(store, angles[0])
    scorer.calls.clear()

    entries = await service.detect_asd(episode.id, scope="others")

    assert [call[0] for call in scorer.calls] == [other.id]
    assert entries == [{"track_id": str(other_track.id), "score": pytest.approx(0.4)}]
    payload = _asd_payload(store, angles[0])
    expected_order = [program_track if angle.id == program.id else other_track for angle in angles]
    assert [entry["track_id"] for entry in payload["tracks"]] == [
        str(track.id) for track in expected_order
    ]
    # The program entry survives the merge byte-for-byte at payload level.
    program_entry = next(
        entry for entry in payload["tracks"] if entry["track_id"] == str(program_track.id)
    )
    assert program_entry == program_payload["tracks"][0]
    assert payload["source_id"] == str(angles[0].id)
    assert payload["fps"] == 25
    assert payload["scores"] == [
        {"track_id": str(track.id), "score": pytest.approx(score)}
        for track, score in zip(
            expected_order,
            (0.5, 0.4) if expected_order[0] is program_track else (0.4, 0.5),
            strict=True,
        )
    ]
    # Others neither fuses nor clears: the turn keeps the program values.
    stored = await uow.repo(SpeakerTurnRepository).require(turn.id)
    assert stored.asd_score == fused_score
    assert stored.face_track_id == fused_track


async def test_detect_asd_program_then_others_equals_all_scope(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=2, mics=1)
    angles = sorted(
        (source for source in episode.sources if source.kind == "angle"),
        key=lambda source: source.key,
    )
    program = next(source for source in angles if source.role == "program")
    other = next(source for source in angles if source.id != program.id)
    await _face_track(uow, episode, start_s=0.0, end_s=1.0, source=program)
    await _face_track(uow, episode, start_s=0.0, end_s=2.0, source=other)
    turn = await _stored_turn(uow, episode)
    await uow.commit()
    apply_settings(monkeypatch, asd_smoothing_frames=1)
    scorer = FakeAsdScorer()
    scorer.frames = {
        (program.id, 0.0): [0.2, 0.8],
        (other.id, 0.0): [0.2, 0.4, 0.6],
    }
    _patch_asd_front_end(monkeypatch, scorer)
    service = TrackService(uow, datasets_dir=datasets, store=store)

    await service.detect_asd(episode.id, scope="program")
    await service.detect_asd(episode.id, scope="others")
    sequenced = _asd_payload(store, angles[0])
    fused = (turn.asd_score, turn.face_track_id)
    scorer.calls.clear()

    entries = await service.detect_asd(episode.id, scope="all")

    # Pre-split regression: the sequenced payload equals the all-scope
    # payload exactly (same entries, scores, source and fingerprint).
    payload = _asd_payload(store, angles[0])
    assert sequenced["tracks"] == payload["tracks"]
    assert sequenced["scores"] == payload["scores"] == entries
    assert sequenced["source_id"] == payload["source_id"] == str(angles[0].id)
    assert sequenced["fps"] == payload["fps"] == 25
    assert sequenced["fingerprint"] == payload["fingerprint"]
    assert (turn.asd_score, turn.face_track_id) == fused


async def test_detect_asd_scoped_partials_resume_independently(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=2, mics=1)
    angles = sorted(
        (source for source in episode.sources if source.kind == "angle"),
        key=lambda source: source.key,
    )
    program = next(source for source in angles if source.role == "program")
    other = next(source for source in angles if source.id != program.id)
    program_tracks = [
        await _face_track(
            uow,
            episode,
            start_s=float(start),
            end_s=float(start) + 1.0,
            source=program,
        )
        for start in (0, 1)
    ]
    other_tracks = [
        await _face_track(
            uow,
            episode,
            start_s=float(start),
            end_s=float(start) + 1.0,
            source=other,
        )
        for start in (5, 6)
    ]
    turn = await _stored_turn(uow, episode, asd_score=0.7, face_track_id=program_tracks[0].id)
    await uow.commit()
    scorer = FakeAsdScorer()
    scorer.frames = {
        (program.id, 0.0): [0.1],
        (program.id, 1.0): [0.2],
        (other.id, 5.0): [0.5],
        (other.id, 6.0): [0.6],
    }
    _patch_asd_front_end(monkeypatch, scorer)
    calls: list[float] = []
    failing: dict[str, float | None] = {"at": 1.0}
    _stub_resume_chunk_provider(monkeypatch, calls, failing)
    service = TrackService(uow, datasets_dir=datasets, store=store)
    prefix = f"datasets/{_workspace_of(angles[0])}" if _workspace_of(angles[0]) else "datasets"
    program_partial_key = analysis_key(prefix, "asd.program.partial.json")
    others_partial_key = analysis_key(prefix, "asd.others.partial.json")

    # Mid-program kill: the program partial survives, the stale turn
    # scores are cleared, and the error payload is recorded.
    with pytest.raises(RuntimeError, match="simulated scoring failure"):
        await service.detect_asd(episode.id, scope="program")
    partial = json.loads(store.objects[program_partial_key])
    assert [entry["track_id"] for entry in partial["tracks"]] == [str(program_tracks[0].id)]
    assert others_partial_key not in store.objects
    payload = _asd_payload(store, angles[0])
    assert payload["error"]["type"] == "RuntimeError"
    stored = await uow.repo(SpeakerTurnRepository).require(turn.id)
    assert stored.asd_score is None
    assert stored.face_track_id is None

    failing["at"] = None
    calls.clear()
    await service.detect_asd(episode.id, scope="program")
    assert calls == [1.0]
    assert program_partial_key not in store.objects
    payload = _asd_payload(store, angles[0])
    assert [entry["track_id"] for entry in payload["tracks"]] == [
        str(track.id) for track in program_tracks
    ]
    stored = await uow.repo(SpeakerTurnRepository).require(turn.id)
    fused = (stored.asd_score, stored.face_track_id)
    assert fused[1] == program_tracks[0].id

    # Mid-others kill: the others partial is independent, and the
    # failure leaves the program payload and fused turn untouched.
    failing["at"] = 6.0
    calls.clear()
    with pytest.raises(RuntimeError, match="simulated scoring failure"):
        await service.detect_asd(episode.id, scope="others")
    others_partial = json.loads(store.objects[others_partial_key])
    assert [entry["track_id"] for entry in others_partial["tracks"]] == [str(other_tracks[0].id)]
    assert program_partial_key not in store.objects
    payload = _asd_payload(store, angles[0])
    assert "error" not in payload
    assert [entry["track_id"] for entry in payload["tracks"]] == [
        str(track.id) for track in program_tracks
    ]
    stored = await uow.repo(SpeakerTurnRepository).require(turn.id)
    assert (stored.asd_score, stored.face_track_id) == fused

    failing["at"] = None
    calls.clear()
    await service.detect_asd(episode.id, scope="others")
    assert calls == [6.0]
    assert others_partial_key not in store.objects
    payload = _asd_payload(store, angles[0])
    expected_order = [
        track
        for angle in angles
        for track in (program_tracks if angle.id == program.id else other_tracks)
    ]
    assert [entry["track_id"] for entry in payload["tracks"]] == [
        str(track.id) for track in expected_order
    ]
    stored = await uow.repo(SpeakerTurnRepository).require(turn.id)
    assert (stored.asd_score, stored.face_track_id) == fused


async def test_detect_asd_program_fingerprint_change_rescores_scope(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=1)
    angle = next(source for source in episode.sources if source.kind == "angle")
    await _face_track(uow, episode, start_s=0.0, end_s=1.0, source=angle)
    await _face_track(uow, episode, start_s=1.0, end_s=2.0, source=angle)
    scorer = FakeAsdScorer()
    scorer.frames = {(angle.id, 0.0): [0.1], (angle.id, 1.0): [0.2]}
    _patch_asd_front_end(monkeypatch, scorer)
    calls: list[float] = []
    failing: dict[str, float | None] = {"at": 1.0}
    _stub_resume_chunk_provider(monkeypatch, calls, failing)
    service = TrackService(uow, datasets_dir=datasets, store=store)

    with pytest.raises(RuntimeError, match="simulated scoring failure"):
        await service.detect_asd(episode.id, scope="program")

    # A score-affecting change invalidates the program partial only:
    # both program tracks are scored again instead of resuming.
    apply_settings(monkeypatch, asd_tracked_crops=True)
    failing["at"] = None
    calls.clear()
    await service.detect_asd(episode.id, scope="program")

    assert calls == [0.0, 1.0]


async def test_detect_asd_others_merge_reads_program_publish_landed_mid_score(
    engine: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two real connections: others merges over a program publish that
    landed while the others scope was still scoring (episode-row lock
    serialization), instead of clobbering it with a stale snapshot."""
    import asyncio
    from types import SimpleNamespace

    from sqlalchemy.ext.asyncio import async_sessionmaker

    from app.media.probe import AudioInfo, ProbeResult, VideoInfo
    from app.models.show import Show

    maker = async_sessionmaker(engine, expire_on_commit=False)
    store = FakeObjectStore()
    datasets = tmp_path / "datasets"
    started = asyncio.Event()
    release = asyncio.Event()
    show_id: Any = None
    try:
        async with maker() as setup:
            show = Show(name=f"ASD race {new_uuid7().hex[:8]}", language="he")
            setup.add(show)
            await setup.flush()
            episode = Episode(show_id=show.id, title="ASD race")
            setup.add(episode)
            await setup.flush()
            program_source = Source(
                episode_id=episode.id,
                kind="angle",
                key="cam0",
                path="angles/cam0.mp4",
                role="program",
            )
            other_source = Source(
                episode_id=episode.id,
                kind="angle",
                key="cam1",
                path="angles/cam1.mp4",
                role="angle",
            )
            setup.add_all([program_source, other_source])
            await setup.flush()
            program_track = FaceTrack(
                episode_id=episode.id,
                source_id=program_source.id,
                start_s=0.0,
                end_s=1.0,
                cx=0.5,
                cy=0.4,
                w=0.2,
                h=0.2,
                cluster="cam0:c1",
                quality=0.7,
            )
            other_track = FaceTrack(
                episode_id=episode.id,
                source_id=other_source.id,
                start_s=0.0,
                end_s=1.0,
                cx=0.5,
                cy=0.4,
                w=0.2,
                h=0.2,
                cluster="cam1:c1",
                quality=0.7,
            )
            turn = SpeakerTurn(
                episode_id=episode.id,
                cluster="S0",
                start_s=0.0,
                end_s=1.0,
                origin="model",
                confidence=1.0,
            )
            setup.add_all([program_track, other_track, turn])
            await setup.commit()
            episode_id = episode.id
            ids = (
                show.id,
                program_source.id,
                other_source.id,
                program_track.id,
                other_track.id,
                turn.id,
            )
        (
            show_id,
            program_source_id,
            other_source_id,
            program_track_id,
            other_track_id,
            turn_id,
        ) = ids
        store.objects["datasets/episode.toml"] = b'kind = "bundle"\n'
        store.objects["datasets/angles/cam0.mp4"] = b"fake media"
        store.objects["datasets/angles/cam1.mp4"] = b"fake media"

        probe_result = ProbeResult(
            path=Path("cam0.mp4"),
            format_name="mp4",
            duration_s=60.0,
            size_bytes=1,
            video=VideoInfo(index=0, codec="h264", width=640, height=360, fps=25.0),
            audio=AudioInfo(index=1, codec="aac", sample_rate=48_000, channels=2),
        )

        async def fake_probe(_path: Any) -> Any:
            return probe_result

        monkeypatch.setattr("app.services.tracks.probe_async", fake_probe)
        apply_settings(monkeypatch, asd_smoothing_frames=1)

        class BlockingScorer(FakeAsdScorer):
            async def frame_scores(  # type: ignore[override]
                self,
                face_track: FaceTrackData,
                audio: Any,
                *,
                crops: Any = None,
                samples: Any = None,
            ) -> list[float]:
                self.calls.append((face_track.source_id, face_track.start_s, face_track.end_s))
                if face_track.source_id == other_source_id:
                    started.set()
                    await release.wait()
                return list(self.frames.get((face_track.source_id, face_track.start_s), []))

        scorer = BlockingScorer()
        scorer.frames = {
            (program_source_id, 0.0): [0.2, 0.8],
            (other_source_id, 0.0): [0.4],
        }
        _patch_asd_front_end(monkeypatch, scorer)
        calls: list[float] = []
        _stub_resume_chunk_provider(monkeypatch, calls, {"at": None})

        async with maker() as session_a:
            others_task = asyncio.create_task(
                TrackService(UnitOfWork(session_a), datasets_dir=datasets, store=store).detect_asd(
                    episode_id, scope="others"
                )
            )
            try:
                await asyncio.wait_for(started.wait(), timeout=10)
                # The program scope publishes and fuses while the
                # others scope is blocked mid-score.
                async with maker() as session_b:
                    await TrackService(
                        UnitOfWork(session_b), datasets_dir=datasets, store=store
                    ).detect_asd(episode_id, scope="program")
            finally:
                release.set()
            entries = await asyncio.wait_for(others_task, timeout=30)

        assert entries == [{"track_id": str(other_track_id), "score": pytest.approx(0.4)}]
        payload = _asd_payload(
            store,
            SimpleNamespace(path="angles/cam0.mp4", id=program_source_id),  # type: ignore[arg-type]
        )
        assert [entry["track_id"] for entry in payload["tracks"]] == [
            str(program_track_id),
            str(other_track_id),
        ]
        assert payload["scores"] == [
            {"track_id": str(program_track_id), "score": pytest.approx(0.5)},
            {"track_id": str(other_track_id), "score": pytest.approx(0.4)},
        ]
        async with maker() as check:
            stored = await check.get(SpeakerTurn, turn_id)
            assert stored is not None
            assert stored.asd_score == pytest.approx(0.8)
            assert stored.face_track_id == program_track_id
    finally:
        release.set()
        async with maker() as cleanup:
            stored_show = await cleanup.get(Show, show_id) if show_id else None
            if stored_show is not None:
                await cleanup.delete(stored_show)
                await cleanup.commit()


async def test_detect_asd_publish_loser_unions_winner_entries_read_inside_lock(
    engine: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two real connections, paused INSIDE the publish: program publisher A
    holds the episode lock at its gated read while others publisher B
    reaches its own lock attempt. B (the lock loser) must read A's entries
    inside the lock and union its own over them: neither scope's work is
    lost and the joint payload claims the all fingerprint. A read moved
    before the lock would snapshot B's empty carry set and clobber A."""

    import asyncio

    from sqlalchemy.ext.asyncio import async_sessionmaker

    from app.models.show import Show
    from app.repositories.episode import EpisodeRepository
    from app.services.track_asd import TrackAsd
    from app.services.tracks import (
        _ASD_PARTIAL_FILENAMES,
        _asd_resume_fingerprint,
        _SourceRef,
    )

    maker = async_sessionmaker(engine, expire_on_commit=False)
    store = FakeObjectStore()
    datasets = tmp_path / "datasets"
    prefix = "ws-publish-race"
    duration_s = 60.0
    entered = asyncio.Event()
    release = asyncio.Event()
    loser_at_lock = asyncio.Event()
    lock_calls: list[UUID] = []
    original_gated = TrackAsd._read_gated_asd_entries
    original_lock = EpisodeRepository.lock

    async def pausing_gated(self: TrackAsd, **kwargs: Any) -> Any:
        entered.set()
        await release.wait()
        return await original_gated(self, **kwargs)

    async def tracking_lock(self: EpisodeRepository, episode_id: UUID) -> Episode:
        lock_calls.append(episode_id)
        if len(lock_calls) == 2:
            loser_at_lock.set()
        return await original_lock(self, episode_id)

    monkeypatch.setattr(TrackAsd, "_read_gated_asd_entries", pausing_gated)
    monkeypatch.setattr(EpisodeRepository, "lock", tracking_lock)
    show_id: Any = None
    episode_id: Any = None
    angle_refs: list[_SourceRef] = []
    track_refs: list[_TrackRef] = []
    program_track_id: Any = None
    other_track_id: Any = None
    try:
        async with maker() as setup:
            show = Show(name=f"ASD publish race {new_uuid7().hex[:8]}", language="he")
            setup.add(show)
            await setup.flush()
            episode = Episode(show_id=show.id, title="ASD publish race")
            setup.add(episode)
            await setup.flush()
            program_source = Source(
                episode_id=episode.id,
                kind="angle",
                key="cam0",
                path="angles/cam0.mp4",
                role="program",
            )
            other_source = Source(
                episode_id=episode.id,
                kind="angle",
                key="cam1",
                path="angles/cam1.mp4",
                role="angle",
            )
            setup.add_all([program_source, other_source])
            await setup.flush()
            program_track = FaceTrack(
                episode_id=episode.id,
                source_id=program_source.id,
                start_s=0.0,
                end_s=1.0,
                cx=0.5,
                cy=0.4,
                w=0.2,
                h=0.2,
                cluster="cam0:c1",
                quality=0.7,
            )
            other_track = FaceTrack(
                episode_id=episode.id,
                source_id=other_source.id,
                start_s=0.0,
                end_s=1.0,
                cx=0.5,
                cy=0.4,
                w=0.2,
                h=0.2,
                cluster="cam1:c1",
                quality=0.7,
            )
            setup.add_all([program_track, other_track])
            await setup.commit()
            show_id, episode_id = show.id, episode.id
            program_track_id, other_track_id = program_track.id, other_track.id
            angle_refs = [_SourceRef.of(program_source), _SourceRef.of(other_source)]
            track_refs = [_TrackRef.of(program_track), _TrackRef.of(other_track)]
        program_id = angle_refs[0].id

        def entry(source_id: UUID, track_id: UUID, scores: list[float]) -> dict[str, Any]:
            return {
                "source_id": str(source_id),
                "track_id": str(track_id),
                "start_s": 0.0,
                "end_s": len(scores) / 25,
                "fps": 25,
                "frame_scores": scores,
            }

        async def publish_program() -> None:
            async with maker() as session:
                await TrackService(
                    UnitOfWork(session), datasets_dir=datasets, store=store
                )._publish_asd_union(
                    episode_id,
                    root=tmp_path / "scratch",
                    prefix=prefix,
                    angles=angle_refs,
                    program_id=program_id,
                    track_refs=track_refs,
                    new_frame_entries=[entry(program_id, program_track_id, [0.2, 0.8])],
                    new_scores={str(program_track_id): 0.5},
                    writer_scope="program",
                    writer_fingerprint=_asd_resume_fingerprint(
                        [track_refs[0]], duration_s=duration_s, scope="program"
                    ),
                    duration_s=duration_s,
                    partial_filename=_ASD_PARTIAL_FILENAMES["program"],
                )

        async def publish_others() -> None:
            async with maker() as session:
                await TrackService(
                    UnitOfWork(session), datasets_dir=datasets, store=store
                )._publish_asd_union(
                    episode_id,
                    root=tmp_path / "scratch",
                    prefix=prefix,
                    angles=angle_refs,
                    program_id=program_id,
                    track_refs=track_refs,
                    new_frame_entries=[entry(angle_refs[1].id, other_track_id, [0.4])],
                    new_scores={str(other_track_id): 0.4},
                    writer_scope="others",
                    writer_fingerprint=_asd_resume_fingerprint(
                        [track_refs[1]], duration_s=duration_s, scope="others"
                    ),
                    duration_s=duration_s,
                    partial_filename=_ASD_PARTIAL_FILENAMES["others"],
                )

        task_a = asyncio.create_task(publish_program())
        await asyncio.wait_for(entered.wait(), timeout=10)
        task_b = asyncio.create_task(publish_others())
        # Event, not a sleep: B has reached its lock attempt while A is
        # still paused inside its publish holding the episode lock.
        await asyncio.wait_for(loser_at_lock.wait(), timeout=10)
        release.set()
        await asyncio.wait_for(asyncio.gather(task_a, task_b), timeout=30)
    finally:
        release.set()
        async with maker() as cleanup:
            stored_show = await cleanup.get(Show, show_id) if show_id else None
            if stored_show is not None:
                await cleanup.delete(stored_show)
                await cleanup.commit()

    payload = json.loads(store.objects[analysis_key(prefix, "asd.json")])
    assert [item["track_id"] for item in payload["tracks"]] == [
        str(program_track_id),
        str(other_track_id),
    ]
    assert payload["tracks"][0]["frame_scores"] == [0.2, 0.8]
    assert payload["scores"] == [
        {"track_id": str(program_track_id), "score": pytest.approx(0.5)},
        {"track_id": str(other_track_id), "score": pytest.approx(0.4)},
    ]
    assert payload["fingerprint"] == _asd_resume_fingerprint(
        track_refs, duration_s=duration_s, scope="all"
    )


async def test_detect_asd_others_then_program_preserves_both_entry_sets(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=2, mics=1)
    angles = sorted(
        (source for source in episode.sources if source.kind == "angle"),
        key=lambda source: source.key,
    )
    program = next(source for source in angles if source.role == "program")
    other = next(source for source in angles if source.id != program.id)
    program_track = await _face_track(uow, episode, start_s=0.0, end_s=1.0, source=program)
    other_track = await _face_track(uow, episode, start_s=0.0, end_s=2.0, source=other)
    turn = await _stored_turn(uow, episode)
    await uow.commit()
    apply_settings(monkeypatch, asd_smoothing_frames=1)
    scorer = FakeAsdScorer()
    scorer.frames = {
        (program.id, 0.0): [0.2, 0.8],
        (other.id, 0.0): [0.2, 0.4, 0.6],
    }
    _patch_asd_front_end(monkeypatch, scorer)
    service = TrackService(uow, datasets_dir=datasets, store=store)
    from app.services.tracks import _asd_resume_fingerprint

    track_refs = [
        _TrackRef.of(track)
        for track in await uow.repo(FaceTrackRepository).list_for_episode(episode.id)
    ]

    # Others completes first (operator-chosen standalone order): the
    # payload carries others only, honestly fingerprinted as others.
    await service.detect_asd(episode.id, scope="others")
    payload = _asd_payload(store, angles[0])
    assert [entry["track_id"] for entry in payload["tracks"]] == [str(other_track.id)]
    assert payload["fingerprint"] == _asd_resume_fingerprint(
        [ref for ref in track_refs if ref.source_id == other.id],
        duration_s=episode.duration_s,
        scope="others",
    )
    assert turn.asd_score is None

    # Program second: its publish is union-preserving, so the completed
    # others work survives and the joint payload claims the all fp.
    await service.detect_asd(episode.id, scope="program")
    payload = _asd_payload(store, angles[0])
    expected_order = [program_track if angle.id == program.id else other_track for angle in angles]
    assert [entry["track_id"] for entry in payload["tracks"]] == [
        str(track.id) for track in expected_order
    ]
    assert payload["fingerprint"] == _asd_resume_fingerprint(
        track_refs, duration_s=episode.duration_s, scope="all"
    )
    assert turn.asd_score == pytest.approx(0.8)
    assert turn.face_track_id == program_track.id

    # A program re-run over the union leaves the fused turns unchanged.
    fused = (turn.asd_score, turn.face_track_id)
    await service.detect_asd(episode.id, scope="program")
    stored = await uow.repo(SpeakerTurnRepository).require(turn.id)
    assert (stored.asd_score, stored.face_track_id) == fused
    payload = _asd_payload(store, angles[0])
    assert [entry["track_id"] for entry in payload["tracks"]] == [
        str(track.id) for track in expected_order
    ]


async def test_detect_asd_merge_drops_entries_after_fingerprint_change(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=2, mics=1)
    angles = sorted(
        (source for source in episode.sources if source.kind == "angle"),
        key=lambda source: source.key,
    )
    program = next(source for source in angles if source.role == "program")
    other = next(source for source in angles if source.id != program.id)
    program_track = await _face_track(uow, episode, start_s=0.0, end_s=1.0, source=program)
    other_track = await _face_track(uow, episode, start_s=0.0, end_s=2.0, source=other)
    turn = await _stored_turn(uow, episode)
    await uow.commit()
    apply_settings(monkeypatch, asd_smoothing_frames=1)
    scorer = FakeAsdScorer()
    scorer.frames = {
        (program.id, 0.0): [0.2, 0.8],
        (other.id, 0.0): [0.4],
    }
    _patch_asd_front_end(monkeypatch, scorer)
    service = TrackService(uow, datasets_dir=datasets, store=store)
    from app.services.tracks import _asd_resume_fingerprint

    await service.detect_asd(episode.id, scope="program")

    # A score-affecting settings change between scopes gates the
    # carried program entries out: the others merge must not claim a
    # joint all-scope generation over stale program scores.
    apply_settings(monkeypatch, asd_device="cuda:9")
    track_refs = [
        _TrackRef.of(track)
        for track in await uow.repo(FaceTrackRepository).list_for_episode(episode.id)
    ]
    await service.detect_asd(episode.id, scope="others")
    payload = _asd_payload(store, angles[0])
    assert [entry["track_id"] for entry in payload["tracks"]] == [str(other_track.id)]
    assert payload["fingerprint"] == _asd_resume_fingerprint(
        [ref for ref in track_refs if ref.source_id == other.id],
        duration_s=episode.duration_s,
        scope="others",
    )

    # Re-running program under the new settings completes the union.
    await service.detect_asd(episode.id, scope="program")
    payload = _asd_payload(store, angles[0])
    assert {entry["track_id"] for entry in payload["tracks"]} == {
        str(program_track.id),
        str(other_track.id),
    }
    assert payload["fingerprint"] == _asd_resume_fingerprint(
        track_refs, duration_s=episode.duration_s, scope="all"
    )
    assert turn.asd_score == pytest.approx(0.8)
    assert turn.face_track_id == program_track.id


async def test_detect_asd_merge_drops_tampered_carried_entries(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=2, mics=1)
    angles = sorted(
        (source for source in episode.sources if source.kind == "angle"),
        key=lambda source: source.key,
    )
    program = next(source for source in angles if source.role == "program")
    other = next(source for source in angles if source.id != program.id)
    await _face_track(uow, episode, start_s=0.0, end_s=1.0, source=program)
    other_track = await _face_track(uow, episode, start_s=0.0, end_s=2.0, source=other)
    apply_settings(monkeypatch, asd_smoothing_frames=1)
    scorer = FakeAsdScorer()
    scorer.frames = {
        (program.id, 0.0): [0.2, 0.8],
        (other.id, 0.0): [0.4],
    }
    _patch_asd_front_end(monkeypatch, scorer)
    service = TrackService(uow, datasets_dir=datasets, store=store)
    await service.detect_asd(episode.id, scope="program")

    # Tamper with the published program entry's source: fingerprint
    # still matches, but entry validation must drop it on merge.
    prefix = f"datasets/{_workspace_of(angles[0])}" if _workspace_of(angles[0]) else "datasets"
    key = analysis_key(prefix, "asd.json")
    tampered = json.loads(store.objects[key])
    tampered["tracks"][0]["source_id"] = str(new_uuid7())
    store.objects[key] = json.dumps(tampered).encode("utf-8")

    await service.detect_asd(episode.id, scope="others")
    payload = _asd_payload(store, angles[0])
    assert [entry["track_id"] for entry in payload["tracks"]] == [str(other_track.id)]


async def test_detect_asd_others_after_program_failure_preserves_error(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=2, mics=1)
    angles = sorted(
        (source for source in episode.sources if source.kind == "angle"),
        key=lambda source: source.key,
    )
    program = next(source for source in angles if source.role == "program")
    other = next(source for source in angles if source.id != program.id)
    program_track = await _face_track(uow, episode, start_s=0.0, end_s=1.0, source=program)
    other_track = await _face_track(uow, episode, start_s=0.0, end_s=2.0, source=other)
    turn = await _stored_turn(uow, episode, asd_score=0.7, face_track_id=program_track.id)
    await uow.commit()
    apply_settings(monkeypatch, asd_smoothing_frames=1)

    def broken(_self: TrackService, _providers: Any) -> None:
        raise RuntimeError("bad ASD artifact")

    monkeypatch.setattr(TrackService, "_make_asd_scorer", broken)
    service = TrackService(uow, datasets_dir=datasets, store=store)
    with pytest.raises(RuntimeError, match="bad ASD artifact"):
        await service.detect_asd(episode.id, scope="program")
    payload = _asd_payload(store, angles[0])
    assert payload["error"] == {"type": "RuntimeError", "message": "bad ASD artifact"}
    stored = await uow.repo(SpeakerTurnRepository).require(turn.id)
    assert stored.asd_score is None
    assert stored.face_track_id is None

    # Others after the program failure: entries are kept, the error
    # signal is preserved (others cannot cure it), and the fingerprint
    # honestly claims only the others generation.
    scorer = FakeAsdScorer()
    scorer.frames = {
        (program.id, 0.0): [0.2, 0.8],
        (other.id, 0.0): [0.4],
    }
    _patch_asd_front_end(monkeypatch, scorer)
    from app.services.tracks import _asd_resume_fingerprint

    await service.detect_asd(episode.id, scope="others")
    payload = _asd_payload(store, angles[0])
    assert payload["error"]["type"] == "RuntimeError"
    assert [entry["track_id"] for entry in payload["tracks"]] == [str(other_track.id)]
    assert payload["scores"] == [{"track_id": str(other_track.id), "score": pytest.approx(0.4)}]
    track_refs = [
        _TrackRef.of(track)
        for track in await uow.repo(FaceTrackRepository).list_for_episode(episode.id)
    ]
    assert payload["fingerprint"] == _asd_resume_fingerprint(
        [ref for ref in track_refs if ref.source_id == other.id],
        duration_s=episode.duration_s,
        scope="others",
    )
    # Backfill keeps failing loudly while the error signal stands.
    with pytest.raises(InvalidOperationError, match="failed ASD run"):
        await service.backfill_asd_face_tracks(episode.id)

    # A successful program publish clears the error and completes the
    # union (the preserved others entries gate through).
    await service.detect_asd(episode.id, scope="program")
    payload = _asd_payload(store, angles[0])
    assert "error" not in payload
    assert {entry["track_id"] for entry in payload["tracks"]} == {
        str(program_track.id),
        str(other_track.id),
    }
    assert payload["fingerprint"] == _asd_resume_fingerprint(
        track_refs, duration_s=episode.duration_s, scope="all"
    )
    assert turn.asd_score == pytest.approx(0.8)
    assert turn.face_track_id == program_track.id


async def test_detect_asd_program_fuse_failure_keeps_partial_for_resume(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=1)
    angle = next(source for source in episode.sources if source.kind == "angle")
    tracks = [
        await _face_track(
            uow,
            episode,
            start_s=float(start),
            end_s=float(start) + 1.0,
            source=angle,
        )
        for start in (0, 1)
    ]
    turn = await _stored_turn(uow, episode)
    await uow.commit()
    # Capture ids now: the publish rollback below expires ORM state.
    track_ids = [track.id for track in tracks]
    turn_id = turn.id
    from types import SimpleNamespace

    angle_ref = SimpleNamespace(path=angle.path, id=angle.id)  # type: ignore[arg-type]
    scorer = FakeAsdScorer()
    scorer.frames = {(angle.id, 0.0): [0.1], (angle.id, 1.0): [0.2]}
    _patch_asd_front_end(monkeypatch, scorer)
    calls: list[float] = []
    _stub_resume_chunk_provider(monkeypatch, calls, {"at": None})
    service = TrackService(uow, datasets_dir=datasets, store=store)
    prefix = f"datasets/{_workspace_of(angle)}" if _workspace_of(angle) else "datasets"
    partial_key = analysis_key(prefix, "asd.program.partial.json")

    from app.services.track_asd import TrackAsd

    original_fuse = TrackAsd._fuse_asd

    async def raising_fuse(_self: Any, *_args: Any, **_kwargs: Any) -> int:
        raise RuntimeError("fuse exploded")

    monkeypatch.setattr(TrackAsd, "_fuse_asd", raising_fuse)
    with pytest.raises(RuntimeError, match="fuse exploded"):
        await service.detect_asd(episode.id, scope="program")

    # Scoring completed and its partial survived the publish failure:
    # the partial is deleted only after a successful fuse+commit.
    partial = json.loads(store.objects[partial_key])
    assert [entry["track_id"] for entry in partial["tracks"]] == [
        str(track_id) for track_id in track_ids
    ]
    payload = _asd_payload(store, angle_ref)  # type: ignore[arg-type]
    assert payload["error"]["type"] == "RuntimeError"

    monkeypatch.setattr(TrackAsd, "_fuse_asd", original_fuse)
    calls.clear()
    entries = await service.detect_asd(episode.id, scope="program")

    # Every track resumes from the partial; nothing is rescored.
    assert calls == []
    assert [entry["score"] for entry in entries] == pytest.approx([0.1, 0.2])
    assert partial_key not in store.objects
    payload = _asd_payload(store, angle_ref)  # type: ignore[arg-type]
    assert "error" not in payload
    assert [entry["track_id"] for entry in payload["tracks"]] == [
        str(track_id) for track_id in track_ids
    ]
    stored = await uow.repo(SpeakerTurnRepository).require(turn_id)
    assert stored.asd_score == pytest.approx(0.1)
    assert stored.face_track_id == track_ids[0]


async def test_embed_voices_writes_normalised_analysis_file(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=2)
    service = TrackService(uow, datasets_dir=datasets, store=store)
    await service.diarize(episode.id)

    apply_settings(monkeypatch, voice_backend="fake-voice")
    # The bundle's 1 s tones VAD to a 0.99 s interval, below the 1.0 s
    # production minimum; relax it here so the synthetic turns survive.
    apply_settings(monkeypatch, voice_min_window_s=0.5)
    with VOICE_EMBEDDERS.thawed():
        _add_backend(VOICE_EMBEDDERS, "fake-voice", FakeVoiceEmbedder)
        entries = await service.embed_voices(episode.id)

    assert len(entries) == 2
    assert {entry["cluster"] for entry in entries} == {"mic:mic0", "mic:mic1"}
    for entry in entries:
        assert entry["model"] == "fake-voice"
        assert entry["dim"] == 192
        assert np.linalg.norm(entry["vector"]) == pytest.approx(1.0, abs=1e-5)
        # Back-compat centroid fields keep names/types; ``windows`` is additive.
        assert set(entry) == {
            "cluster",
            "model",
            "dim",
            "quality",
            "vector",
            "window_stats",
            "windows",
        }
        assert 0.0 <= entry["quality"] <= 1.0
        assert entry["windows"]
        for window in entry["windows"]:
            assert set(window) == {
                "start_s",
                "end_s",
                "duration_s",
                "quality",
                "vector",
            }
            assert window["duration_s"] == pytest.approx(
                window["end_s"] - window["start_s"], abs=2e-4
            )
            assert 0.0 <= window["quality"] <= 1.0
            assert len(window["vector"]) == 192
            assert np.linalg.norm(window["vector"]) == pytest.approx(1.0, abs=1e-5)

    prefix = workspace_prefix_for(episode.workspace or "")
    payload = json.loads(store.objects[analysis_key(prefix, "voiceprints.json")])
    assert payload == entries
    assert await uow.repository(Voiceprint).count() == 0


def _turn(cluster: str, start_s: float, end_s: float, *, overlap: bool = False) -> SpeakerTurnData:
    return SpeakerTurnData(cluster=cluster, start_s=start_s, end_s=end_s, overlap=overlap)


def test_voice_windows_cut_flag_drop_and_spread_over_speech_timeline() -> None:
    turns = [
        _turn("mic:a", 0.0, 10.0),
        _turn("mic:a", 100.0, 112.0),
        _turn("mic:a", 200.0, 200.5),
    ]
    others = [_turn("mic:b", 4.0, 6.0)]
    windows = _voice_windows(
        turns, window_s=4.0, min_window_s=1.0, max_windows=24, other_turns=others
    )
    # Cut 0-4, 4-8, 8-10 | 100-104, 104-108, 108-112; the 0.5 s tail drops.
    assert [(w.start_s, w.end_s) for w in windows] == [
        (0.0, 4.0),
        (4.0, 8.0),
        (8.0, 10.0),
        (100.0, 104.0),
        (104.0, 108.0),
        (108.0, 112.0),
    ]
    # Only the 4-8 s window shares >0.05 s with the other cluster's turn.
    assert [w.overlap for w in windows] == [False, True, False, False, False, False]

    # Quantile selection over the speech timeline (22 s of speech, gaps
    # excluded): targets 0, 11, 22 land on the first, fourth and last cuts
    # even though wall-clock time would look for speech near 56 s/112 s.
    spread = _voice_windows(
        turns, window_s=4.0, min_window_s=1.0, max_windows=3, other_turns=others
    )
    assert [(w.start_s, w.end_s) for w in spread] == [
        (0.0, 4.0),
        (100.0, 104.0),
        (108.0, 112.0),
    ]
    assert [w.overlap for w in spread] == [False, False, False]


def test_voice_windows_turn_flag_and_min_duration_boundary() -> None:
    turns = [
        _turn("S0", 0.0, 4.0, overlap=True),
        _turn("S0", 10.0, 11.0),
        _turn("S0", 20.0, 20.999999),
    ]
    windows = _voice_windows(turns, window_s=4.0, min_window_s=1.0, max_windows=24)
    # The flagged turn taints its only window; exactly-minimum survives,
    # just-below-minimum (outside the float tolerance) drops.
    assert [(w.start_s, w.overlap) for w in windows] == [(0.0, True), (10.0, False)]


def test_voice_windows_join_gaps_snap_to_pauses_and_absorb_tails() -> None:
    # Gaps of 0.2 s and 0.3 s join into one segment [0, 9.5]; the first
    # cut targets 4.0 s but snaps to the 4.7 s pause boundary, so both
    # windows are pause-bounded and nothing is truncated.
    turns = [
        _turn("mic:a", 0.0, 2.5),
        _turn("mic:a", 2.7, 4.7),
        _turn("mic:a", 5.0, 9.5),
    ]
    batch = _voice_windows_detailed(turns, window_s=4.0, min_window_s=1.0, max_windows=24)
    assert [(w.start_s, w.end_s) for w in batch.windows] == [(0.0, 4.7), (4.7, 9.5)]
    assert [w.pause_bounded_end for w in batch.windows] == [True, True]
    assert batch.stats == {
        "segments": 1,
        "joined_turns": 2,
        "dropped_segments": 0,
        "candidates": 2,
        "truncated": 0,
        "pause_bounded_ends": 2,
        "selected": 2,
    }

    # A snapped cut at 4.8 s would strand a 0.7 s tail; it is absorbed
    # into the window instead of dropped as a sub-minimum cut.
    absorb = _voice_windows(
        [_turn("mic:a", 0.0, 4.8), _turn("mic:a", 5.0, 5.5)],
        window_s=4.0,
        min_window_s=1.0,
        max_windows=24,
    )
    assert [(w.start_s, w.end_s) for w in absorb] == [(0.0, 5.5)]

    # join_gap_s=0 disables joining: the two turns cut separately.
    split = _voice_windows(
        [_turn("mic:a", 0.0, 2.5), _turn("mic:a", 2.7, 4.7)],
        window_s=4.0,
        min_window_s=1.0,
        max_windows=24,
        join_gap_s=0.0,
    )
    assert [(w.start_s, w.end_s) for w in split] == [(0.0, 2.5), (2.7, 4.7)]


def test_voice_windows_detailed_stats_long_turn_and_dropped_segment() -> None:
    # One long turn: two full mid-speech cuts plus a short final window
    # that ends at the segment pause (not truncated). A separate
    # sub-minimum segment drops whole and is counted, not cut.
    batch = _voice_windows_detailed(
        [_turn("S0", 0.0, 10.0), _turn("S0", 20.0, 20.5)],
        window_s=4.0,
        min_window_s=1.0,
        max_windows=24,
    )
    assert [(w.start_s, w.end_s) for w in batch.windows] == [
        (0.0, 4.0),
        (4.0, 8.0),
        (8.0, 10.0),
    ]
    assert batch.stats["segments"] == 2
    assert batch.stats["dropped_segments"] == 1
    assert batch.stats["candidates"] == 3
    assert batch.stats["truncated"] == 0
    assert batch.stats["pause_bounded_ends"] == 1
    assert batch.stats["selected"] == 3


def test_voice_windows_join_preserves_overlap_flag() -> None:
    # A flagged constituent turn taints the joined window it feeds;
    # the window is kept (pooling weights it down), never dropped.
    windows = _voice_windows(
        [_turn("mic:a", 0.0, 2.0, overlap=True), _turn("mic:a", 2.2, 6.0)],
        window_s=4.0,
        min_window_s=1.0,
        max_windows=24,
    )
    assert [(w.start_s, w.end_s, w.overlap) for w in windows] == [
        (0.0, 4.0, True),
        (4.0, 6.0, False),
    ]


async def test_speaker_audit_marks_lost_when_mic_speech_has_no_turns(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=2)
    service = TrackService(uow, datasets_dir=datasets, store=store)
    await service.diarize(episode.id)
    person = await PersonService(uow).create(episode.show_id, "Lost Person")
    await PersonService(uow).add_mic(person.id, "mic0")
    # Materialised mic0 turns vanish (a diarizer dropped this speaker);
    # mic0 audio still contains speech the audit must see on its own.
    turns = await uow.repo(SpeakerTurnRepository).list_for_episode(episode.id)
    for turn in turns:
        if turn.cluster == "mic:mic0":
            await uow.session.delete(turn)
    await uow.commit()
    monkeypatch.setattr("app.services.tracks.AUDIT_MIN_DETECTED_SPEECH_S", 0.5)
    rows = await service.audit_episode_speakers(episode.id)
    row = next(item for item in rows if item.person_id == person.id)
    assert row.expected_speech_s > 0.5
    assert row.detected_speech_s == 0.0
    assert row.detected is False
    assert row.reason == "lost"


async def test_speaker_audit_reuses_cached_mic_truth(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=2)
    service = TrackService(uow, datasets_dir=datasets, store=store)
    # Diarize computes mic VAD and caches the intervals for later audits.
    await service.diarize(episode.id)

    from app.media.audio import decode_audio as real_decode

    calls = 0

    def counting_decode(path: object, **kwargs: object) -> object:
        nonlocal calls
        calls += 1
        return real_decode(path, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr("app.services.tracks.decode_audio", counting_decode)
    await service.audit_episode_speakers(episode.id)
    assert calls == 0

    # A VAD configuration change busts the fingerprint: recompute runs.
    apply_settings(monkeypatch, vad_energy_margin_db=settings.vad_energy_margin_db + 1.0)
    await service.audit_episode_speakers(episode.id)
    assert calls > 0


async def test_speaker_audit_aborts_on_partial_mic_failure(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=2)
    person = await PersonService(uow).create(episode.show_id, "Partial Person")
    await PersonService(uow).add_mic(person.id, "mic0")
    service = TrackService(uow, datasets_dir=datasets, store=store)
    await service.diarize(episode.id)

    repository = uow.repo(EpisodeSpeakerAuditRepository)
    before = await repository.list_for_episode(episode.id)
    assert len(before) == 1
    snapshot = [
        (
            row.person_id,
            row.expected_speech_s,
            row.detected_speech_s,
            row.detected,
            row.reason,
            row.updated_at,
        )
        for row in before
    ]

    # Force a cache miss, then fail only mic1's decode: the audit must
    # raise and leave the previously stored rows byte-identical.
    apply_settings(monkeypatch, vad_energy_margin_db=settings.vad_energy_margin_db + 1.0)
    mic1 = next(source for source in episode.sources if source.key == "mic1")

    from app.media.audio import decode_audio as real_decode

    def failing_decode(path: object, **kwargs: object) -> object:
        # Match mic1 by whichever shape the decode takes: cached FLAC
        # path carries the source id, bundle wav is named by mic key,
        # master stream carries the stream index.
        if (
            str(mic1.id) in str(path)
            or Path(str(path)).stem == mic1.key
            or (mic1.stream_index is not None and kwargs.get("stream_index") == mic1.stream_index)
        ):
            raise RuntimeError("boom")
        return real_decode(path, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr("app.services.tracks.decode_audio", failing_decode)
    with pytest.raises(InvalidOperationError):
        await service.audit_episode_speakers(episode.id)

    after = await repository.list_for_episode(episode.id)
    assert [
        (
            row.person_id,
            row.expected_speech_s,
            row.detected_speech_s,
            row.detected,
            row.reason,
            row.updated_at,
        )
        for row in after
    ] == snapshot


async def test_speaker_audit_writes_no_rows_when_all_mics_fail(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=2)
    service = TrackService(uow, datasets_dir=datasets, store=store)

    def always_fail(path: object, **kwargs: object) -> object:
        raise RuntimeError("boom")

    monkeypatch.setattr("app.services.tracks.decode_audio", always_fail)
    with pytest.raises(InvalidOperationError):
        await service.audit_episode_speakers(episode.id)
    assert await uow.repo(EpisodeSpeakerAuditRepository).list_for_episode(episode.id) == []


async def test_match_confirmation_recomputes_speaker_audit(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=2)
    service = TrackService(uow, datasets_dir=datasets, store=store)
    await service.diarize(episode.id)
    person = await PersonService(uow).create(episode.show_id, "Confirmed Person")
    monkeypatch.setattr("app.services.tracks.AUDIT_MIN_DETECTED_SPEECH_S", 0.5)

    async def recompute(episode_id: UUID) -> None:
        await TrackService(uow, datasets_dir=datasets, store=store).audit_episode_speakers(
            episode_id
        )

    matches = MatchService(uow, datasets_dir=datasets, store=store, audit_recomputer=recompute)
    await matches.upsert(episode.id, "mic:mic0", person_id=person.id, confirmed=True)
    stored = await uow.repo(EpisodeSpeakerAuditRepository).list_for_episode(episode.id)
    row = next(item for item in stored if item.person_id == person.id)
    assert row.detected_speech_s > 0.5
    assert row.expected_speech_s > 0.5
    assert row.reason == "ok"


def test_voice_window_quality_weights() -> None:
    assert _voice_window_quality(_VoiceWindow(0.0, 4.0), 4.0) == 1.0
    assert _voice_window_quality(_VoiceWindow(0.0, 2.0), 4.0) == 0.5
    assert _voice_window_quality(_VoiceWindow(0.0, 4.0, overlap=True), 4.0) == 0.35
    assert _voice_window_quality(_VoiceWindow(0.0, 2.0, overlap=True), 4.0) == 0.175


def test_pool_voice_windows_trims_lowest_quartile_and_renormalises() -> None:
    windows = [
        _VoiceWindow(0.0, 4.0),
        _VoiceWindow(4.0, 8.0),
        _VoiceWindow(8.0, 10.0),
        _VoiceWindow(12.0, 13.0),
    ]
    vectors = [
        np.array([1.0, 0.0]),
        np.array([2.0, 0.0]),
        np.array([0.8, 0.6]),
        np.array([0.0, 1.0]),
    ]
    pooled = _pool_voice_windows(vectors, windows, window_s=4.0)
    # 4 windows: the lowest-quartile cosine to the median vector (the
    # orthogonal outlier) is trimmed; weights 1, 1, 0.5 remain.
    assert pooled.kept_indices == (0, 1, 2)
    expected_mean = np.array([0.96, 0.12])
    expected_mean /= np.linalg.norm(expected_mean)
    assert pooled.vector == pytest.approx(expected_mean, abs=1e-6)
    assert float(np.linalg.norm(pooled.vector)) == pytest.approx(1.0, abs=1e-6)
    # Weighted mean of quality factors: (1 + 1 + 0.5*0.5) / 2.5 = 0.9,
    # times the evidence factor for 10 s surviving speech: 10 / (4*4) = 0.625.
    assert pooled.quality == pytest.approx(0.9 * 0.625)
    for unit in pooled.unit_vectors:
        assert float(np.linalg.norm(unit)) == pytest.approx(1.0, abs=1e-6)


def test_pool_voice_windows_overlap_weight_and_no_trim_below_four() -> None:
    windows = [_VoiceWindow(0.0, 4.0), _VoiceWindow(4.0, 8.0, overlap=True)]
    pooled = _pool_voice_windows(
        [np.array([1.0, 0.0]), np.array([0.0, 1.0])], windows, window_s=4.0
    )
    assert pooled.kept_indices == (0, 1)
    expected_mean = np.array([1.0, 0.35])
    expected_mean /= np.linalg.norm(expected_mean)
    assert pooled.vector == pytest.approx(expected_mean, abs=1e-6)
    # Weighted factor (1*1 + 0.35*0.35) / 1.35 times the evidence factor
    # for 8 s surviving speech: 8 / (4*4) = 0.5.
    assert pooled.quality == pytest.approx((1.1225 / 1.35) * 0.5)


def test_pool_voice_windows_quality_retains_evidence_amount() -> None:
    # A single 1 s window: weighted factor 0.25 (duration/window) times the
    # evidence factor 1 / (4*4) -- far below a full cluster even though the
    # window itself is clean. The intermediate weighted-mean-only quality
    # saturated at the weighted factor regardless of evidence amount.
    thin = _pool_voice_windows([np.array([1.0, 0.0])], [_VoiceWindow(0.0, 1.0)], window_s=4.0)
    assert thin.quality == pytest.approx(0.015625)
    assert thin.quality < 0.05

    # A single full-length window: weighted factor 1.0, evidence 4/16 = 0.25.
    single_full = _pool_voice_windows(
        [np.array([1.0, 0.0])], [_VoiceWindow(0.0, 4.0)], window_s=4.0
    )
    assert single_full.quality == pytest.approx(0.25)

    # A full 24-window cluster of identical clean windows saturates both
    # factors at 1.0 (trimming drops the earliest tied windows, leaving
    # 72 s of surviving speech, still saturating the evidence factor).
    full_windows = [_VoiceWindow(4.0 * index, 4.0 * index + 4.0) for index in range(24)]
    full = _pool_voice_windows([np.array([1.0, 0.0])] * 24, full_windows, window_s=4.0)
    assert full.quality == pytest.approx(1.0)
    assert thin.quality < full.quality / 10
    assert single_full.quality < full.quality / 2


def test_crosstalk_gate_keeps_only_dominant_windows() -> None:
    rate = 1000
    own = np.concatenate(
        [
            np.full(rate, 0.1),
            np.full(rate, 0.01),
            np.full(rate, 0.05),
        ]
    ).astype(np.float32)
    other = np.concatenate(
        [
            np.full(rate, 0.01),
            np.full(rate, 0.1),
            np.full(rate, 0.05),
        ]
    ).astype(np.float32)
    windows = [_VoiceWindow(0.0, 1.0), _VoiceWindow(1.0, 2.0), _VoiceWindow(2.0, 3.0)]

    # +6 dB: only the first window (own 20 dB above the other mic) survives;
    # the equal-level third window is not dominance.
    assert _apply_crosstalk_gate(windows, own, [other], 6.0, sample_rate=rate) == [windows[0]]
    # 0 dB keeps own >= loudest other, including the equal-level window.
    assert _apply_crosstalk_gate(windows, own, [other], 0.0, sample_rate=rate) == [
        windows[0],
        windows[2],
    ]
    # A negative gate relaxes below the other mic (-20 dB window now passes).
    assert _apply_crosstalk_gate(windows, own, [other], -30.0, sample_rate=rate) == windows
    # Silence floors finite instead of -inf.
    assert _window_dbfs(
        np.zeros(rate, dtype=np.float32), 0.0, 1.0, sample_rate=rate
    ) == pytest.approx(-240.0)
    # No competing mic decoded: the gate cannot judge and passes everything.
    assert _apply_crosstalk_gate(windows, own, [], 6.0, sample_rate=rate) == windows


async def test_embed_voices_crosstalk_gate_gates_every_mic_symmetrically(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=2)
    service = TrackService(uow, datasets_dir=datasets, store=store)
    await service.diarize(episode.id)

    apply_settings(monkeypatch, voice_backend="fake-voice")
    apply_settings(monkeypatch, voice_min_window_s=0.5)
    # Both bundle tones have the same level, so at +6 dB neither mic
    # dominates the other at any timestamp: every cluster drops out,
    # including mic0 - the first in sorted order, which lazy decoding
    # used to leave ungated. Pre-decoding makes the gate symmetric.
    apply_settings(monkeypatch, voice_crosstalk_gate_db=6.0)
    with VOICE_EMBEDDERS.thawed():
        _add_backend(VOICE_EMBEDDERS, "fake-voice", FakeVoiceEmbedder)
        entries = await service.embed_voices(episode.id)
    assert entries == []


async def test_diarize_task_runs_without_the_device_lock(
    uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import asynccontextmanager

    class FakeLockClient:
        def __init__(self) -> None:
            self.values: dict[str, bytes] = {}

        async def set(
            self, name: str, value: str, *, nx: bool = False, px: int | None = None
        ) -> bool | None:
            if nx and name in self.values:
                return None
            self.values[name] = value.encode()
            return True

        async def get(self, name: str) -> bytes | None:
            return self.values.get(name)

        async def eval(self, script: str, numkeys: int, *keys_and_args: str | int) -> int:
            key = str(keys_and_args[0])
            owner = str(keys_and_args[1])
            current = self.values.get(key)
            if current is None or current.decode() != owner:
                return 0
            if "pexpire" in script:
                return 1
            self.values.pop(key, None)
            return 1

    client = FakeLockClient()
    observed_locked: list[bool] = []

    class FakeTracks:
        def __init__(self, _uow: object) -> None:
            pass

        async def diarize(self, _episode_id: UUID, progress=None):  # noqa: ANN001
            observed_locked.append("lock:gpu:0" in client.values)
            return []

    @asynccontextmanager
    async def fake_open_uow() -> AsyncIterator[UnitOfWork]:
        yield uow

    async def no_progress(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr("app.queue.tasks.open_uow", fake_open_uow)
    monkeypatch.setattr("app.queue.tasks.TrackService", FakeTracks)
    monkeypatch.setattr("app.queue.tasks.report_progress", no_progress)

    ctx = {"redis": client, "job_id": str(new_uuid7())}
    await diarize_episode(ctx, str(new_uuid7()))

    # Diarization runs on the cpu queue without the GPU lock (sherpa
    # provider is never raised here), so no device lease is taken at all.
    assert observed_locked == [False]
    assert "lock:gpu:0" not in client.values


async def test_tracks_and_turns_api(
    client: AsyncClient,
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=2)
    apply_settings(monkeypatch, datasets_dir=datasets)

    from app.api.deps import get_track_service

    app.dependency_overrides[get_track_service] = lambda: TrackService(
        uow, datasets_dir=datasets, store=store
    )
    source = next(item for item in episode.sources if item.kind == "angle")
    track = await uow.repo(FaceTrackRepository).add(
        FaceTrack(
            episode_id=episode.id,
            source_id=source.id,
            start_s=0.2,
            end_s=0.8,
            cx=0.4,
            cy=0.3,
            w=0.2,
            h=0.2,
            cluster=f"{source.key}:c1",
            quality=0.9,
        )
    )
    await uow.repo(SpeakerTurnRepository).add(
        SpeakerTurn(
            episode_id=episode.id,
            cluster="mic:mic0",
            start_s=0.1,
            end_s=0.9,
            origin="model",
            confidence=1.0,
            overlap=True,
            asd_score=0.42,
            face_track_id=track.id,
        )
    )

    tracks = await client.get(f"/api/episodes/{episode.id}/tracks")
    assert tracks.status_code == 200
    body = tracks.json()
    assert body["total"] == 1
    assert body["items"][0]["cluster"] == f"{source.key}:c1"
    assert body["items"][0]["cx"] == pytest.approx(0.4)

    turns = await client.get(f"/api/episodes/{episode.id}/turns")
    assert turns.status_code == 200
    turn_body = turns.json()["items"][0]
    assert turn_body["cluster"] == "mic:mic0"
    assert turn_body["overlap"] is True
    assert turn_body["asd_score"] == pytest.approx(0.42)
    assert turn_body["face_track_id"] == str(track.id)
    # Thumbnail serving is covered by the datasets_workspaces keepers.


def _stored_transcript_payload() -> dict[str, Any]:
    """The exact shape TranscribeService._transcript_payload writes."""

    return {
        "version": 1,
        "backend": "faster-whisper",
        "model": "test-model",
        "language": "he",
        "duration_s": 12.5,
        "segments": [
            {"start_s": 0.0, "end_s": 1.25, "text": "שלום", "speaker": "mic:host"},
            {"start_s": 1.5, "end_s": 3.0, "text": "Hello there."},
        ],
    }


async def _set_transcript_generation(uow: UnitOfWork, episode_id: UUID, generation: int) -> None:
    row = await uow.repository(Episode).get(episode_id)
    assert row is not None
    row.transcript_generation = generation
    await uow.commit()


async def test_transcript_and_captions_api_serve_published_generation(
    client: AsyncClient,
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=1)
    apply_settings(monkeypatch, datasets_dir=datasets)

    from app.api.deps import get_track_service

    app.dependency_overrides[get_track_service] = lambda: TrackService(
        uow, datasets_dir=datasets, store=store
    )
    prefix = workspace_prefix_for(episode.workspace or "")
    payload = _stored_transcript_payload()
    srt = b"1\r\n00:00:00,000 --> 00:00:01,250\r\n\xd7\xa9\xd7\x9c\xd7\x95\xd7\x9d\r\n"
    await _set_transcript_generation(uow, episode.id, 1)
    store.objects[transcript_key(prefix, 1)] = json.dumps(payload, ensure_ascii=False).encode(
        "utf-8"
    )
    store.objects[captions_key(prefix, 1)] = srt

    transcript = await client.get(f"/api/episodes/{episode.id}/transcript")
    assert transcript.status_code == 200, transcript.text
    body = transcript.json()
    assert body["version"] == 1
    assert body["backend"] == "faster-whisper"
    assert body["model"] == "test-model"
    assert body["language"] == "he"
    assert body["duration_s"] == pytest.approx(12.5)
    assert body["segments"][0] == {
        "start_s": 0.0,
        "end_s": 1.25,
        "text": "שלום",
        "speaker": "mic:host",
        "person_id": None,
        "person_name": None,
        "speaker_confidence": None,
        "resolution_kind": None,
    }
    # The producer omits `speaker` when unlabelled; the schema answers null.
    assert body["segments"][1]["speaker"] is None
    assert body["segments"][1]["text"] == "Hello there."

    captions = await client.get(f"/api/episodes/{episode.id}/captions.srt")
    assert captions.status_code == 200, captions.text
    assert captions.headers["content-type"].startswith("text/plain")
    assert "charset=utf-8" in captions.headers["content-type"]
    disposition = captions.headers["content-disposition"]
    assert disposition.startswith("attachment;")
    assert "captions.srt" in disposition
    assert str(episode.id) in disposition
    assert captions.content == srt

    # Before any generation was published the legacy fixed keys are served.
    await _set_transcript_generation(uow, episode.id, 0)
    store.objects[analysis_key(prefix, "transcript.json")] = json.dumps(
        payload, ensure_ascii=False
    ).encode("utf-8")
    store.objects[analysis_key(prefix, "captions.srt")] = srt
    legacy = await client.get(f"/api/episodes/{episode.id}/transcript")
    assert legacy.status_code == 200, legacy.text
    assert legacy.json()["segments"][0]["text"] == "שלום"
    legacy_srt = await client.get(f"/api/episodes/{episode.id}/captions.srt")
    assert legacy_srt.status_code == 200
    assert legacy_srt.content == srt


async def test_transcript_and_captions_api_missing_artifacts_are_404(
    client: AsyncClient,
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=1)
    apply_settings(monkeypatch, datasets_dir=datasets)

    from app.api.deps import get_track_service

    app.dependency_overrides[get_track_service] = lambda: TrackService(
        uow, datasets_dir=datasets, store=store
    )

    for path in ("transcript", "captions.srt"):
        missing = await client.get(f"/api/episodes/{episode.id}/{path}")
        assert missing.status_code == 404, path
        assert missing.json()["code"] == "NotFoundError", path

    unknown_id = new_uuid7()
    for path in ("transcript", "captions.srt"):
        unknown = await client.get(f"/api/episodes/{unknown_id}/{path}")
        assert unknown.status_code == 404, path
        assert unknown.json()["code"] == "NotFoundError", path


async def test_transcript_api_malformed_json_is_a_mapped_error(
    client: AsyncClient,
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=1)
    apply_settings(monkeypatch, datasets_dir=datasets)

    from app.api.deps import get_track_service

    app.dependency_overrides[get_track_service] = lambda: TrackService(
        uow, datasets_dir=datasets, store=store
    )
    prefix = workspace_prefix_for(episode.workspace or "")
    key = analysis_key(prefix, "transcript.json")

    store.objects[key] = b"{not json"
    malformed = await client.get(f"/api/episodes/{episode.id}/transcript")
    assert malformed.status_code == 422
    assert malformed.json()["code"] == "InvalidOperationError"
    assert "transcript" in malformed.json()["detail"]

    # Valid JSON that does not match the producer shape is also mapped,
    # never a silent empty transcript.
    store.objects[key] = json.dumps({"segments": "nope"}).encode("utf-8")
    mis_shaped = await client.get(f"/api/episodes/{episode.id}/transcript")
    assert mis_shaped.status_code == 422
    assert mis_shaped.json()["code"] == "InvalidOperationError"

    async def failing_get_stream(_key: str) -> Any:
        raise StorageError("object storage operation failed")

    monkeypatch.setattr(store, "get_stream", failing_get_stream)
    storage_failure = await client.get(f"/api/episodes/{episode.id}/transcript")
    assert storage_failure.status_code == 500
    assert storage_failure.json()["code"] == "StorageError"


async def test_unknown_backend_fails_prod_startup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "env", "prod")
    apply_settings(monkeypatch, face_backend="typo")

    with pytest.raises(RuntimeError, match="backend check failed"):
        async with lifespan(app):
            pass


def test_face_sampling_covers_long_episodes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    apply_settings(monkeypatch, face_sample_every_s=2.0)
    apply_settings(monkeypatch, face_max_frames=40)
    apply_settings(monkeypatch, face_max_coverage_frames=600)

    assert _face_sampling(None) == (2.0, 40)
    assert _face_sampling(60.0) == (2.0, 40)

    every_s, frames = _face_sampling(5580.0)
    assert frames == 600
    assert every_s * frames >= 5580.0 - every_s
    assert every_s > 2.0
