"""Analysis services, track/turn APIs and task wiring."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import wave
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any
from uuid import UUID

import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient

from app.api.deps import get_uow
from app.config import Settings, settings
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
from app.models.source import Source
from app.models.speaker_turn import SpeakerTurn
from app.models.voiceprint import Voiceprint
from app.queue.registry import TASK_REGISTRY
from app.queue.tasks import backfill_asd_tracks, diarize_episode
from app.repositories.episode import SourceRepository
from app.repositories.track import FaceTrackRepository, SpeakerTurnRepository
from app.repositories.unit_of_work import UnitOfWork
from app.services.episodes import EpisodeService
from app.services.ingest import IngestService
from app.services.paths import analysis_key, captions_key, transcript_key, workspace_prefix_for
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
    _VoiceWindow,
    _window_dbfs,
)
from tests.fakes import FakeObjectStore
from tests.media_fixtures import make_bundle, make_video, require_ffmpeg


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


def _detection(
    frame: Frame, width: int, height: int, *, cx: float, score: float
) -> FaceDetection:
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


def _tracklet(
    index: int, timestamps: Sequence[float], *, cx: float = 0.5
) -> _Tracklet:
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


async def _stored_turn(
    uow: UnitOfWork, episode: Any, **fields: Any
) -> SpeakerTurn:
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
    monkeypatch.setattr(settings, "face_embed_backend", "fake-face")
    monkeypatch.setattr(
        "app.services.tracks._read_frame",
        lambda _path, _timestamp: np.zeros((120, 160, 3), dtype=np.uint8),
    )
    monkeypatch.setattr(
        "app.services.tracks._face_crop",
        lambda _image, _detection, size=(112, 112): np.full(
            (112, 112, 3), 128, dtype=np.uint8
        ),
    )
    monkeypatch.setattr(
        "app.services.tracks.laplacian_variance", variance or (lambda _crop: 100.0)
    )


class FakeDiarizer:
    name = "fake-diarizer"
    received_speakers: list[int | None] = []
    overlap = False

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        pass

    async def turns(
        self, _audio: Path, *, speakers: int | None = None
    ) -> list[SpeakerTurnData]:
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
        self.calls.append(
            (face_track.source_id, face_track.start_s, face_track.end_s)
        )
        return list(self.frames.get((face_track.source_id, face_track.start_s), []))


def _patch_asd_front_end(
    monkeypatch: pytest.MonkeyPatch, scorer: FakeAsdScorer
) -> list[Path]:
    """Stub the scorer and record audio decodes for detect_asd tests."""

    decodes: list[Path] = []

    async def fake_decode(path: Path, *, sample_rate: int) -> np.ndarray:
        assert sample_rate == 16_000
        decodes.append(Path(path))
        return np.zeros(sample_rate, dtype=np.float32)

    monkeypatch.setattr(
        TrackService, "_make_asd_scorer", lambda _self, _providers: scorer
    )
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
    episode = await IngestService(
        uow, datasets_dir=datasets, upload_dir=tmp_path / "uploads", store=store
    ).create_from_upload(
        show.id, "Analysis Episode", _upload_items(bundle), season_id=season.id
    )
    return episode, datasets, store


def test_analysis_tasks_are_registered_on_expected_queues() -> None:
    assert TASK_REGISTRY.get("detect_faces").queue == "cpu"
    for kind in ("diarize_episode", "embed_voices", "detect_asd", "embed_faces"):
        assert TASK_REGISTRY.get(kind).queue == "gpu:0"
    backfill = TASK_REGISTRY.get("backfill_asd_tracks")
    assert backfill.queue == "cpu"
    assert backfill.timeout_s == 600
    assert backfill.max_tries == 1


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
    monkeypatch.setattr(settings, "face_backend", "fake-face")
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


async def test_cluster_source_keeps_normalised_landmarks_of_best_detection(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=1)
    source = next(item for item in episode.sources if item.kind == "angle")
    service = TrackService(uow, datasets_dir=datasets, store=store)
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
    # The higher-score detection wins; pixel points are divided by the frame
    # size and clamped into 0..1.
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


async def test_cluster_source_keeps_co_visible_faces_separate(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    service = TrackService(uow, datasets_dir=tmp_path, store=FakeObjectStore())
    source = _angle_source()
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


async def test_cluster_source_follows_one_moving_face(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    service = TrackService(uow, datasets_dir=tmp_path, store=FakeObjectStore())
    source = _angle_source()
    every_s = 0.2
    frames = [_sampled_frame(index, every_s=every_s) for index in range(6)]
    detections = [
        _face(frame, cx=0.2 + 0.06 * index) for index, frame in enumerate(frames)
    ]

    drafts = service._cluster_source(source, frames, detections, every_s=every_s)

    assert len(drafts) == 1
    assert drafts[0].start_s == pytest.approx(0.0)
    assert drafts[0].end_s == pytest.approx(1.0)
    assert drafts[0].cx == pytest.approx(0.35)


async def test_cluster_source_keeps_a_face_seen_in_two_frames(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    service = TrackService(uow, datasets_dir=tmp_path, store=FakeObjectStore())
    source = _angle_source()
    frames = [_sampled_frame(0), _sampled_frame(1)]
    detections = [_face(frame, cx=0.5) for frame in frames]

    drafts = service._cluster_source(source, frames, detections, every_s=0.2)

    assert len(drafts) == 1
    assert drafts[0].start_s == pytest.approx(0.0)
    assert drafts[0].end_s == pytest.approx(0.2)


async def test_cluster_source_keeps_simultaneous_tracklets_apart(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    service = TrackService(uow, datasets_dir=tmp_path, store=FakeObjectStore())
    source = _angle_source()
    frames = [_sampled_frame(0), _sampled_frame(1)]
    # Two detections per frame at the same position: two tracklets whose
    # intervals overlap, so agglomeration must not merge them.
    detections = [_face(frame, cx=0.5) for frame in frames for _ in range(2)]

    drafts = service._cluster_source(source, frames, detections, every_s=0.2)

    assert len(drafts) == 2
    assert [draft.cx for draft in drafts] == pytest.approx([0.5, 0.5])


async def test_cluster_source_merges_same_face_across_a_gap(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    service = TrackService(uow, datasets_dir=tmp_path, store=FakeObjectStore())
    source = _angle_source()
    # The 0.6 s gap exceeds 2 x 0.2 s, so these are two tracklets; they never
    # overlap in time, so agglomeration joins them back into one track.
    frames = [_sampled_frame(0), _sampled_frame(3)]
    detections = [_face(frame, cx=0.5) for frame in frames]

    drafts = service._cluster_source(source, frames, detections, every_s=0.2)

    assert len(drafts) == 1
    assert drafts[0].start_s == pytest.approx(0.0)
    assert drafts[0].end_s == pytest.approx(0.6)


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


async def test_cluster_source_track_fields_use_documented_statistics(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    service = TrackService(uow, datasets_dir=tmp_path, store=FakeObjectStore())
    source = _angle_source()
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
    # Quality is the maximum score; landmarks and frame size come from the
    # highest-score detection (frame 1 here).
    assert draft.quality == pytest.approx(0.95)
    assert draft.landmarks == [[0.5, 0.2]] * 5
    assert (draft.frame_width, draft.frame_height) == (200, 150)
    # Stored detections keep every member in timestamp order, normalised,
    # with each detection's own landmarks (frame 0: (80, 60) on 160x120).
    assert draft.detections is not None
    assert [entry["ts"] for entry in draft.detections] == pytest.approx([0.0, 0.2, 0.4])
    assert [entry["cx"] for entry in draft.detections] == pytest.approx(
        [0.50, 0.51, 0.52]
    )
    assert [entry["score"] for entry in draft.detections] == pytest.approx(
        [0.80, 0.95, 0.90]
    )
    assert draft.detections[0]["landmarks"] == [[0.5, 0.5]] * 5
    assert draft.detections[1]["landmarks"] == [[0.5, 0.2]] * 5


async def test_cluster_source_keeps_a_single_detection_source(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    service = TrackService(uow, datasets_dir=tmp_path, store=FakeObjectStore())
    source = _angle_source()
    frames = [_sampled_frame(0)]

    drafts = service._cluster_source(
        source, frames, [_face(frames[0], cx=0.5)], every_s=0.2
    )

    assert len(drafts) == 1
    assert drafts[0].cx == pytest.approx(0.5)


async def test_cluster_source_drops_a_lone_detection_among_many(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    service = TrackService(uow, datasets_dir=tmp_path, store=FakeObjectStore())
    source = _angle_source()
    frames = [_sampled_frame(index) for index in range(3)]
    detections = [
        _face(frames[0], cx=0.5),
        _face(frames[1], cx=0.5),
        _face(frames[0], cx=0.8),
    ]

    drafts = service._cluster_source(source, frames, detections, every_s=0.2)

    assert len(drafts) == 1
    assert drafts[0].cx == pytest.approx(0.5)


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
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=1)
    track = await _face_track(uow, episode, start_s=start_s, end_s=end_s)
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
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=1)
    track = await _face_track(uow, episode, start_s=0.0, end_s=10.0)
    detector = SamplingFaceDetector(scores=[0.9, 0.9, 0.5, 0.9, 0.9])
    embedder = FakeFaceEmbedder()
    calls = {"count": 0}

    def variance(_crop: np.ndarray) -> float:
        calls["count"] += 1
        return 0.0 if calls["count"] == 2 else 100.0

    _patch_face_pipeline(monkeypatch, detector, embedder, variance=variance)
    monkeypatch.setattr(settings, "face_blur_min_variance", 30.0)
    monkeypatch.setattr(settings, "face_embed_samples", 5)

    updated = await TrackService(uow, datasets_dir=datasets, store=store).embed_faces(episode.id)

    assert updated == [track.id]
    # Five samples: one low score and one blurred crop are dropped.
    assert len(embedder.batches[0]) == 3


async def test_embed_faces_leaves_a_track_without_accepted_samples_empty(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=1)
    track = await _face_track(uow, episode, start_s=0.0, end_s=10.0)
    detector = SamplingFaceDetector(scores=[0.2] * 5)
    embedder = FakeFaceEmbedder()
    _patch_face_pipeline(monkeypatch, detector, embedder)
    monkeypatch.setattr(settings, "face_embed_samples", 5)

    updated = await TrackService(uow, datasets_dir=datasets, store=store).embed_faces(episode.id)

    assert updated == []
    assert track.embedding is None
    assert track.embedding_model is None
    assert track.embedding_dim is None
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
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=1)
    track = await _face_track(uow, episode, start_s=0.0, end_s=1.0)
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
    monkeypatch.setattr(settings, "face_embed_samples", 2)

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
    monkeypatch.setattr(settings, "face_embed_backend", None)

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


async def test_embed_faces_inference_runs_without_an_open_transaction(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=1)
    track = await _face_track(uow, episode, start_s=0.0, end_s=1.0)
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
    monkeypatch.setattr(
        TrackService, "_make_face_embedder", lambda _self: ProbingEmbedder()
    )

    updated = await TrackService(uow, datasets_dir=datasets, store=store).embed_faces(episode.id)

    assert updated == [track.id]
    assert constructed == [False]
    assert observed
    assert not any(observed)
    stored = await uow.repo(FaceTrackRepository).require(track.id)
    assert stored.embedding is not None


async def test_embed_faces_without_tracks_closes_the_read_phase(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=1)
    _patch_face_pipeline(monkeypatch, SamplingFaceDetector(), FakeFaceEmbedder())

    updated = await TrackService(uow, datasets_dir=datasets, store=store).embed_faces(episode.id)

    assert updated == []
    assert not uow.session.in_transaction()


async def _analyze_episode(uow: UnitOfWork) -> Any:
    """An episode with one angle source but no media, for stubbed pipelines."""

    show = await ShowService(uow).create(f"Analyze {new_uuid7().hex[:8]}")
    season, _count = await SeasonService(uow).create(show.id, "Season 1")
    episode = await EpisodeService(uow).create(
        show.id, "Analyze Episode", season_id=season.id
    )
    uow.session.add(
        Source(episode_id=episode.id, kind="angle", key="cam0", path="cam0.mp4")
    )
    await uow.commit()
    return episode


def _patch_analysis_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    *,
    tracks: list[Any],
    embed: list[UUID] | Exception | None = None,
    turns: list[Any] | None = None,
    asd: list[dict[str, Any]] | Exception | None = None,
) -> dict[str, list[Any]]:
    """Stub every analyze stage and record which ones ran."""

    calls: dict[str, list[Any]] = {
        "detect": [],
        "embed": [],
        "diarize": [],
        "voices": [],
        "asd": [],
    }

    async def fake_detect(
        _self: TrackService, episode_id: UUID, progress: Any = None
    ) -> list[Any]:
        calls["detect"].append(episode_id)
        if progress is not None:
            await progress(0.05, "detect")
            await progress(0.99, "detect")
        return tracks

    async def fake_embed(
        _self: TrackService, episode_id: UUID, progress: Any = None
    ) -> list[UUID]:
        calls["embed"].append(episode_id)
        if isinstance(embed, Exception):
            raise embed
        if progress is not None:
            await progress(0.05, "embed")
            await progress(0.95, "embed")
        return embed if embed is not None else []

    async def fake_diarize(
        _self: TrackService, episode_id: UUID, progress: Any = None
    ) -> list[Any]:
        calls["diarize"].append(episode_id)
        if progress is not None:
            await progress(0.2, "diarize")
        return list(turns or [])

    async def fake_voices(
        _self: TrackService, episode_id: UUID, progress: Any = None
    ) -> list[Any]:
        calls["voices"].append(episode_id)
        if progress is not None:
            await progress(0.05, "voices")
        return []

    async def fake_asd(
        _self: TrackService, episode_id: UUID, progress: Any = None
    ) -> list[dict[str, Any]]:
        calls["asd"].append(episode_id)
        if isinstance(asd, Exception):
            raise asd
        if progress is not None:
            await progress(0.1, "asd")
        return list(asd or [])

    monkeypatch.setattr(TrackService, "detect_faces", fake_detect)
    monkeypatch.setattr(TrackService, "embed_faces", fake_embed)
    monkeypatch.setattr(TrackService, "diarize", fake_diarize)
    monkeypatch.setattr(TrackService, "embed_voices", fake_voices)
    monkeypatch.setattr(TrackService, "detect_asd", fake_asd)
    return calls


async def test_analyze_runs_face_embedding_automatically(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    episode = await _analyze_episode(uow)
    track_id = new_uuid7()
    model = tmp_path / "sface.onnx"
    model.write_bytes(b"fake model")
    monkeypatch.setattr(settings, "face_embed_backend", "sface")
    monkeypatch.setattr(settings, "face_embed_model_path", model)
    calls = _patch_analysis_pipeline(
        monkeypatch, tracks=[object()], embed=[track_id]
    )
    values: list[float] = []

    async def progress(value: float, _message: str) -> None:
        values.append(value)

    result = await TrackService(uow, store=FakeObjectStore()).analyze(episode.id, progress=progress)

    assert calls["embed"] == [episode.id]
    assert result["face_embed_count"] == 1
    assert result["face_embed_error"] is None
    assert result["track_count"] == 1
    # The face-identity segment sits between detection and diarization.
    assert values == sorted(values)


async def test_analyze_skips_face_embedding_without_the_artifact(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    episode = await _analyze_episode(uow)
    monkeypatch.setattr(settings, "face_embed_backend", "sface")
    monkeypatch.setattr(settings, "face_embed_model_path", tmp_path / "absent.onnx")
    calls = _patch_analysis_pipeline(monkeypatch, tracks=[object()])

    result = await TrackService(uow, store=FakeObjectStore()).analyze(episode.id)

    assert calls["embed"] == []
    assert result["face_embed_count"] == 0
    assert result["face_embed_error"] is None
    # A missing artifact must not stop the rest of the analysis.
    assert calls["diarize"] == [episode.id]
    assert calls["voices"] == [episode.id]


async def test_analyze_records_face_embedding_failure_and_continues(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    episode = await _analyze_episode(uow)
    model = tmp_path / "sface.onnx"
    model.write_bytes(b"fake model")
    monkeypatch.setattr(settings, "face_embed_backend", "sface")
    monkeypatch.setattr(settings, "face_embed_model_path", model)
    calls = _patch_analysis_pipeline(
        monkeypatch, tracks=[object()], embed=RuntimeError("bad artifact")
    )

    result = await TrackService(uow, store=FakeObjectStore()).analyze(episode.id)

    assert calls["embed"] == [episode.id]
    assert result["face_embed_count"] == 0
    assert result["face_embed_error"] == "RuntimeError: bad artifact"
    assert calls["diarize"] == [episode.id]
    assert calls["voices"] == [episode.id]


async def test_analyze_face_embedding_error_carries_no_host_path(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    episode = await _analyze_episode(uow)
    model = tmp_path / "sface.onnx"
    model.write_bytes(b"fake model")
    monkeypatch.setattr(settings, "face_embed_backend", "sface")
    monkeypatch.setattr(settings, "face_embed_model_path", model)
    leak = tmp_path / "datasets" / "models" / "sface.onnx"
    _patch_analysis_pipeline(
        monkeypatch,
        tracks=[object()],
        embed=RuntimeError(f"SFace model file is missing: {leak}"),
    )

    monkeypatch.setattr(logging.getLogger("dossier.tracks"), "disabled", False)
    with caplog.at_level(logging.WARNING, logger="dossier.tracks"):
        result = await TrackService(uow, store=FakeObjectStore()).analyze(episode.id)

    assert result["face_embed_count"] == 0
    assert result["face_embed_error"] == "RuntimeError: SFace model file is missing: <path>"
    assert str(tmp_path) not in caplog.text
    assert "<path>" in caplog.text


async def test_analyze_skips_face_embedding_when_it_is_disabled(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    episode = await _analyze_episode(uow)
    model = tmp_path / "sface.onnx"
    model.write_bytes(b"fake model")
    monkeypatch.setattr(settings, "face_embed_backend", None)
    monkeypatch.setattr(settings, "face_embed_model_path", model)
    calls = _patch_analysis_pipeline(monkeypatch, tracks=[object()])

    result = await TrackService(uow, store=FakeObjectStore()).analyze(episode.id)

    assert calls["embed"] == []
    assert result["face_embed_count"] == 0
    assert result["face_embed_error"] is None


@pytest.mark.parametrize("configured", [True, False])
async def test_analyze_resolves_include_asd_from_settings(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    configured: bool,
) -> None:
    episode = await _analyze_episode(uow)
    monkeypatch.setattr(settings, "include_asd", configured)
    calls = _patch_analysis_pipeline(
        monkeypatch,
        tracks=[object()],
        turns=[object()],
        asd=[{"track_id": "track", "score": 0.5}] if configured else None,
    )

    result = await TrackService(uow, store=FakeObjectStore()).analyze(episode.id)

    assert calls["asd"] == ([episode.id] if configured else [])
    assert result["asd_count"] == (1 if configured else 0)
    assert result["asd_error"] is None


async def test_analyze_explicit_false_skips_asd_without_clearing(
    uow: UnitOfWork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    episode = await _analyze_episode(uow)
    monkeypatch.setattr(settings, "include_asd", True)
    turn = await _stored_turn(uow, episode, asd_score=0.5)
    await uow.commit()
    calls = _patch_analysis_pipeline(
        monkeypatch, tracks=[object()], turns=[object()]
    )

    result = await TrackService(uow, store=FakeObjectStore()).analyze(episode.id, include_asd=False)

    assert calls["asd"] == []
    assert result["asd_count"] == 0
    assert result["asd_error"] is None
    stored = await uow.repo(SpeakerTurnRepository).require(turn.id)
    assert stored.asd_score == pytest.approx(0.5)


async def test_analyze_records_asd_failure_and_clears_stale_scores(
    uow: UnitOfWork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=1)
    track = await _face_track(uow, episode, start_s=0.0, end_s=1.0)
    turn = await _stored_turn(uow, episode, asd_score=0.7, face_track_id=track.id)
    await uow.commit()
    calls = _patch_analysis_pipeline(
        monkeypatch,
        tracks=[object()],
        turns=[object()],
        asd=RuntimeError("bad artifact"),
    )

    result = await TrackService(uow, datasets_dir=datasets, store=store).analyze(episode.id)

    assert calls["asd"] == [episode.id]
    assert result["asd_error"] == "RuntimeError: bad artifact"
    assert result["asd_count"] == 0
    # Every other stage still ran and reported.
    assert calls["diarize"] == [episode.id]
    assert calls["voices"] == [episode.id]
    assert result["turn_count"] == 1
    angle = next(source for source in episode.sources if source.kind == "angle")
    assert _asd_payload(store, angle) == {
        "error": {"type": "RuntimeError", "message": "bad artifact"},
        "scores": [],
        "tracks": [],
    }
    stored = await uow.repo(SpeakerTurnRepository).require(turn.id)
    assert stored.asd_score is None
    assert stored.face_track_id is None


async def test_analyze_asd_error_carries_no_host_path(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=1)
    await _stored_turn(uow, episode, asd_score=0.7)
    await uow.commit()
    leak = datasets / "models" / "asd.onnx"
    _patch_analysis_pipeline(
        monkeypatch,
        tracks=[object()],
        turns=[object()],
        asd=RuntimeError(f"cannot load ASD model {leak}"),
    )

    monkeypatch.setattr(logging.getLogger("dossier.tracks"), "disabled", False)
    with caplog.at_level(logging.WARNING, logger="dossier.tracks"):
        result = await TrackService(uow, datasets_dir=datasets, store=store).analyze(episode.id)

    assert result["asd_error"] == "RuntimeError: cannot load ASD model <path>"
    assert str(tmp_path) not in caplog.text
    assert "<path>" in caplog.text
    angle = next(source for source in episode.sources if source.kind == "angle")
    payload = _asd_payload(store, angle)
    assert payload == {
        "error": {"type": "RuntimeError", "message": "cannot load ASD model <path>"},
        "scores": [],
        "tracks": [],
    }
    assert str(tmp_path) not in json.dumps(payload)


async def test_analyze_keeps_asd_error_when_cleanup_fails(
    uow: UnitOfWork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=1)
    turn = await _stored_turn(uow, episode, asd_score=0.7)
    turn_id = turn.id
    await uow.commit()
    _patch_analysis_pipeline(
        monkeypatch,
        tracks=[object()],
        turns=[object()],
        asd=RuntimeError("bad artifact"),
    )
    warnings: list[str] = []
    monkeypatch.setattr(
        "app.services.tracks.logger.warning",
        lambda message, *args, **_kwargs: warnings.append(message % args),
    )

    leak = tmp_path / "datasets" / "episode" / "analysis" / "asd.json"

    async def failing_list(_self: SpeakerTurnRepository, _episode_id: UUID) -> list[Any]:
        raise RuntimeError(f"database is gone at {leak}")

    monkeypatch.setattr(SpeakerTurnRepository, "list_for_episode", failing_list)

    async def failing_rollback() -> None:
        raise RuntimeError(f"session reset failed at {leak}")

    monkeypatch.setattr(uow, "rollback_if_idle", failing_rollback)

    result = await TrackService(uow, datasets_dir=datasets, store=store).analyze(episode.id)

    # A cleanup failure is logged, never replacing the original ASD error,
    # and the log line carries no host path (no traceback either: the
    # captured line is the formatted message only).
    assert result["asd_error"] == "RuntimeError: bad artifact"
    stale = [warning for warning in warnings if "stale ASD scores" in warning]
    assert stale
    assert all(str(tmp_path) not in warning for warning in stale)
    assert any("<path>" in warning for warning in stale)
    reset = [warning for warning in warnings if "reset the session" in warning]
    assert reset
    assert all(str(tmp_path) not in warning for warning in reset)
    assert any("<path>" in warning for warning in reset)
    stored = await uow.repo(SpeakerTurnRepository).require(turn_id)
    assert stored.asd_score == pytest.approx(0.7)


async def test_record_asd_failure_payload_log_carries_no_host_path(
    uow: UnitOfWork, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed payload write logs the redacted message, never a traceback."""

    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=1)
    turn = await _stored_turn(uow, episode, asd_score=0.7)
    await uow.commit()
    leak = datasets / "episode" / "analysis" / "asd.json"

    async def failing_put(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError(f"cannot write {leak}")

    monkeypatch.setattr(store, "put_stream", failing_put)
    warnings: list[str] = []
    monkeypatch.setattr(
        "app.services.tracks.logger.warning",
        lambda message, *args, **_kwargs: warnings.append(message % args),
    )
    sources = await uow.repo(SourceRepository).list_for_episode(episode.id)

    await TrackService(uow, datasets_dir=datasets, store=store)._record_asd_failure(  # noqa: SLF001
        episode.id,
        episode=episode,
        sources=sources,
        error_type="RuntimeError",
        message="bad artifact",
    )

    payload_warnings = [w for w in warnings if "ASD error payload" in w]
    assert payload_warnings
    assert all(str(tmp_path) not in warning for warning in payload_warnings)
    assert any("cannot write <path>" in warning for warning in payload_warnings)
    assert all("Traceback" not in warning for warning in warnings)
    # The stale-score cleanup still ran despite the payload failure.
    stored = await uow.repo(SpeakerTurnRepository).require(turn.id)
    assert stored.asd_score is None


async def test_energy_vad_diarization_makes_one_turn_per_mic(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=2)
    mic_keys = sorted(
        source.key for source in episode.sources if source.kind == "mic"
    )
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


async def test_diarizer_backend_is_used_with_a_single_mic(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=1)
    FakeDiarizer.received_speakers.clear()

    monkeypatch.setattr(settings, "diarizer_backend", "fake-diarizer")
    with DIARIZERS.thawed():
        _add_backend(DIARIZERS, "fake-diarizer", FakeDiarizer)
        turns = await TrackService(uow, datasets_dir=datasets, store=store).diarize(episode.id)

    assert [turn.cluster for turn in turns] == ["S0"]
    assert turns[0].confidence == pytest.approx(0.8)
    assert turns[0].origin == "model"
    assert turns[0].overlap is False
    # The one mic is the known speaker count handed to the diarizer.
    assert FakeDiarizer.received_speakers == [1]


async def test_single_source_turn_keeps_the_diarizer_overlap(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=1)

    monkeypatch.setattr(settings, "diarizer_backend", "fake-diarizer")
    monkeypatch.setattr(FakeDiarizer, "overlap", True)
    with DIARIZERS.thawed():
        _add_backend(DIARIZERS, "fake-diarizer", FakeDiarizer)
        turns = await TrackService(uow, datasets_dir=datasets, store=store).diarize(episode.id)

    assert [turn.overlap for turn in turns] == [True]
    stored = await uow.repo(SpeakerTurnRepository).list_for_episode(episode.id)
    assert [turn.overlap for turn in stored] == [True]


async def test_speaker_turn_overlap_round_trips(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    require_ffmpeg()
    episode, _datasets, _store = await _make_episode(uow, tmp_path, angles=1, mics=1)
    repository = uow.repo(SpeakerTurnRepository)
    overlapping = await repository.add(
        SpeakerTurn(
            episode_id=episode.id,
            cluster="S0",
            start_s=0.0,
            end_s=1.0,
            origin="model",
            confidence=1.0,
            overlap=True,
        )
    )
    legacy = await repository.add(
        SpeakerTurn(
            episode_id=episode.id,
            cluster="S1",
            start_s=1.0,
            end_s=2.0,
            origin="model",
            confidence=1.0,
        )
    )

    stored = {
        turn.id: turn for turn in await repository.list_for_episode(episode.id)
    }

    assert stored[overlapping.id].overlap is True
    assert stored[legacy.id].overlap is None


async def test_speaker_turn_asd_score_round_trips(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    require_ffmpeg()
    episode, _datasets, _store = await _make_episode(uow, tmp_path, angles=1, mics=1)
    repository = uow.repo(SpeakerTurnRepository)
    scored = await repository.add(
        SpeakerTurn(
            episode_id=episode.id,
            cluster="S0",
            start_s=0.0,
            end_s=1.0,
            origin="model",
            confidence=1.0,
            asd_score=0.75,
        )
    )
    unknown = await repository.add(
        SpeakerTurn(
            episode_id=episode.id,
            cluster="S1",
            start_s=1.0,
            end_s=2.0,
            origin="model",
            confidence=1.0,
        )
    )

    stored = {
        turn.id: turn for turn in await repository.list_for_episode(episode.id)
    }

    assert stored[scored.id].asd_score == pytest.approx(0.75)
    assert stored[unknown.id].asd_score is None


async def test_deleting_a_face_track_clears_the_turn_link(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    require_ffmpeg()
    episode, _datasets, _store = await _make_episode(uow, tmp_path, angles=1, mics=1)
    track = await _face_track(uow, episode, start_s=0.0, end_s=1.0)
    turn = await _stored_turn(
        uow, episode, asd_score=0.5, face_track_id=track.id
    )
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
def test_track_crops_resamples_decoded_frames_to_25_fps(
    tmp_path: Path, source_fps: int
) -> None:
    require_ffmpeg()
    from app.media.crops import track_crops

    path = make_video(
        tmp_path / f"clip{source_fps}.mp4", duration=2.0, fps=source_fps
    )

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
            np.array_equal(earlier, later)
            for earlier, later in zip(crops, crops[1:], strict=False)
        ), "a 15 fps source must duplicate frames onto the 25 fps grid"


def test_track_crops_honours_max_frames(tmp_path: Path) -> None:
    require_ffmpeg()
    from app.media.crops import track_crops

    path = make_video(tmp_path / "clip.mp4", duration=2.0, fps=30)

    crops = track_crops(
        path, _asd_track_data(start_s=0.0, end_s=1.0), max_frames=5, source_fps=30.0
    )

    assert len(crops) == 5


def test_crop_provider_probes_the_source_fps_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    require_ffmpeg()
    from app.media import crops as crops_module

    path = make_video(tmp_path / "clip.mp4", duration=1.0, fps=30)
    calls: list[Path] = []
    real_probe = crops_module.probe

    def counting_probe(source: Path) -> Any:
        calls.append(Path(source))
        return real_probe(source)

    monkeypatch.setattr(crops_module, "probe", counting_probe)
    provider = crops_module.make_track_crop_provider(path)
    track = _asd_track_data(start_s=0.0, end_s=0.5)

    provider(track)
    provider(track)

    assert calls == [path]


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
    cx, cy, w, h, found = _tracked_crop_geometry(
        tracked, 0.5, fallback=fallback, max_gap_s=2.0
    )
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
    assert _tracked_crop_geometry(
        tracked, 6.01, fallback=fallback, max_gap_s=2.0
    ) == (*fallback, None)
    # A tighter (sampling-interval) gap rejects the same detections sooner.
    assert _tracked_crop_geometry(
        tracked, 0.6, fallback=fallback, max_gap_s=0.5
    ) == (*fallback, None)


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

    assert _tracked_crop_geometry(
        tracked, 1.0, fallback=(0.5, 0.5, 0.2, 0.2), max_gap_s=2.0
    ) == (0.3, 0.4, 0.2, 0.2, None)
    # No usable detections at all (the legacy NULL case) is the median box.
    assert _tracked_crop_geometry(
        [], 1.0, fallback=(0.5, 0.5, 0.2, 0.2), max_gap_s=2.0
    ) == (0.5, 0.5, 0.2, 0.2, None)


def test_track_crops_use_nearest_detection_box_and_median_fallback(
    tmp_path: Path,
) -> None:
    require_ffmpeg()
    from app.media.crops import make_track_crop_provider, track_crops

    path = make_video(tmp_path / "clip.mp4", duration=2.0, fps=30)
    track = _asd_track_data(start_s=0.0, end_s=1.0)
    detection = {
        "ts": 0.0,
        "cx": 0.25,
        "cy": 0.5,
        "w": 0.2,
        "h": 0.2,
        "score": 0.9,
        "landmarks": None,
    }

    tracked = track_crops(
        path,
        track,
        source_fps=30.0,
        detections=[detection],
        max_detection_gap_s=2.0,
        tracked_crops=True,
    )
    plain = track_crops(path, track, source_fps=30.0)

    assert len(tracked) == len(plain) == 25
    # The detection box (left of centre), not the median box, frames the crop.
    assert not np.array_equal(tracked[0], plain[0])
    # A detection far outside the gap leaves the median-box crops untouched.
    far = track_crops(
        path,
        track,
        source_fps=30.0,
        detections=[{**detection, "ts": 100.0}],
        max_detection_gap_s=2.0,
        tracked_crops=True,
    )
    assert all(np.array_equal(a, b) for a, b in zip(far, plain, strict=True))
    # Detections threaded on FaceTrackData reach crops through the provider.
    data = FaceTrackData(
        source_id=track.source_id,
        start_s=0.0,
        end_s=1.0,
        cx=track.cx,
        cy=track.cy,
        w=track.w,
        h=track.h,
        detections=[detection],
    )
    provider = make_track_crop_provider(
        path, source_fps=30.0, sampling_interval_s=2.0, tracked_crops=True
    )

    via_provider = provider(data)

    assert len(via_provider) == 25
    assert np.array_equal(via_provider[0], tracked[0])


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


def test_track_crops_default_off_ignores_detections(tmp_path: Path) -> None:
    require_ffmpeg()
    from app.media.crops import track_crops

    path = make_video(tmp_path / "clip.mp4", duration=2.0, fps=30)
    track = _asd_track_data(start_s=0.0, end_s=1.0)
    detection = {
        "ts": 0.0,
        "cx": 0.25,
        "cy": 0.5,
        "w": 0.2,
        "h": 0.2,
        "score": 0.9,
        "landmarks": [
            [0.2, 0.4],
            [0.3, 0.4],
            [0.25, 0.5],
            [0.22, 0.6],
            [0.28, 0.6],
        ],
    }

    plain = track_crops(path, track, source_fps=30.0)
    # Default (and explicit off): detections present but never used, so the
    # crops are exactly the pre-tracking median-box crops.
    for kwargs in ({}, {"tracked_crops": False}):
        crops = track_crops(
            path, track, source_fps=30.0, detections=[detection], **kwargs
        )
        assert len(crops) == len(plain)
        assert all(np.array_equal(a, b) for a, b in zip(crops, plain, strict=True))


def test_track_crops_enabled_fresh_uses_detection_and_stale_falls_back(
    tmp_path: Path,
) -> None:
    require_ffmpeg()
    from app.media.crops import make_track_crop_provider, track_crops

    path = make_video(tmp_path / "clip.mp4", duration=8.0, fps=30)
    track = _asd_track_data(start_s=5.0, end_s=6.0)
    base = {"cx": 0.25, "cy": 0.5, "w": 0.2, "h": 0.2, "score": 0.9, "landmarks": None}
    plain = track_crops(path, track, source_fps=30.0)

    # Fresh (at the segment start): the detection box frames the crop.
    fresh = track_crops(
        path,
        track,
        source_fps=30.0,
        detections=[{**base, "ts": 5.0}],
        tracked_crops=True,
    )
    assert len(fresh) == len(plain) == 25
    assert not np.array_equal(fresh[0], plain[0])

    # Stale by 5 s: beyond the 2.0 s cap even though a 9 s sampling
    # interval (or an explicit 9 s gap) would have allowed it before.
    stale_direct = track_crops(
        path,
        track,
        source_fps=30.0,
        detections=[{**base, "ts": 0.0}],
        max_detection_gap_s=9.0,
        tracked_crops=True,
    )
    assert all(
        np.array_equal(a, b) for a, b in zip(stale_direct, plain, strict=True)
    )

    data = FaceTrackData(
        source_id=track.source_id,
        start_s=5.0,
        end_s=6.0,
        cx=track.cx,
        cy=track.cy,
        w=track.w,
        h=track.h,
        detections=[{**base, "ts": 0.0}],
    )
    provider = make_track_crop_provider(
        path, source_fps=30.0, sampling_interval_s=9.0, tracked_crops=True
    )
    via_provider = provider(data)
    assert all(np.array_equal(a, b) for a, b in zip(via_provider, plain, strict=True))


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
        await _face_track(uow, episode, start_s=1.0, end_s=2.0, source=source)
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
    monkeypatch.setattr(settings, "asd_device", "cuda:3")
    with ASD_BACKENDS.thawed():
        _add_backend(ASD_BACKENDS, "recording-asd", RecordingAsdBackend)
        monkeypatch.setattr(settings, "asd_backend", "recording-asd")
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
    first = await _face_track(
        uow, episode, start_s=0.0, end_s=1.0, source=angles[0]
    )
    second = await _face_track(
        uow, episode, start_s=0.0, end_s=2.0, source=angles[1]
    )
    scorer = FakeAsdScorer()
    scorer.frames = {
        (angles[0].id, 0.0): [0.1, 0.3],
        (angles[1].id, 0.0): [0.2, 0.4, 0.6],
    }
    _patch_asd_front_end(monkeypatch, scorer)

    entries = await TrackService(uow, datasets_dir=datasets, store=store).detect_asd(episode.id)

    assert scorer.calls == [
        (angles[0].id, 0.0, 1.0),
        (angles[1].id, 0.0, 2.0),
    ]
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
            "frame_scores": [0.1, 0.3],
        },
        {
            "source_id": str(angles[1].id),
            "track_id": str(second.id),
            "frame_scores": [0.2, 0.4, 0.6],
        },
    ]
    assert payload["scores"] == entries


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

    main_track = await _face_track(
        uow, episode, start_s=10.0, end_s=13.0, source=program
    )
    await _face_track(
        uow, episode, start_s=20.0, end_s=21.0, source=program
    )
    await _face_track(
        uow, episode, start_s=10.0, end_s=12.0, source=other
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
    clamped = await _face_track(
        uow, episode, start_s=0.0, end_s=1.0, source=angle
    )
    empty = await _face_track(
        uow, episode, start_s=2.0, end_s=3.0, source=angle
    )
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
    warnings: list[str] = []
    scorer = FakeAsdScorer()
    scorer.frames = {(angle.id, 0.0): [1.5, -0.2]}
    _patch_asd_front_end(monkeypatch, scorer)
    monkeypatch.setattr(
        "app.services.tracks.logger.warning",
        lambda message, *args: warnings.append(message % args),
    )

    entries = await TrackService(uow, datasets_dir=datasets, store=store).detect_asd(
        episode.id
    )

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

    score, track_id = _turn_asd_score(
        _speaker_turn(0.0, 1.0), program, [late, early], frames
    )

    assert score == pytest.approx(0.8)
    assert track_id == early.id


def test_turn_asd_score_tie_breaks_by_smallest_track_id() -> None:
    program = new_uuid7()
    smaller = _track_ref(track_id=UUID(int=1), source_id=program, start_s=0.0)
    larger = _track_ref(track_id=UUID(int=2), source_id=program, start_s=0.0)
    frames = {larger.id: [0.9], smaller.id: [0.9]}

    score, track_id = _turn_asd_score(
        _speaker_turn(0.0, 1.0), program, [larger, smaller], frames
    )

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
    assert _turn_asd_score(
        _speaker_turn(), program, [outside], {outside.id: [0.9]}
    ) == (None, None)
    # The track overlaps, but its only frame is before the turn starts.
    assert _turn_asd_score(
        _speaker_turn(0.5, 1.0), program, [track], {track.id: [0.9]}
    ) == (None, None)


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

    competed = _compete_asd_scores(
        {first.id: [0.2, 0.8], second.id: [0.4]}, [first, second]
    )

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
    prepared = _prepare_asd_frames(
        frames, [first, second], smoothing_frames=3, competition=True
    )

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
    assert _turn_asd_score(
        turn, program, tracks, frames, aggregation="top_quartile"
    ) == (pytest.approx(0.65), spiky.id)
    with pytest.raises(ValueError, match="unknown ASD aggregation"):
        _turn_asd_score(turn, program, tracks, frames, aggregation="bogus")  # type: ignore[arg-type]


@pytest.mark.parametrize("angles", [0, 1])
async def test_detect_asd_empty_payload_shape(
    uow: UnitOfWork,
    tmp_path: Path,
    angles: int,
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=angles, mics=2)
    angle = next(
        (source for source in episode.sources if source.kind == "angle"), None
    )

    await TrackService(uow, datasets_dir=datasets, store=store).detect_asd(episode.id)

    payload = _asd_payload(store, episode.sources[0])
    assert payload["scores"] == []
    assert payload["tracks"] == []
    if angle is None:
        assert "source_id" not in payload
    else:
        assert payload["source_id"] == str(angle.id)


async def test_backfill_asd_links_turns_without_running_inference(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=1)
    angle = next(source for source in episode.sources if source.kind == "angle")
    track = await _face_track(uow, episode, start_s=0.0, end_s=2.0, source=angle)
    turn = await _stored_turn(uow, episode)
    await uow.commit()
    _write_asd_payload(store,
        angle,
        [
            {
                "source_id": str(angle.id),
                "track_id": str(track.id),
                "frame_scores": [0.2, 0.6, 0.4],
            }
        ],
    )

    def no_scorer(_self: TrackService, _path: Path) -> None:
        raise AssertionError("the backfill must not construct an ASD scorer")

    monkeypatch.setattr(TrackService, "_make_asd_scorer", no_scorer)

    linked = await TrackService(uow, datasets_dir=datasets, store=store).backfill_asd_face_tracks(
        episode.id
    )

    assert linked == 1
    assert turn.asd_score == pytest.approx(0.6)
    assert turn.face_track_id == track.id


async def test_backfill_asd_applies_fusion_settings_like_detect_asd(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=1)
    angle = next(source for source in episode.sources if source.kind == "angle")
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
    service = TrackService(uow, datasets_dir=datasets, store=store)

    # Mean aggregation over the raw stored frames: (0.2 + 0.6 + 0.4) / 3,
    # where the default max (covered above) would link 0.6.
    monkeypatch.setattr(settings, "asd_aggregation", "mean")
    monkeypatch.setattr(settings, "asd_smoothing_frames", 1)
    monkeypatch.setattr(settings, "asd_competition", False)
    assert await service.backfill_asd_face_tracks(episode.id) == 1
    assert turn.asd_score == pytest.approx(0.4)
    assert turn.face_track_id == track.id

    # Smoothing applies in the same shared path, over the raw frames each
    # time: [0.2, 0.6, 0.4] medians to [0.4, 0.4, 0.5], mean 1.3 / 3.
    monkeypatch.setattr(settings, "asd_smoothing_frames", 3)
    assert await service.backfill_asd_face_tracks(episode.id) == 1
    assert turn.asd_score == pytest.approx(1.3 / 3)
    assert turn.face_track_id == track.id


async def test_backfill_asd_uses_the_program_angle(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=2, mics=1)
    angles = sorted(
        (source for source in episode.sources if source.kind == "angle"),
        key=lambda source: source.key,
    )
    program = next(source for source in angles if source.role == "program")
    other = next(source for source in angles if source.id != program.id)
    program_track = await _face_track(
        uow, episode, start_s=0.0, end_s=1.0, source=program
    )
    other_track = await _face_track(
        uow, episode, start_s=0.0, end_s=1.0, source=other
    )
    turn = await _stored_turn(uow, episode)
    await uow.commit()
    _write_asd_payload(store,
        program,
        [
            {
                "source_id": str(other.id),
                "track_id": str(other_track.id),
                "frame_scores": [1.0],
            },
            {
                "source_id": str(program.id),
                "track_id": str(program_track.id),
                "frame_scores": [0.3],
            },
        ],
    )

    linked = await TrackService(uow, datasets_dir=datasets, store=store).backfill_asd_face_tracks(
        episode.id
    )

    assert linked == 1
    assert turn.asd_score == pytest.approx(0.3)
    assert turn.face_track_id == program_track.id


async def test_backfill_asd_falls_back_to_the_first_angle_by_key(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=2, mics=1)
    angles = sorted(
        (source for source in episode.sources if source.kind == "angle"),
        key=lambda source: source.key,
    )
    # No angle claims the program role: the first key wins.
    for source in angles:
        source.role = "angle"
    await uow.commit()
    tracks = [
        await _face_track(uow, episode, start_s=0.0, end_s=1.0, source=source)
        for source in angles
    ]
    turn = await _stored_turn(uow, episode)
    await uow.commit()
    _write_asd_payload(store,
        angles[0],
        [
            {
                "source_id": str(angles[1].id),
                "track_id": str(tracks[1].id),
                "frame_scores": [0.9],
            },
            {
                "source_id": str(angles[0].id),
                "track_id": str(tracks[0].id),
                "frame_scores": [0.4],
            },
        ],
    )

    linked = await TrackService(uow, datasets_dir=datasets, store=store).backfill_asd_face_tracks(
        episode.id
    )

    assert linked == 1
    assert turn.asd_score == pytest.approx(0.4)
    assert turn.face_track_id == tracks[0].id


async def test_backfill_asd_requires_the_payload(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=1)
    turn = await _stored_turn(uow, episode, asd_score=0.5)
    await uow.commit()

    with pytest.raises(InvalidOperationError, match="asd.json"):
        await TrackService(uow, datasets_dir=datasets, store=store).backfill_asd_face_tracks(
            episode.id
        )

    assert turn.asd_score == pytest.approx(0.5)


async def test_backfill_asd_rejects_an_error_marked_payload(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=1)
    _angle = next(source for source in episode.sources if source.kind == "angle")
    turn = await _stored_turn(uow, episode, asd_score=0.4)
    await uow.commit()
    prefix = workspace_prefix_for(episode.workspace or "")
    store.objects[analysis_key(prefix, "asd.json")] = json.dumps(
        {
            "error": {"type": "RuntimeError", "message": "bad artifact"},
            "scores": [],
            "tracks": [],
        }
    ).encode("utf-8")

    with pytest.raises(InvalidOperationError, match="failed ASD run"):
        await TrackService(uow, datasets_dir=datasets, store=store).backfill_asd_face_tracks(
            episode.id
        )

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
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=1)
    _angle = next(source for source in episode.sources if source.kind == "angle")
    prefix = workspace_prefix_for(episode.workspace or "")
    store.objects[analysis_key(prefix, "asd.json")] = json.dumps(payload).encode("utf-8")

    with pytest.raises(InvalidOperationError, match=message):
        await TrackService(uow, datasets_dir=datasets, store=store).backfill_asd_face_tracks(
            episode.id
        )


async def test_backfill_asd_rejects_unknown_tracks_without_writing(
    uow: UnitOfWork, tmp_path: Path
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=1)
    angle = next(source for source in episode.sources if source.kind == "angle")
    track = await _face_track(uow, episode, start_s=0.0, end_s=1.0, source=angle)
    turn = await _stored_turn(
        uow, episode, asd_score=0.25, face_track_id=track.id
    )
    await uow.commit()
    _write_asd_payload(store,
        angle,
        [
            {
                "source_id": str(angle.id),
                "track_id": str(new_uuid7()),
                "frame_scores": [0.9],
            }
        ],
    )

    with pytest.raises(InvalidOperationError, match="no longer on the program"):
        await TrackService(uow, datasets_dir=datasets, store=store).backfill_asd_face_tracks(
            episode.id
        )

    await uow.session.refresh(turn)
    assert turn.asd_score == pytest.approx(0.25)
    assert turn.face_track_id == track.id


async def test_backfill_asd_task_opens_a_uow_and_returns_the_turn_count(
    uow: UnitOfWork, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import asynccontextmanager

    called: list[UUID] = []

    class FakeTracks:
        def __init__(self, _uow: object) -> None:
            pass

        async def backfill_asd_face_tracks(self, episode_id: UUID) -> int:
            called.append(episode_id)
            return 4

    @asynccontextmanager
    async def fake_open_uow() -> AsyncIterator[UnitOfWork]:
        yield uow

    async def no_progress(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr("app.queue.tasks.open_uow", fake_open_uow)
    monkeypatch.setattr("app.queue.tasks.TrackService", FakeTracks)
    monkeypatch.setattr("app.queue.tasks.report_progress", no_progress)
    episode_id = new_uuid7()

    result = await backfill_asd_tracks({}, str(episode_id))

    assert called == [episode_id]
    assert result == {"episode_id": str(episode_id), "turn_count": 4}


@pytest.mark.parametrize("include_asd", [None, True, False])
async def test_analyze_task_passes_include_asd_through(
    uow: UnitOfWork,
    monkeypatch: pytest.MonkeyPatch,
    include_asd: bool | None,
) -> None:
    from contextlib import asynccontextmanager

    from app.queue.tasks import analyze_episode

    seen: dict[str, Any] = {}

    class FakeTracks:
        def __init__(self, _uow: object) -> None:
            pass

        async def analyze(
            self,
            episode_id: UUID,
            *,
            include_asd: bool | None = None,
            progress: Any = None,
        ) -> dict[str, Any]:
            seen["episode_id"] = episode_id
            seen["include_asd"] = include_asd
            return {"asd_count": 0}

    @asynccontextmanager
    async def fake_open_uow() -> AsyncIterator[UnitOfWork]:
        yield uow

    @asynccontextmanager
    async def no_lock(*_args: object, **_kwargs: object) -> AsyncIterator[None]:
        yield None

    async def no_progress(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr("app.queue.tasks.open_uow", fake_open_uow)
    monkeypatch.setattr("app.queue.tasks.TrackService", FakeTracks)
    monkeypatch.setattr("app.queue.tasks.gpu_lock", no_lock)
    monkeypatch.setattr("app.queue.tasks.report_progress", no_progress)
    episode_id = new_uuid7()
    kwargs: dict[str, Any] = (
        {} if include_asd is None else {"include_asd": include_asd}
    )

    result = await analyze_episode({}, str(episode_id), **kwargs)

    assert seen == {"episode_id": episode_id, "include_asd": include_asd}
    assert result == {"asd_count": 0}


async def test_embed_voices_writes_normalised_analysis_file(
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_ffmpeg()
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=2)
    service = TrackService(uow, datasets_dir=datasets, store=store)
    await service.diarize(episode.id)

    monkeypatch.setattr(settings, "voice_backend", "fake-voice")
    # The bundle's 1 s tones VAD to a 0.99 s interval, below the 1.0 s
    # production minimum; relax it here so the synthetic turns survive.
    monkeypatch.setattr(settings, "voice_min_window_s", 0.5)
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
        assert set(entry) == {"cluster", "model", "dim", "quality", "vector", "windows"}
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


def test_voice_settings_defaults() -> None:
    defaults = Settings()
    assert defaults.voice_window_s == 4.0
    assert defaults.voice_min_window_s == 1.0
    assert defaults.voice_max_windows == 24
    # Off by default until golden labels validate a threshold.
    assert defaults.voice_crosstalk_gate_db is None


def _turn(
    cluster: str, start_s: float, end_s: float, *, overlap: bool = False
) -> SpeakerTurnData:
    return SpeakerTurnData(
        cluster=cluster, start_s=start_s, end_s=end_s, overlap=overlap
    )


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
    thin = _pool_voice_windows(
        [np.array([1.0, 0.0])], [_VoiceWindow(0.0, 1.0)], window_s=4.0
    )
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
    full = _pool_voice_windows(
        [np.array([1.0, 0.0])] * 24, full_windows, window_s=4.0
    )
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
    assert _apply_crosstalk_gate(windows, own, [other], 6.0, sample_rate=rate) == [
        windows[0]
    ]
    # 0 dB keeps own >= loudest other, including the equal-level window.
    assert _apply_crosstalk_gate(windows, own, [other], 0.0, sample_rate=rate) == [
        windows[0],
        windows[2],
    ]
    # A negative gate relaxes below the other mic (-20 dB window now passes).
    assert _apply_crosstalk_gate(windows, own, [other], -30.0, sample_rate=rate) == windows
    # Silence floors finite instead of -inf.
    assert _window_dbfs(np.zeros(rate, dtype=np.float32), 0.0, 1.0, sample_rate=rate) == pytest.approx(-240.0)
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

    monkeypatch.setattr(settings, "voice_backend", "fake-voice")
    monkeypatch.setattr(settings, "voice_min_window_s", 0.5)
    # Both bundle tones have the same level, so at +6 dB neither mic
    # dominates the other at any timestamp: every cluster drops out,
    # including mic0 - the first in sorted order, which lazy decoding
    # used to leave ungated. Pre-decoding makes the gate symmetric.
    monkeypatch.setattr(settings, "voice_crosstalk_gate_db", 6.0)
    with VOICE_EMBEDDERS.thawed():
        _add_backend(VOICE_EMBEDDERS, "fake-voice", FakeVoiceEmbedder)
        entries = await service.embed_voices(episode.id)
    assert entries == []


async def test_gpu_task_takes_and_releases_the_device_lock(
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

        async def eval(
            self, script: str, numkeys: int, *keys_and_args: str | int
        ) -> int:
            key = str(keys_and_args[0])
            owner = str(keys_and_args[1])
            current = self.values.get(key)
            if current is None or current.decode() != owner:
                return 0
            if "pexpire" in script:
                return 1
            self.values.pop(key, None)
            return 1

    class FakeTracks:
        def __init__(self, _uow: object) -> None:
            pass

        async def diarize(self, _episode_id: UUID, progress=None):  # noqa: ANN001
            return []

    @asynccontextmanager
    async def fake_open_uow() -> AsyncIterator[UnitOfWork]:
        yield uow

    async def no_progress(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr("app.queue.tasks.open_uow", fake_open_uow)
    monkeypatch.setattr("app.queue.tasks.TrackService", FakeTracks)
    monkeypatch.setattr("app.queue.tasks.report_progress", no_progress)

    client = FakeLockClient()
    ctx = {"redis": client, "job_id": str(new_uuid7())}
    await diarize_episode(ctx, str(new_uuid7()))

    assert "lock:gpu:0" not in client.values


@pytest.fixture
async def client(uow: UnitOfWork) -> AsyncIterator[AsyncClient]:
    async def override_uow() -> AsyncIterator[UnitOfWork]:
        yield uow

    app.dependency_overrides[get_uow] = override_uow
    transport = ASGITransport(app=app)
    try:
        async with AsyncClient(transport=transport, base_url="http://test") as test_client:
            yield test_client
    finally:
        app.dependency_overrides.clear()


async def test_tracks_and_turns_api_and_thumbnail(
    client: AsyncClient,
    uow: UnitOfWork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    episode, datasets, store = await _make_episode(uow, tmp_path, angles=1, mics=2)
    monkeypatch.setattr(settings, "datasets_dir", datasets)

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

    missing = await client.get(f"/api/face-tracks/{track.id}/thumb")
    assert missing.status_code == 404

    prefix = workspace_prefix_for(episode.workspace or "")
    store.objects[analysis_key(prefix, f"thumbs/{track.id}.jpg")] = b"\xff\xd8\xff\xd9"
    served = await client.get(f"/api/face-tracks/{track.id}/thumb")
    assert served.status_code == 200
    assert served.headers["content-type"] == "image/jpeg"
    assert served.content == b"\xff\xd8\xff\xd9"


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


async def _set_transcript_generation(
    uow: UnitOfWork, episode_id: UUID, generation: int
) -> None:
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
    monkeypatch.setattr(settings, "datasets_dir", datasets)

    from app.api.deps import get_track_service

    app.dependency_overrides[get_track_service] = lambda: TrackService(
        uow, datasets_dir=datasets, store=store
    )
    prefix = workspace_prefix_for(episode.workspace or "")
    payload = _stored_transcript_payload()
    srt = b"1\r\n00:00:00,000 --> 00:00:01,250\r\n\xd7\xa9\xd7\x9c\xd7\x95\xd7\x9d\r\n"
    await _set_transcript_generation(uow, episode.id, 1)
    store.objects[transcript_key(prefix, 1)] = json.dumps(
        payload, ensure_ascii=False
    ).encode("utf-8")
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
    monkeypatch.setattr(settings, "datasets_dir", datasets)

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
    monkeypatch.setattr(settings, "datasets_dir", datasets)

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
    monkeypatch.setattr(settings, "face_backend", "typo")

    with pytest.raises(RuntimeError, match="backend check failed"):
        async with lifespan(app):
            pass


def test_face_sampling_covers_long_episodes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "face_sample_every_s", 2.0)
    monkeypatch.setattr(settings, "face_max_frames", 40)
    monkeypatch.setattr(settings, "face_max_coverage_frames", 600)

    assert _face_sampling(None) == (2.0, 40)
    assert _face_sampling(60.0) == (2.0, 40)

    every_s, frames = _face_sampling(5580.0)
    assert frames == 600
    assert every_s * frames >= 5580.0 - every_s
    assert every_s > 2.0
