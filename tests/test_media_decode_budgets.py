"""Explicit decode budgets for untrusted media (DOS-14)."""

from __future__ import annotations

import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.media.audio import (
    MAX_DECODED_AUDIO_BYTES,
    MAX_DECODED_AUDIO_SAMPLES,
    decode_audio,
    extract_wav,
)
from app.media.crops import MAX_DECODED_CROP_FRAMES
from app.media.frames import MAX_DECODED_FRAMES, iter_frames
from app.media.probe import MediaError


def _tiny_wav(path: Path, *, seconds: float = 1.0, sample_rate: int = 16000) -> Path:
    samples = int(sample_rate * seconds)
    data = np.zeros(samples, dtype=np.int16).tobytes()
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(data)
    return path


def _fake_cv2(*, pos_ms_by_read: list[float] | None = None) -> SimpleNamespace:
    class FakeCap:
        def __init__(self) -> None:
            self._reads = 0

        def isOpened(self) -> bool:
            return True

        def get(self, prop: int) -> float:
            if prop == 5:  # CAP_PROP_FPS
                return 25.0
            if prop == 0:  # CAP_PROP_POS_MSEC
                if pos_ms_by_read is None:
                    return self._reads * 40.0
                idx = min(self._reads, len(pos_ms_by_read) - 1)
                return pos_ms_by_read[idx] if pos_ms_by_read else 0.0
            return 0.0

        def set(self, _prop: int, _value: float) -> bool:
            return True

        def read(self) -> tuple[bool, np.ndarray]:
            self._reads += 1
            return True, np.zeros((20, 20, 3), dtype=np.uint8)

        def release(self) -> None:
            return None

    def _resize(
        image: np.ndarray, size: tuple[int, int], interpolation: int | None = None
    ) -> np.ndarray:
        w, h = size
        return np.zeros((h, w, 3), dtype=image.dtype)

    return SimpleNamespace(
        VideoCapture=lambda *_a: FakeCap(),
        CAP_PROP_FPS=5,
        CAP_PROP_POS_MSEC=0,
        CAP_PROP_POS_FRAMES=1,
        CAP_PROP_POS_AVI_RATIO=2,
        INTER_LINEAR=1,
        resize=_resize,
    )


def test_decode_audio_rejects_requested_samples_over_budget(tmp_path: Path) -> None:
    """Behavior: decode_audio fails fast when requested samples exceed the safety budget.
    Failure: an oversized decode request is accepted and can allocate unbounded memory.
    """
    media = tmp_path / "dummy.wav"
    media.write_bytes(b"not-empty")

    with pytest.raises(MediaError, match="safety budget"):
        decode_audio(media, max_samples=MAX_DECODED_AUDIO_SAMPLES + 1)


def test_audio_budget_constants_are_explicit_and_consistent() -> None:
    """Behavior: audio decode budget constants expose sample/byte limits.
    Failure: budgets become implicit or inconsistent, weakening the safety contract.
    """
    assert MAX_DECODED_AUDIO_SAMPLES > 0
    assert MAX_DECODED_AUDIO_BYTES == MAX_DECODED_AUDIO_SAMPLES * 4


def test_decode_audio_runtime_sample_budget_exceeded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Behavior: runtime decode stops with redacted MediaError when sample budget is exceeded.
    Failure: decode loop can accumulate unbounded samples from untrusted media.
    """
    import app.media.audio as audio_mod

    media = _tiny_wav(tmp_path / "audio.wav", seconds=1.0, sample_rate=16000)
    monkeypatch.setattr(audio_mod, "MAX_DECODED_AUDIO_SAMPLES", 1000)

    with pytest.raises(MediaError, match="safety budget"):
        decode_audio(media)


def test_extract_wav_runtime_sample_budget_exceeded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Behavior: extract path fails with redacted MediaError when decoded sample budget is exceeded.
    Failure: extract demux loop can decode/write unbounded data from untrusted media.
    """
    import app.media.audio as audio_mod

    media = _tiny_wav(tmp_path / "audio.wav", seconds=1.0, sample_rate=16000)
    monkeypatch.setattr(audio_mod, "MAX_DECODED_AUDIO_SAMPLES", 1000)

    with pytest.raises(MediaError, match="safety budget"):
        extract_wav(media, tmp_path / "out.wav")


def test_iter_frames_rejects_frame_count_over_budget(tmp_path: Path) -> None:
    """Behavior: frame sampling rejects max_frames above the hard decode budget.
    Failure: an untrusted/caller-controlled frame count can drive unbounded decode work.
    """
    media = tmp_path / "dummy.mp4"
    media.write_bytes(b"not-empty")

    with pytest.raises(MediaError, match="max_frames exceeds safety budget"):
        list(iter_frames(media, max_frames=MAX_DECODED_FRAMES + 1))


def test_iter_frames_timeout_raises_media_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Behavior: frame sampling enforces wall-clock decode timeout.
    Failure: hostile/corrupt media can keep decode loop running without bound.
    """
    import app.media.frames as frames_mod

    media = tmp_path / "x.mp4"
    media.write_bytes(b"x")
    monkeypatch.setitem(sys.modules, "cv2", _fake_cv2())
    ticks = iter([0.0, 0.0, 10.0, 10.0, 10.0])
    monkeypatch.setattr(frames_mod.time, "monotonic", lambda: next(ticks, 10.0))

    with pytest.raises(MediaError, match="timed out decoding"):
        list(frames_mod.iter_frames(media, max_frames=10, timeout_s=1.0))


def test_crop_frame_budget_constant_is_explicit() -> None:
    """Behavior: crop decode path exposes an explicit frame budget constant.
    Failure: crop decode has no named safety bound for review/tests.
    """
    assert MAX_DECODED_CROP_FRAMES > 0
    assert MAX_DECODED_CROP_FRAMES >= 1000


def test_track_crops_rejects_frame_count_over_budget(tmp_path: Path) -> None:
    """Behavior: track crop decode rejects oversized frame requests before decode.
    Failure: oversized crop requests can drive unbounded decode work on untrusted media.
    """
    from app.media.crops import track_crops

    media = tmp_path / "dummy.mp4"
    media.write_bytes(b"not-empty")
    track = SimpleNamespace(start_s=0.0, end_s=10.0, cx=0.5, cy=0.5, w=0.2, h=0.2, detections=None)

    with pytest.raises(MediaError, match="max_frames exceeds safety budget"):
        track_crops(media, track, max_frames=MAX_DECODED_CROP_FRAMES + 1)


def test_track_crops_runtime_frame_budget_exceeded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Behavior: crop decode fails when runtime emitted frames exceed safety budget.
    Failure: crop loop can decode an unbounded number of frames from untrusted media.
    """
    import app.media.crops as crops_mod

    media = tmp_path / "x.mp4"
    media.write_bytes(b"x")
    monkeypatch.setitem(sys.modules, "cv2", _fake_cv2())
    monkeypatch.setattr(crops_mod, "MAX_DECODED_CROP_FRAMES", 1)
    track = SimpleNamespace(start_s=0.0, end_s=10.0, cx=0.5, cy=0.5, w=0.2, h=0.2, detections=None)

    with pytest.raises(MediaError, match="decoded crop frames exceed safety budget"):
        crops_mod.track_crops(media, track, source_fps=25.0)


def test_track_crops_runtime_timeout_exceeded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Behavior: crop decode enforces wall-clock timeout during frame decode loop.
    Failure: hostile/corrupt media can keep crop decode running without bound.
    """
    import app.media.crops as crops_mod

    media = tmp_path / "x.mp4"
    media.write_bytes(b"x")
    monkeypatch.setitem(sys.modules, "cv2", _fake_cv2())
    ticks = iter([0.0, 0.0, 10.0, 10.0, 10.0, 10.0])
    monkeypatch.setattr(crops_mod.time, "monotonic", lambda: next(ticks, 10.0))
    track = SimpleNamespace(start_s=0.0, end_s=10.0, cx=0.5, cy=0.5, w=0.2, h=0.2, detections=None)

    with pytest.raises(MediaError, match="timed out decoding"):
        crops_mod.track_crops(media, track, source_fps=25.0, timeout_s=1.0)


def test_cluster_crop_runtime_frame_budget_exceeded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Behavior: cluster crop decode fails when decoded frame budget is exceeded.
    Failure: cluster decode loop can read unbounded frames from untrusted media.
    """
    import app.media.crops as crops_mod

    media = tmp_path / "x.mp4"
    media.write_bytes(b"x")
    monkeypatch.setitem(sys.modules, "cv2", _fake_cv2())
    monkeypatch.setattr(crops_mod, "MAX_DECODED_CROP_FRAMES", 1)
    track = SimpleNamespace(start_s=0.0, end_s=10.0, cx=0.5, cy=0.5, w=0.2, h=0.2, detections=None)

    with pytest.raises(MediaError, match="decoded crop frames exceed safety budget"):
        list(crops_mod._iter_cluster_crop_chunks(media, [track], source_fps=25.0))


def test_cluster_crop_runtime_timeout_exceeded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Behavior: cluster crop decode enforces wall-clock timeout.
    Failure: hostile/corrupt media can keep cluster decode running without bound.
    """
    import app.media.crops as crops_mod

    media = tmp_path / "x.mp4"
    media.write_bytes(b"x")
    monkeypatch.setitem(sys.modules, "cv2", _fake_cv2())
    ticks = iter([0.0, 0.0, 10.0, 10.0, 10.0, 10.0])
    monkeypatch.setattr(crops_mod.time, "monotonic", lambda: next(ticks, 10.0))
    track = SimpleNamespace(start_s=0.0, end_s=10.0, cx=0.5, cy=0.5, w=0.2, h=0.2, detections=None)

    with pytest.raises(MediaError, match="timed out decoding"):
        list(crops_mod._iter_cluster_crop_chunks(media, [track], source_fps=25.0, timeout_s=1.0))


def test_track_crops_stops_at_max_frames(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Behavior: track crop decode stops when requested max_frames is reached.
    Failure: max_frames cap is ignored causing extra decode work.
    """
    import app.media.crops as crops_mod

    media = tmp_path / "x.mp4"
    media.write_bytes(b"x")
    monkeypatch.setitem(sys.modules, "cv2", _fake_cv2())
    track = SimpleNamespace(start_s=0.0, end_s=10.0, cx=0.5, cy=0.5, w=0.2, h=0.2, detections=None)

    crops = crops_mod.track_crops(media, track, source_fps=25.0, max_frames=1)

    assert len(crops) == 1


def test_iter_track_crop_chunks_returns_on_non_positive_max_frames(tmp_path: Path) -> None:
    """Behavior: non-positive max_frames yields no crops.
    Failure: invalid max_frames causes decode work or surprising behavior.
    """
    import app.media.crops as crops_mod

    media = tmp_path / "x.mp4"
    media.write_bytes(b"x")
    track = SimpleNamespace(start_s=0.0, end_s=10.0, cx=0.5, cy=0.5, w=0.2, h=0.2, detections=None)

    assert list(crops_mod._iter_track_crop_chunks(media, track, max_frames=0)) == []


def test_iter_track_crop_chunks_max_frames_yields_partial_then_stops(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Behavior: max_frames stop yields partial buffered chunk then exits cleanly.
    Failure: post-yield stop path is uncovered/broken when consumer drains generator.
    """
    import app.media.crops as crops_mod

    media = tmp_path / "x.mp4"
    media.write_bytes(b"x")
    monkeypatch.setitem(sys.modules, "cv2", _fake_cv2())
    track = SimpleNamespace(start_s=0.0, end_s=10.0, cx=0.5, cy=0.5, w=0.2, h=0.2, detections=None)

    chunks = list(crops_mod._iter_track_crop_chunks(media, track, source_fps=25.0, max_frames=1))

    assert len(chunks) == 1
    _start, crops = chunks[0]
    assert len(crops) == 1
