"""Audio decoding, energy VAD and frame sampling (ffmpeg/OpenCV optional)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from app.media.audio import decode_audio, decode_audio_async, duration, energy_vad
from app.media.frames import sample_frames, sample_frames_async
from app.media.probe import MediaError
from tests.media_fixtures import make_audio, make_video, require_ffmpeg

SAMPLE_RATE = 16_000


def test_energy_vad_finds_two_tones() -> None:
    silence = np.zeros(SAMPLE_RATE, dtype=np.float32)
    tone = (0.5 * np.sin(2 * np.pi * 440 * np.arange(SAMPLE_RATE) / SAMPLE_RATE)).astype(np.float32)
    samples = np.concatenate([silence, tone, silence, tone])

    intervals = energy_vad(samples, min_speech_s=0.1, min_gap_s=0.1)

    assert len(intervals) == 2
    assert intervals[0][0] == pytest.approx(1.0, abs=0.05)
    assert intervals[0][1] == pytest.approx(2.0, abs=0.05)
    assert intervals[1][0] == pytest.approx(3.0, abs=0.05)
    assert intervals[1][1] == pytest.approx(4.0, abs=0.05)


def test_energy_vad_silence_and_empty() -> None:
    assert energy_vad(np.zeros(0, dtype=np.float32)) == []
    assert energy_vad(np.zeros(SAMPLE_RATE, dtype=np.float32)) == []


def _tone(seconds: float, *, amplitude: float = 0.5, frequency: int = 440) -> np.ndarray:
    time = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return (amplitude * np.sin(2 * np.pi * frequency * time)).astype(np.float32)


def test_energy_vad_adaptive_floor_follows_noise() -> None:
    rng = np.random.default_rng(0)
    noise = (0.001 * rng.standard_normal(SAMPLE_RATE)).astype(np.float32)
    speech = noise + _tone(1.0, amplitude=0.01).astype(np.float32)
    samples = np.concatenate([noise, speech, noise])

    adaptive = energy_vad(samples, min_speech_s=0.1, min_gap_s=0.1)

    # The -60 dB noise floor is well below the 10th percentile + 6 dB gate,
    # while the -43 dB tone clears it; the legacy fixed gate does not.
    assert len(adaptive) == 1
    assert adaptive[0][0] == pytest.approx(1.0, abs=0.1)
    assert adaptive[0][1] == pytest.approx(2.0, abs=0.1)
    assert energy_vad(samples, threshold_db=-35.0, min_speech_s=0.1, min_gap_s=0.1) == []


def test_energy_vad_fixed_threshold_keeps_the_old_gate() -> None:
    quiet = _tone(1.0, amplitude=0.001)

    assert energy_vad(quiet, threshold_db=-35.0) == []
    # The adaptive default has no quiet frames to learn from, so it keeps the
    # gate below the loudest window and still finds the tone.
    intervals = energy_vad(quiet)
    assert len(intervals) == 1
    assert intervals[0][0] == pytest.approx(0.0, abs=0.1)
    assert intervals[0][1] == pytest.approx(1.0, abs=0.1)


def test_energy_vad_rejects_bad_adaptive_options() -> None:
    samples = _tone(0.5)
    with pytest.raises(ValueError):
        energy_vad(samples, margin_db=-1.0)
    with pytest.raises(ValueError):
        energy_vad(samples, noise_percentile=101.0)


@pytest.mark.parametrize("mode", ["wav-sync", "wav-async", "video-sync"])
async def test_decode_audio_sync_async_and_video(tmp_path: Path, mode: str) -> None:
    require_ffmpeg()
    if mode == "video-sync":
        source = make_video(tmp_path / "clip.mp4", audio=True, duration=1.0)
        samples = decode_audio(source)
    elif mode == "wav-async":
        source = make_audio(tmp_path / "tone-async.wav")
        samples = await decode_audio_async(source)
    else:
        source = make_audio(tmp_path / "tone.wav")
        samples = decode_audio(source)

    assert samples.dtype == np.float32
    assert samples.ndim == 1
    assert samples.size == pytest.approx(SAMPLE_RATE, abs=SAMPLE_RATE // 10)
    assert float(np.max(np.abs(samples))) > 0.1
    assert duration(source) == pytest.approx(1.0, abs=0.1)


def test_decode_missing_file() -> None:
    with pytest.raises(MediaError, match="missing"):
        decode_audio(Path("definitely-not-here.wav"))


def test_decode_open_failure_redacts_path_and_query(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from types import SimpleNamespace

    source = tmp_path / "clip.mp4"
    source.write_bytes(b"not media")

    def failing_open(*_args: object, **_kwargs: object) -> object:
        raise OSError(f"cannot open {source}: invalid data?X-Amz-Signature=signedsecret")

    monkeypatch.setitem(sys.modules, "av", SimpleNamespace(open=failing_open))

    with pytest.raises(MediaError) as caught:
        decode_audio(source)

    message = str(caught.value)
    assert "could not decode audio from clip.mp4" in message
    assert str(tmp_path) not in message
    assert "signedsecret" not in message


def test_decode_no_audio_stream_raises(tmp_path: Path) -> None:
    require_ffmpeg()
    source = make_video(tmp_path / "silent.mp4", audio=False, duration=1.0)

    with pytest.raises(MediaError, match="could not decode audio from silent.mp4: no audio stream"):
        decode_audio(source)


def test_decode_bad_stream_index_raises(tmp_path: Path) -> None:
    require_ffmpeg()
    source = make_video(tmp_path / "clip.mp4", audio=True, duration=1.0)

    # Stream 0 is the video stream; 99 does not exist. Both keep the shared
    # "could not decode audio from <name>:" prefix and leave no partial state.
    with pytest.raises(
        MediaError,
        match="could not decode audio from clip.mp4: stream 0 is not an audio stream",
    ):
        decode_audio(source, stream_index=0)
    with pytest.raises(
        MediaError, match="could not decode audio from clip.mp4: stream 99 not found"
    ):
        decode_audio(source, stream_index=99)


def test_frames_samples_a_short_clip(tmp_path: Path) -> None:
    require_ffmpeg()
    pytest.importorskip("cv2")
    source = make_video(tmp_path / "clip.mp4", duration=3.0, size=(160, 120))

    frames = sample_frames(source, sample_every_s=1.0, max_frames=2)

    assert len(frames) == 2
    assert [frame.timestamp_s for frame in frames] == [0.0, 1.0]
    assert frames[0].image.shape == (120, 160, 3)
    assert [frame.index for frame in frames] == [0, 1]


async def test_frames_async(tmp_path: Path) -> None:
    require_ffmpeg()
    pytest.importorskip("cv2")
    source = make_video(tmp_path / "clip-async.mp4", duration=2.0, size=(64, 48))

    frames = await sample_frames_async(source, sample_every_s=1.0, max_frames=10)

    assert 1 <= len(frames) <= 2
    assert frames[0].timestamp_s == 0.0


def test_frames_pass_url_verbatim_to_video_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    seen: list[str] = []

    class FakeCapture:
        def __init__(self, target: str) -> None:
            seen.append(target)
            self.position = 0

        def isOpened(self) -> bool:
            return True

        def get(self, _prop: int) -> float:
            return 10.0

        def set(self, _prop: int, value: float) -> bool:
            self.position = int(value)
            return True

        def read(self) -> tuple[bool, np.ndarray]:
            return True, np.full((12, 16, 3), self.position, dtype=np.uint8)

        def release(self) -> None:
            pass

    monkeypatch.setitem(
        sys.modules,
        "cv2",
        SimpleNamespace(CAP_PROP_FPS=1, CAP_PROP_POS_FRAMES=2, VideoCapture=FakeCapture),
    )
    url = "https://s3.example.test/bucket/clip.mp4?X-Amz-Signature=signedsecret"

    frames = sample_frames(url, sample_every_s=2.0, max_frames=2)

    assert seen == [url]
    assert len(frames) == 2


def test_frames_url_open_failure_uses_basename_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    class FakeCapture:
        def __init__(self, _target: str) -> None:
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

    monkeypatch.setitem(
        sys.modules,
        "cv2",
        SimpleNamespace(CAP_PROP_FPS=1, CAP_PROP_POS_FRAMES=2, VideoCapture=FakeCapture),
    )
    url = "https://s3.example.test/bucket/clip.mp4?X-Amz-Signature=signedsecret"

    with pytest.raises(MediaError) as caught:
        sample_frames(url)

    message = str(caught.value)
    assert "clip.mp4" in message
    assert "signedsecret" not in message
    assert "X-Amz-Signature" not in message
    assert "s3.example.test" not in message


def test_frames_reject_bad_options_and_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        sample_frames(tmp_path / "missing.mp4", sample_every_s=0.0)
    with pytest.raises(MediaError, match="missing"):
        sample_frames(tmp_path / "missing.mp4")


def test_frames_seeks_by_position_without_opencv(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from types import SimpleNamespace

    class FakeCapture:
        def __init__(self, _path: str) -> None:
            self.position = 0

        def isOpened(self) -> bool:
            return True

        def get(self, _prop: int) -> float:
            return 10.0  # fps

        def set(self, _prop: int, value: float) -> bool:
            self.position = int(value)
            return True

        def read(self) -> tuple[bool, np.ndarray]:
            image = np.full((12, 16, 3), self.position, dtype=np.uint8)
            return True, image

        def release(self) -> None:
            pass

    fake_cv2 = SimpleNamespace(
        CAP_PROP_FPS=1,
        CAP_PROP_POS_FRAMES=2,
        VideoCapture=FakeCapture,
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    source = tmp_path / "fake.mp4"
    source.write_bytes(b"not read by the fake")

    frames = sample_frames(source, sample_every_s=2.0, max_frames=3)

    assert [frame.timestamp_s for frame in frames] == [0.0, 2.0, 4.0]
    assert [int(frame.image[0, 0, 0]) for frame in frames] == [0, 20, 40]


def _install_fake_cv2(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fps: float = 10.0,
    opened: bool = True,
    fail_on_read: int | None = None,
) -> None:
    """Fake ``cv2`` whose captures fill each frame with its frame position."""

    from types import SimpleNamespace

    class FakeCapture:
        def __init__(self, _path: str) -> None:
            self.position = 0
            self.reads = 0

        def isOpened(self) -> bool:
            return opened

        def get(self, _prop: int) -> float:
            return fps

        def set(self, _prop: int, value: float) -> bool:
            self.position = int(value)
            return True

        def read(self) -> tuple[bool, np.ndarray | None]:
            self.reads += 1
            if fail_on_read is not None and self.reads >= fail_on_read:
                return False, None
            image = np.full((12, 16, 3), self.position % 256, dtype=np.uint8)
            return True, image

        def release(self) -> None:
            pass

    fake_cv2 = SimpleNamespace(
        CAP_PROP_FPS=1,
        CAP_PROP_POS_FRAMES=2,
        VideoCapture=FakeCapture,
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)


def _fake_source(tmp_path: Path) -> Path:
    source = tmp_path / "fake.mp4"
    source.write_bytes(b"not read by the fake")
    return source


# Characterization pins for the PyAV-spike decision (task 6): sampling stays
# on OpenCV VideoCapture, so its boundary behaviour is pinned as-is.


def test_frames_unopened_capture_raises_media_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_fake_cv2(monkeypatch, opened=False)

    with pytest.raises(MediaError, match="could not open"):
        sample_frames(_fake_source(tmp_path))


def test_frames_fps_fallback_is_25_when_capture_reports_zero(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_fake_cv2(monkeypatch, fps=0.0)

    frames = sample_frames(_fake_source(tmp_path), sample_every_s=2.0, max_frames=3)

    # The 25 fps fallback sets the step (50 frames per 2 s sample) and the
    # nominal timestamps derived from absolute positions.
    assert [frame.timestamp_s for frame in frames] == [0.0, 2.0, 4.0]
    assert [int(frame.image[0, 0, 0]) for frame in frames] == [0, 50, 100]


def test_frames_stop_at_first_failed_read_without_raising(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_fake_cv2(monkeypatch, fail_on_read=2)

    frames = sample_frames(_fake_source(tmp_path), sample_every_s=1.0, max_frames=10)

    assert [frame.timestamp_s for frame in frames] == [0.0]
    assert [frame.index for frame in frames] == [0]


def test_frames_truncate_at_eof_instead_of_padding(tmp_path: Path) -> None:
    require_ffmpeg()
    pytest.importorskip("cv2")
    source = make_video(tmp_path / "clip.mp4", duration=2.0, fps=10)

    frames = sample_frames(source, sample_every_s=1.0, max_frames=10)

    assert len(frames) == 2
    assert [frame.timestamp_s for frame in frames] == [0.0, 1.0]
    assert [frame.index for frame in frames] == [0, 1]
