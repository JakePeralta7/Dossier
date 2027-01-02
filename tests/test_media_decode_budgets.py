"""Explicit decode budgets for untrusted media (DOS-14)."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.media.audio import MAX_DECODED_AUDIO_BYTES, MAX_DECODED_AUDIO_SAMPLES, decode_audio
from app.media.crops import MAX_DECODED_CROP_FRAMES
from app.media.frames import MAX_DECODED_FRAMES, iter_frames
from app.media.probe import MediaError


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


def test_iter_frames_rejects_frame_count_over_budget(tmp_path: Path) -> None:
    """Behavior: frame sampling rejects max_frames above the hard decode budget.
    Failure: an untrusted/caller-controlled frame count can drive unbounded decode work.
    """
    media = tmp_path / "dummy.mp4"
    media.write_bytes(b"not-empty")

    with pytest.raises(MediaError, match="max_frames exceeds safety budget"):
        list(iter_frames(media, max_frames=MAX_DECODED_FRAMES + 1))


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
    from types import SimpleNamespace

    from app.media.crops import track_crops

    media = tmp_path / "dummy.mp4"
    media.write_bytes(b"not-empty")
    track = SimpleNamespace(start_s=0.0, end_s=10.0, cx=0.5, cy=0.5, w=0.2, h=0.2, detections=None)

    with pytest.raises(MediaError, match="max_frames exceeds safety budget"):
        track_crops(media, track, max_frames=MAX_DECODED_CROP_FRAMES + 1)
