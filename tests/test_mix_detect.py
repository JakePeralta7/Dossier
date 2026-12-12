"""Content-based mix classification: arrays in, verdict out."""

from __future__ import annotations

import numpy as np
import pytest

from app.media.mix_detect import classify_mix_streams

RATE = 16_000
SECONDS = 40


def _speech_like(seed: int, *, active: float = 0.5) -> np.ndarray:
    """A noise track gated by a random on/off envelope, like one speaker."""

    rng = np.random.default_rng(seed)
    total = RATE * SECONDS
    samples = rng.normal(0.0, 0.1, total).astype(np.float64)
    gate = np.zeros(total, dtype=np.float64)
    block = RATE // 2
    for start in range(0, total, block):
        if rng.random() < active:
            gate[start : start + block] = 1.0
    return samples * gate


def test_a_stream_that_sums_the_others_is_the_mix() -> None:
    a = _speech_like(1, active=0.4)
    b = _speech_like(2, active=0.5)
    c = _speech_like(3, active=0.6)
    mix = 0.7 * a + 0.6 * b + 0.5 * c

    verdict = classify_mix_streams({1: a, 2: b, 3: c, 10: mix}, rate=RATE)

    assert verdict.mix_index == 10
    assert verdict.scores[10].r2 >= 0.95


def test_independent_microphones_have_no_mix() -> None:
    a = _speech_like(1, active=0.4)
    b = _speech_like(2, active=0.45)
    c = _speech_like(3, active=0.5)

    verdict = classify_mix_streams({1: a, 2: b, 3: c}, rate=RATE)

    assert verdict.mix_index is None
    assert "every track is a microphone" in verdict.reason


def test_identical_streams_are_ambiguous_and_stay_microphones() -> None:
    a = _speech_like(1)
    verdict = classify_mix_streams({1: a, 2: a.copy(), 3: _speech_like(9)}, rate=RATE)

    assert verdict.mix_index is None
    assert "more than one stream reconstructs" in verdict.reason


def test_a_microphone_cannot_pose_as_the_mix() -> None:
    """Explaining the mix needs positive weights; explaining a mic does not."""

    a = _speech_like(1, active=0.5)
    b = _speech_like(2, active=0.5)
    mix = a + b

    verdict = classify_mix_streams({1: a, 2: b, 3: mix}, rate=RATE)

    assert verdict.mix_index == 3
    # Reconstructing one microphone from the mix and the other track requires
    # subtracting, which the classifier refuses.
    assert min(verdict.scores[1].coefficients) < 0
    assert min(verdict.scores[2].coefficients) < 0


def test_too_few_streams_or_audio_is_not_classified() -> None:
    a = _speech_like(1)
    assert classify_mix_streams({1: a}, rate=RATE).mix_index is None
    short = classify_mix_streams({1: a[: RATE * 5], 2: a[: RATE * 5]}, rate=RATE)
    assert short.mix_index is None


@pytest.mark.parametrize("active", [0.2, 0.9])
def test_the_mix_occupancy_guard(active: float) -> None:
    """A sparse stream that happens to fit is not accepted as the mix."""

    a = _speech_like(1, active=0.9)
    b = _speech_like(2, active=0.9)
    sparse = _speech_like(3, active=active)

    verdict = classify_mix_streams({1: a, 2: b, 3: sparse}, rate=RATE)

    assert verdict.mix_index != 3
