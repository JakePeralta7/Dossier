"""Recognise a program mix among a container's audio streams from its content.

A stream title is a label, not evidence: a camera that records isolated tracks
and no mix gives its first track a person's name, and ffmpeg/KM defaults name
tracks "SoundHandler" or "Core Media Audio". The reliable question is whether
one stream is (nearly) a linear combination of the others - that is what a
program mix is when a recorder derives it from the same isolated tracks. A set
of independent microphones does not reconstruct any of its members.

The test is deliberately conservative: a stream is only named the mix when the
reconstruction is close to exact and it behaves like a mix (never sparser than
the microphones). Anything ambiguous stays a microphone, because dropping a
speaker from the roster is the damaging error, while an extra microphone is
visible and correctable.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from app.media.audio import decode_audio_head
from app.media.probe import MediaError

# The window analysed from the start of every stream. Starting at sample zero
# keeps the streams sample-aligned; the skip drops a leader/slate.
WINDOW_S = 300.0
SKIP_S = 3.0
SAMPLE_RATE = 16_000
# Reconstruction has to be this exact for the stream to be a mix.
MIX_R2 = 0.95
# A fitted coefficient may dip slightly negative from noise; a real mix sums
# the tracks with non-negative weights.
MIN_COEFFICIENT = -0.02
# A mix is never sparser than the microphones it sums; this slack absorbs the
# endpoint windows.
OCCUPANCY_SLACK = 0.05
# A mix is at least this loud (by standard deviation) relative to the loudest
# track, since it sums several of them.
MIN_STD_RATIO = 0.5
# Below this much audio the statistics are not trustworthy.
MIN_SECONDS = 20.0
# Envelope frame for the occupancy figure.
FRAME_S = 0.05


@dataclass(frozen=True, slots=True)
class StreamScore:
    """How one stream looked as the candidate mix."""

    index: int
    r2: float
    occupancy: float
    std: float
    coefficients: tuple[float, ...] = ()


@dataclass(frozen=True, slots=True)
class MixVerdict:
    """The classifier's conclusion for one container."""

    mix_index: int | None
    scores: Mapping[int, StreamScore] = field(default_factory=dict)
    reason: str = ""

    @property
    def found(self) -> bool:
        return self.mix_index is not None


def _occupancy(samples: np.ndarray, rate: int) -> float:
    """Fraction of frames that carry speech-like energy.

    The threshold is relative to the stream's own loud level (10% of its 95th
    percentile), not to its median: a microphone is silent most of the time and
    scores low however its gaps are distributed, while a mix that sums several
    speakers scores high. A median-relative threshold would normalise exactly
    that difference away.
    """

    frame = max(1, int(round(FRAME_S * rate)))
    usable = (samples.size // frame) * frame
    if usable == 0:
        return 0.0
    frames = samples[:usable].reshape(-1, frame)
    rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
    if rms.size == 0:
        return 0.0
    peak = float(np.percentile(rms, 95))
    if peak <= 0:
        return 0.0
    return float(np.mean(rms > 0.1 * peak))


def classify_mix_streams(
    samples: Mapping[int, np.ndarray], *, rate: int = SAMPLE_RATE
) -> MixVerdict:
    """Decide whether one of ``samples`` is the program mix.

    ``samples`` maps a stream index to its decoded window. Returns the mix's
    index when exactly one stream reconstructs the others; otherwise no mix.
    """

    indexes = sorted(samples)
    if len(indexes) < 2:
        return MixVerdict(None, reason="fewer than two audio streams")
    length = min(int(samples[index].size) for index in indexes)
    if length < rate * MIN_SECONDS:
        return MixVerdict(None, reason="not enough audio to compare the streams")

    matrix: dict[int, np.ndarray] = {}
    for index in indexes:
        values = np.asarray(samples[index][:length], dtype=np.float64)
        values = values - float(values.mean())
        matrix[index] = values

    occupancy = {index: _occupancy(matrix[index], rate) for index in indexes}
    std = {index: float(np.std(matrix[index])) for index in indexes}

    scores: dict[int, StreamScore] = {}
    for candidate in indexes:
        others = [index for index in indexes if index != candidate]
        design = np.stack([matrix[index] for index in others], axis=1)
        try:
            coefficients, *_ = np.linalg.lstsq(design, matrix[candidate], rcond=None)
        except np.linalg.LinAlgError:
            scores[candidate] = StreamScore(candidate, 0.0, occupancy[candidate], std[candidate])
            continue
        residual = matrix[candidate] - design @ coefficients
        variance = float(np.var(matrix[candidate]))
        r2 = 0.0 if variance <= 0 else 1.0 - float(np.var(residual)) / variance
        scores[candidate] = StreamScore(
            index=candidate,
            r2=r2,
            occupancy=occupancy[candidate],
            std=std[candidate],
            coefficients=tuple(float(value) for value in coefficients),
        )

    qualified = [
        index
        for index, score in scores.items()
        if score.r2 >= MIX_R2
        and min(score.coefficients) >= MIN_COEFFICIENT
        and score.occupancy
        >= max(occupancy[other] for other in indexes if other != index) - OCCUPANCY_SLACK
        and score.std
        >= MIN_STD_RATIO * max(std[other] for other in indexes if other != index)
    ]
    if not qualified:
        return MixVerdict(
            None, scores, "no stream reconstructs the others; every track is a microphone"
        )
    if len(qualified) > 1:
        names = ", ".join(str(index) for index in qualified)
        return MixVerdict(
            None,
            scores,
            f"more than one stream reconstructs the others ({names}); keeping every track",
        )
    best = qualified[0]
    return MixVerdict(
        best,
        scores,
        f"stream {best} reconstructs the others (R²={scores[best].r2:.3f}); it is the program mix",
    )


def detect_mix_streams(
    path: Path | str,
    stream_indexes: Sequence[int],
    *,
    window_s: float = WINDOW_S,
    skip_s: float = SKIP_S,
    sample_rate: int = SAMPLE_RATE,
    timeout_s: float = 600.0,
) -> MixVerdict:
    """Decode one aligned window per stream and classify them.

    A decode failure is reported as a :class:`~app.media.probe.MediaError`; the
    caller treats that as "no mix detected" rather than dropping a stream.
    """

    samples: dict[int, np.ndarray] = {}
    for index in stream_indexes:
        samples[index] = decode_audio_head(
            path,
            stream_index=index,
            window_s=window_s,
            skip_s=skip_s,
            sample_rate=sample_rate,
            timeout_s=timeout_s,
        )
    return classify_mix_streams(samples, rate=sample_rate)


__all__ = [
    "MixVerdict",
    "MediaError",
    "StreamScore",
    "classify_mix_streams",
    "detect_mix_streams",
]
