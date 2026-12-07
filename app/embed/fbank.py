"""A small Kaldi-compatible 80-dim log-mel fbank front end in numpy.

The fine-tuned 3D-Speaker ERes2Net ONNX graph consumes features, not raw
waveforms: ``(batch, frames, 80)`` from ``torchaudio.compliance.kaldi.fbank``
with ``dither=0`` and per-utterance mean normalisation. The base API image has
no torch/torchaudio and sherpa-onnx computes its own front end, so the
``eres2net-onnx`` backend needs a local implementation.

This is deliberately close to Kaldi rather than a generic mel spectrogram:
25 ms Povey-windowed frames every 10 ms, 512-point FFT, HTK mel scale, 80
triangular filters from 20 Hz to Nyquist, natural log with Kaldi's epsilon. The
mean-normalisation step is separate because the caller decides when to apply it.

The module imports only numpy, so ``app.main`` and ``app.embed.voice`` keep
importing in the API image.
"""

from __future__ import annotations

import numpy as np

SAMPLE_RATE = 16_000
FRAME_LENGTH_S = 0.025
FRAME_SHIFT_S = 0.010
N_MELS = 80
LOW_FREQ_HZ = 20.0
HIGH_FREQ_HZ = 0.0
PREEMPHASIS = 0.97
WINDOW_ALPHA = 0.85
# Kaldi's std::numeric_limits<float>::epsilon(), the fbank log floor.
_LOG_EPS = 1.1920928955078125e-07


def frame_count(n_samples: int, *, sample_rate: int = SAMPLE_RATE) -> int:
    """Kaldi's snip-edges frame count for ``n_samples`` at 16 kHz."""

    if n_samples < 0:
        raise ValueError("n_samples must not be negative")
    length = _frame_length(sample_rate)
    shift = _frame_shift(sample_rate)
    if n_samples < length:
        return 0
    return 1 + (n_samples - length) // shift


def log_mel_fbank(
    samples: np.ndarray,
    *,
    sample_rate: int = SAMPLE_RATE,
    n_mels: int = N_MELS,
    low_freq: float = LOW_FREQ_HZ,
    high_freq: float = HIGH_FREQ_HZ,
) -> np.ndarray:
    """Return ``(frames, n_mels)`` float32 log-mel features.

    An empty or too-short waveform yields ``(0, n_mels)`` instead of raising:
    callers decide whether that is an embeddable utterance.
    """

    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if n_mels <= 0:
        raise ValueError("n_mels must be positive")
    if not 0.0 <= low_freq < (high_freq or sample_rate / 2.0) <= sample_rate / 2.0:
        raise ValueError("frequency bounds must satisfy 0 <= low < high <= nyquist")

    wave = np.asarray(samples, dtype=np.float64).reshape(-1)
    length = _frame_length(sample_rate)
    shift = _frame_shift(sample_rate)
    count = frame_count(wave.size, sample_rate=sample_rate)
    if count == 0:
        return np.zeros((0, n_mels), dtype=np.float32)

    starts = np.arange(count, dtype=np.int64) * shift
    offsets = np.arange(length, dtype=np.int64)
    frames = wave[starts[:, None] + offsets[None, :]]

    # Kaldi order: subtract the per-frame mean, then pre-emphasise, then window.
    frames -= frames.mean(axis=1, keepdims=True)
    frames = np.concatenate(
        (
            frames[:, :1] * (1.0 - PREEMPHASIS),
            frames[:, 1:] - PREEMPHASIS * frames[:, :-1],
        ),
        axis=1,
    )
    frames *= _povey_window(length)

    n_fft = _next_power_of_two(length)
    spectrum = np.fft.rfft(frames, n=n_fft, axis=1)
    power = spectrum.real**2 + spectrum.imag**2
    banks = _mel_filterbank(sample_rate, n_fft, n_mels, low_freq, high_freq)
    mel = power @ banks.T
    return np.log(np.maximum(mel, _LOG_EPS)).astype(np.float32)


def mean_normalise(features: np.ndarray) -> np.ndarray:
    """Subtract the per-utterance mean of each mel bin (``mean_nor=True``)."""

    values = np.asarray(features, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError("features must be a 2-D array")
    if values.shape[0] == 0:
        return values
    return (values - values.mean(axis=0, keepdims=True)).astype(np.float32)


def fit_frames(features: np.ndarray, frames: int) -> np.ndarray:
    """Pad with silence or truncate so the first axis is exactly ``frames``."""

    if frames <= 0:
        raise ValueError("frames must be positive")
    values = np.asarray(features, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError("features must be a 2-D array")
    if values.shape[0] >= frames:
        return values[:frames].copy()
    padding = np.zeros(
        (frames - values.shape[0], values.shape[1]), dtype=np.float32
    )
    return np.concatenate((values, padding), axis=0)


def _frame_length(sample_rate: int) -> int:
    return max(1, int(round(FRAME_LENGTH_S * sample_rate)))


def _frame_shift(sample_rate: int) -> int:
    return max(1, int(round(FRAME_SHIFT_S * sample_rate)))


def _next_power_of_two(value: int) -> int:
    return 1 << (value - 1).bit_length()


def _povey_window(length: int) -> np.ndarray:
    if length == 1:
        return np.ones(1, dtype=np.float64)
    positions = np.arange(length, dtype=np.float64)
    window = 0.5 - 0.5 * np.cos(2.0 * np.pi * positions / (length - 1))
    return np.power(window, WINDOW_ALPHA)


def _hz_to_mel(freq: float | np.ndarray) -> float | np.ndarray:
    return 1127.0 * np.log1p(np.asarray(freq) / 700.0)


def _mel_to_hz(mel: float | np.ndarray) -> float | np.ndarray:
    return 700.0 * np.expm1(np.asarray(mel) / 1127.0)


def _mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    low_freq: float,
    high_freq: float,
) -> np.ndarray:
    nyquist = sample_rate / 2.0
    high = high_freq if high_freq > 0.0 else nyquist
    low_mel = float(_hz_to_mel(low_freq))
    high_mel = float(_hz_to_mel(high))
    delta = (high_mel - low_mel) / (n_mels + 1)
    fft_bin_width = sample_rate / n_fft
    bins = n_fft // 2 + 1
    banks = np.zeros((n_mels, bins), dtype=np.float64)
    for index in range(n_mels):
        centre_mel = low_mel + (index + 1) * delta
        left = int(np.floor(float(_mel_to_hz(centre_mel - delta)) / fft_bin_width))
        centre = int(np.floor(float(_mel_to_hz(centre_mel)) / fft_bin_width))
        right = int(np.floor(float(_mel_to_hz(centre_mel + delta)) / fft_bin_width))
        centre = min(max(centre, left + 1), bins - 2)
        right = min(max(right, centre + 1), bins - 1)
        left = min(max(left, 0), centre - 1)
        if centre > left:
            banks[index, left:centre] = np.linspace(
                0.0, 1.0, centre - left, endpoint=False
            )
        if right > centre:
            banks[index, centre:right] = np.linspace(
                1.0, 0.0, right - centre, endpoint=False
            )
    return banks


__all__ = [
    "FRAME_LENGTH_S",
    "FRAME_SHIFT_S",
    "HIGH_FREQ_HZ",
    "LOW_FREQ_HZ",
    "N_MELS",
    "SAMPLE_RATE",
    "fit_frames",
    "frame_count",
    "log_mel_fbank",
    "mean_normalise",
]
