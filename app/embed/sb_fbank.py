"""A numpy replica of SpeechBrain's ``Fbank`` front end.

The pinned ECAPA-TDNN export (``speechbrain/spkrec-ecapa-voxceleb``) was
trained on SpeechBrain features, not on the Kaldi fbank in
:mod:`app.embed.fbank`. Its ``hyperparams.yaml`` sets only ``n_mels: 80`` on
``speechbrain.lobes.features.Fbank``, so every other parameter is that
class's default (unchanged between the v0.5.x training era and current
SpeechBrain):

- STFT: 25 ms window, 10 ms hop, ``n_fft=400``, periodic Hamming window,
  centred frames (``torch.stft(center=True, pad_mode="constant")`` — the
  signal is zero-padded by ``n_fft // 2`` on both sides, giving
  ``1 + n_samples // hop`` frames), no normalisation.
- Power spectrum ``|X|^2`` (``spectral_magnitude`` with its default
  ``power=1``), triangular mel filters from the SpeechBrain ``Filterbank``
  construction (mel points from 0 Hz to Nyquist on the
  ``2595 * log10(1 + f/700)`` scale, peak-1 triangles with the lower-band
  spacing used for both slopes).
- dB conversion: ``10 * log10(max(mel, 1e-10))`` (reference 1.0), then a
  per-utterance floor at ``max - 80`` over all bins and frames.

There is deliberately no pre-emphasis, no per-frame DC removal and no
window-power normalisation — those Kaldi steps would change the features.
The downstream per-utterance mean normalisation (SpeechBrain
``mean_var_norm`` with ``norm_type="sentence"``, ``std_norm=False``) is the
caller's step, exactly as in :mod:`app.embed.fbank`.

This module imports only numpy. Feature parity against genuine SpeechBrain
extraction is asserted in ``tests/test_ecapa.py`` (skipped without
SpeechBrain installed) and measured in the Task 6 fix report.
"""

from __future__ import annotations

import numpy as np

SAMPLE_RATE = 16_000
N_FFT = 400
WIN_LENGTH_MS = 25.0
HOP_LENGTH_MS = 10.0
N_MELS = 80
AMIN = 1e-10
REF_VALUE = 1.0
TOP_DB = 80.0
# SpeechBrain Filterbank multipliers: power_spectrogram=2 -> 10 (dB).
_DB_MULTIPLIER = 10.0


def frame_count(n_samples: int, *, hop_length: int) -> int:
    """Centred-STFT frame count: ``1 + n_samples // hop`` (0 for empty)."""

    if n_samples < 0:
        raise ValueError("n_samples must not be negative")
    if n_samples == 0:
        return 0
    return 1 + n_samples // hop_length


def speechbrain_fbank(
    samples: np.ndarray,
    *,
    sample_rate: int = SAMPLE_RATE,
    n_mels: int = N_MELS,
    n_fft: int = N_FFT,
    win_length_ms: float = WIN_LENGTH_MS,
    hop_length_ms: float = HOP_LENGTH_MS,
) -> np.ndarray:
    """Return ``(frames, n_mels)`` float32 SpeechBrain dB-mel features.

    An empty waveform yields ``(0, n_mels)`` instead of raising, mirroring
    :func:`app.embed.fbank.log_mel_fbank`; callers decide whether that is an
    embeddable utterance.
    """

    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if n_mels <= 0:
        raise ValueError("n_mels must be positive")
    win_length = int(round(sample_rate * win_length_ms / 1000.0))
    hop_length = int(round(sample_rate * hop_length_ms / 1000.0))
    if win_length <= 0 or hop_length <= 0 or n_fft < win_length:
        raise ValueError("window/hop must be positive and n_fft >= window length")

    wave = np.asarray(samples, dtype=np.float64).reshape(-1)
    count = frame_count(wave.size, hop_length=hop_length)
    if count == 0:
        return np.zeros((0, n_mels), dtype=np.float32)

    # Centred STFT (torch.stft center=True, pad_mode="constant"): zero-pad
    # by n_fft // 2 on both sides, then take win_length windows every hop.
    pad = n_fft // 2
    padded = np.concatenate((np.zeros(pad), wave, np.zeros(pad)))
    starts = np.arange(count, dtype=np.int64) * hop_length
    offsets = np.arange(win_length, dtype=np.int64)
    frames = padded[starts[:, None] + offsets[None, :]]
    frames *= _hamming_window(win_length)

    spectrum = np.fft.rfft(frames, n=n_fft, axis=1)
    power = spectrum.real**2 + spectrum.imag**2
    banks = _mel_filterbank(sample_rate, n_fft, n_mels)
    mel = power @ banks.T

    # SpeechBrain _amplitude_to_DB with ref_value=1.0 (db_multiplier=0) and
    # the per-utterance top_db floor over all frames and bins.
    db = _DB_MULTIPLIER * np.log10(np.maximum(mel, AMIN))
    db -= _DB_MULTIPLIER * np.log10(max(AMIN, REF_VALUE))
    floor = float(db.max()) - TOP_DB
    db = np.maximum(db, floor)
    return db.astype(np.float32)


def _hamming_window(length: int) -> np.ndarray:
    """``torch.hamming_window`` with its default ``periodic=True``."""

    if length == 1:
        return np.ones(1, dtype=np.float64)
    positions = np.arange(length, dtype=np.float64)
    return 0.54 - 0.46 * np.cos(2.0 * np.pi * positions / length)


def _hz_to_mel(freq: float | np.ndarray) -> float | np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(freq, dtype=np.float64) / 700.0)


def _mel_to_hz(mel: float | np.ndarray) -> float | np.ndarray:
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def _mel_filterbank(sample_rate: int, n_fft: int, n_mels: int) -> np.ndarray:
    """SpeechBrain triangular filters, shape ``(n_mels, n_fft // 2 + 1)``."""

    nyquist = sample_rate / 2.0
    mel_points = np.linspace(float(_hz_to_mel(0.0)), float(_hz_to_mel(nyquist)), n_mels + 2)
    hz_points = np.asarray(_mel_to_hz(mel_points), dtype=np.float64)
    f_central = hz_points[1:-1]
    band = np.diff(hz_points)[:-1]
    all_freqs = np.linspace(0.0, nyquist, n_fft // 2 + 1)
    slope = (all_freqs[None, :] - f_central[:, None]) / band[:, None]
    banks = np.maximum(0.0, np.minimum(slope + 1.0, -slope + 1.0))
    return banks


__all__ = [
    "AMIN",
    "HOP_LENGTH_MS",
    "N_FFT",
    "N_MELS",
    "SAMPLE_RATE",
    "TOP_DB",
    "WIN_LENGTH_MS",
    "frame_count",
    "speechbrain_fbank",
]
