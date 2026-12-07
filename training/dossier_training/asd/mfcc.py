"""The numpy Light-ASD front end, copied from ``app/detect/asd.py`` (M6).

The training package must never import the app, so the small MFCC and crop
normalisation functions are duplicated here. They are deliberately byte-for-byte
equivalent to the app's implementation: an artifact trained with a different
front end would not load into ``LightAsdScorer``. If the app changes, change this
file too (``tests/test_asd_training.py`` pins the shapes and normalisation).

Only numpy is imported at module import time.
"""

from __future__ import annotations

import numpy as np

VIDEO_FPS = 25.0
MFCC_RATE = 100
FACE_SIZE = 112
N_MFCC = 13
AUDIO_PER_VIDEO = int(MFCC_RATE / VIDEO_FPS)  # 4 MFCC frames per video frame

DEFAULT_SAMPLE_RATE = 16_000
NORMALIZE_MEAN = 0.4161
NORMALIZE_STD = 0.1688


def mfcc(
    waveform: np.ndarray,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    n_mfcc: int = N_MFCC,
    frame_length_s: float = 0.025,
    hop_s: float = 0.01,
    n_fft: int = 512,
    n_mels: int = 40,
    fmin: float = 20.0,
    fmax: float | None = None,
) -> np.ndarray:
    """Return ``(frames, n_mfcc)`` MFCCs without torch/torchaudio.

    This is the same small numpy front end the app uses: 25 ms frames, 10 ms hop,
    40 mel filters, no energy or liftering normalisation.
    """

    if sample_rate != DEFAULT_SAMPLE_RATE:
        raise ValueError("Light-ASD expects 16 kHz audio")
    if n_mfcc < 1 or n_mels < n_mfcc:
        raise ValueError("n_mfcc must be positive and at most n_mels")
    if frame_length_s <= 0 or hop_s <= 0:
        raise ValueError("frame_length_s and hop_s must be positive")

    wave = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if wave.size == 0:
        return np.zeros((0, n_mfcc), dtype=np.float32)

    frame_length = max(1, int(round(sample_rate * frame_length_s)))
    hop_length = max(1, int(round(sample_rate * hop_s)))
    if wave.size < frame_length:
        wave = np.pad(wave, (0, frame_length - wave.size))

    frame_count = 1 + (wave.size - frame_length) // hop_length
    frames = np.lib.stride_tricks.sliding_window_view(wave, frame_length)[::hop_length]
    frames = frames[:frame_count] * np.hamming(frame_length).astype(np.float32)

    spectrum = np.fft.rfft(frames.astype(np.float64), n=n_fft, axis=1)
    power = spectrum.real**2 + spectrum.imag**2
    filterbank = _mel_filterbank(
        sample_rate, n_fft, n_mels, fmin, sample_rate / 2.0 if fmax is None else fmax
    )
    energies = power @ filterbank.T
    log_energies = np.log(np.maximum(energies, 1e-10))

    mel_points = np.arange(n_mels, dtype=np.float64)
    coeffs = np.arange(n_mfcc, dtype=np.float64)[:, None]
    dct = np.cos(np.pi * coeffs * (2.0 * mel_points + 1.0) / (2.0 * n_mels))
    dct *= np.sqrt(2.0 / n_mels)
    dct[0] *= np.sqrt(0.5)
    return (log_energies @ dct.T).astype(np.float32)


def _mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    fmin: float,
    fmax: float,
) -> np.ndarray:
    def hz_to_mel(hz: float) -> float:
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel: np.ndarray) -> np.ndarray:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mel_points = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    bins = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)
    bins = np.clip(bins, 0, n_fft // 2)

    bank = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for index in range(n_mels):
        left, center, right = int(bins[index]), int(bins[index + 1]), int(bins[index + 2])
        center = max(center, left + 1)
        right = max(right, center + 1)
        for bin_index in range(left, min(center, bank.shape[1])):
            bank[index, bin_index] = (bin_index - left) / (center - left)
        for bin_index in range(center, min(right, bank.shape[1])):
            bank[index, bin_index] = (right - bin_index) / (right - center)
    return bank


def prepare_crop(crop: np.ndarray) -> np.ndarray:
    """Normalise one BGR/gray crop to the float tensor the network expects."""

    image = np.asarray(crop, dtype=np.float32)
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3:
        if image.shape[2] >= 3:
            # OpenCV crops are BGR.
            gray = 0.114 * image[..., 0] + 0.587 * image[..., 1] + 0.299 * image[..., 2]
        else:
            gray = image[..., 0]
    else:
        raise ValueError("face crops must be HxW or HxWx3 arrays")

    if gray.shape != (FACE_SIZE, FACE_SIZE):
        gray = resize_nearest(gray, FACE_SIZE, FACE_SIZE)
    return ((gray / 255.0) - NORMALIZE_MEAN) / NORMALIZE_STD


def resize_nearest(image: np.ndarray, height: int, width: int) -> np.ndarray:
    rows = np.linspace(0, image.shape[0] - 1, height).round().astype(int)
    columns = np.linspace(0, image.shape[1] - 1, width).round().astype(int)
    return image[rows][:, columns]


def fit_audio(features: np.ndarray, length: int) -> np.ndarray:
    """Trim or zero-pad MFCC frames to ``length`` (the app's ``_fit_length``)."""

    if length <= 0:
        return features[:0]
    if features.shape[0] >= length:
        return features[:length]
    padding = np.zeros((length - features.shape[0], features.shape[1]), dtype=features.dtype)
    return np.concatenate([features, padding], axis=0)


__all__ = [
    "AUDIO_PER_VIDEO",
    "DEFAULT_SAMPLE_RATE",
    "FACE_SIZE",
    "MFCC_RATE",
    "N_MFCC",
    "VIDEO_FPS",
    "fit_audio",
    "mfcc",
    "prepare_crop",
    "resize_nearest",
]
