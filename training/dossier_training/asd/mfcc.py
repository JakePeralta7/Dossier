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
    n_mels: int = 26,
    fmin: float = 0.0,
    fmax: float | None = None,
    preemphasis: float = 0.97,
    ceplifter: int = 22,
) -> np.ndarray:
    """Return ``(frames, n_mfcc)`` MFCCs matching the Light-ASD training front end.

    This is the python_speech_features default parameterisation the
    exported network was trained on: pre-emphasis 0.97, rectangular
    (no) window, 26 mel filters over 0 Hz to Nyquist, power spectrum
    scaled by 1/n_fft, log filter energies, ortho DCT-II, cepstral
    lifter 22, and c0 replaced by log frame energy. Framing uses the
    reference ceil frame count with a zero-padded tail frame.
    """

    if sample_rate != DEFAULT_SAMPLE_RATE:
        raise ValueError("Light-ASD expects 16 kHz audio")
    if n_mfcc < 1 or n_mels < n_mfcc:
        raise ValueError("n_mfcc must be positive and at most n_mels")
    if frame_length_s <= 0 or hop_s <= 0:
        raise ValueError("frame_length_s and hop_s must be positive")

    wave = np.asarray(waveform, dtype=np.float64).reshape(-1)
    if wave.size == 0:
        return np.zeros((0, n_mfcc), dtype=np.float32)

    frame_length = max(1, int(round(sample_rate * frame_length_s)))
    hop_length = max(1, int(round(sample_rate * hop_s)))

    if preemphasis:
        wave = np.append(wave[0], wave[1:] - preemphasis * wave[:-1])

    if wave.size <= frame_length:
        frame_count = 1
    else:
        frame_count = 1 + int(np.ceil((wave.size - frame_length) / hop_length))
    padded_length = (frame_count - 1) * hop_length + frame_length
    if padded_length > wave.size:
        wave = np.pad(wave, (0, padded_length - wave.size))
    frames = np.lib.stride_tricks.sliding_window_view(wave, frame_length)[::hop_length]
    frames = frames[:frame_count]

    spectrum = np.fft.rfft(frames, n=n_fft, axis=1)
    power = (spectrum.real**2 + spectrum.imag**2) / n_fft
    filterbank = _mel_filterbank(
        sample_rate, n_fft, n_mels, fmin, sample_rate / 2.0 if fmax is None else fmax
    )
    eps = np.finfo(np.float64).eps
    energies = power @ filterbank.T
    energies = np.where(energies == 0, eps, energies)
    log_energies = np.log(energies)

    mel_points = np.arange(n_mels, dtype=np.float64)
    coeffs = np.arange(n_mfcc, dtype=np.float64)[:, None]
    dct = np.cos(np.pi * coeffs * (2.0 * mel_points + 1.0) / (2.0 * n_mels))
    dct *= np.sqrt(2.0 / n_mels)
    dct[0] *= np.sqrt(0.5)
    cepstra = log_energies @ dct.T
    if ceplifter > 0:
        lift = 1.0 + (ceplifter / 2.0) * np.sin(
            np.pi * np.arange(n_mfcc, dtype=np.float64) / ceplifter
        )
        cepstra = cepstra * lift
    frame_energy = np.where(power.sum(axis=1) == 0, eps, power.sum(axis=1))
    cepstra[:, 0] = np.log(frame_energy)
    return cepstra.astype(np.float32)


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
    bins = np.floor((n_fft + 1) * hz_points / sample_rate)

    bank = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for index in range(n_mels):
        left, center, right = bins[index], bins[index + 1], bins[index + 2]
        if center != left:
            for bin_index in range(int(left), int(center)):
                bank[index, bin_index] = (bin_index - left) / (center - left)
        if right != center:
            for bin_index in range(int(center), int(right)):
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
