"""Voice-activity detection: Silero when available, adaptive energy otherwise.

Silero runs through sherpa-onnx, an optional worker dependency, so it is
imported lazily inside :func:`_silero_intervals`. This module reads the pure
settings object (:mod:`app.config`) directly; like the rest of ``app.media`` it
never imports the API, services, repositories or models, and tests replace
:func:`silero_available` / :func:`_silero_intervals` so no model is needed.
"""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path

import numpy as np

from app.config import settings
from app.media.audio import DEFAULT_SAMPLE_RATE, energy_vad

logger = logging.getLogger("dossier.vad")

# Reasons already logged at warning level. A worker without the model falls
# back on every call, so one warning per reason is enough.
_warned: set[str] = set()


def silero_available() -> bool:
    """Whether sherpa-onnx, the Silero VAD runtime, is importable."""

    return importlib.util.find_spec("sherpa_onnx") is not None


def _warn_once(reason: str) -> None:
    if reason in _warned:
        return
    _warned.add(reason)
    logger.warning("falling back to the energy VAD: %s", reason)


def _silero_intervals(
    samples: np.ndarray,
    model_path: Path,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> list[tuple[float, float]]:
    """Run the Silero VAD ONNX model over 16 kHz mono samples.

    The model is trained at 16 kHz only; another rate is a clear ``ValueError``
    rather than silently resampled audio the caller did not ask for.
    """

    if sample_rate != DEFAULT_SAMPLE_RATE:
        raise ValueError(
            f"Silero VAD expects {DEFAULT_SAMPLE_RATE} Hz mono audio, got {sample_rate}"
        )
    wave = np.asarray(samples, dtype=np.float32).reshape(-1)
    if wave.size == 0:
        return []

    import sherpa_onnx

    config = sherpa_onnx.VadModelConfig()
    config.silero_vad.model = str(model_path)
    config.silero_vad.threshold = 0.5
    config.silero_vad.min_silence_duration = 0.25
    config.silero_vad.min_speech_duration = 0.25
    config.silero_vad.max_speech_duration = 20.0
    config.sample_rate = sample_rate
    window = int(getattr(config.silero_vad, "window_size", 512) or 512)
    vad = sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=60)

    intervals: list[tuple[float, float]] = []

    def drain() -> None:
        while not vad.empty():
            segment = vad.front
            start_s = float(segment.start) / sample_rate
            end_s = start_s + float(len(segment.samples)) / sample_rate
            if end_s > start_s:
                intervals.append((round(start_s, 3), round(end_s, 3)))
            vad.pop()

    for offset in range(0, wave.size, window):
        vad.accept_waveform(wave[offset : offset + window])
        drain()
    vad.flush()
    drain()
    return intervals


def speech_intervals(
    samples: np.ndarray,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> list[tuple[float, float]]:
    """Return speech intervals with the configured VAD backend.

    ``vad_backend="silero"`` uses the model only when ``vad_model_path`` is set
    and sherpa-onnx is importable; otherwise (or when the model fails to load)
    it logs why once and uses the adaptive energy VAD. ``vad_backend="energy"``
    always uses the energy VAD.
    """

    if settings.vad_backend == "silero":
        model_path = settings.vad_model_path
        if model_path is None:
            _warn_once("DOSSIER_VAD_MODEL_PATH is not set")
        elif not silero_available():
            _warn_once("sherpa-onnx is not installed")
        else:
            if sample_rate != DEFAULT_SAMPLE_RATE:
                raise ValueError(
                    f"Silero VAD expects {DEFAULT_SAMPLE_RATE} Hz mono audio, "
                    f"got {sample_rate}"
                )
            try:
                return _silero_intervals(samples, model_path, sample_rate=sample_rate)
            except Exception as exc:  # a bad model must not fail diarization
                _warn_once(f"the Silero model could not be loaded ({exc})")

    return energy_vad(
        samples,
        sample_rate=sample_rate,
        threshold_db=settings.vad_energy_fixed_db,
        margin_db=settings.vad_energy_margin_db,
    )


__all__ = ["silero_available", "speech_intervals"]
